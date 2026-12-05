"""
Final Hybrid Chunker (with subsection fix)
Nested fields as separate searchable chunks:
- amendment_history (law_section level ONLY, not subsections)
- definitions, penalties, exemptions
- compliance_requirements, reporting_requirements

Path: utils/chunker.py
Usage: python utils/chunker.py
"""
import json, re, logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PROCESSED_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CHUNK_SIZE_CHARS = 2048
OVERLAP_CHARS = 200
DIRECT_EMBED_TYPES = {"law_subsection", "enforcement_action"}


def recursive_split(text, chunk_size=CHUNK_SIZE_CHARS, overlap=OVERLAP_CHARS):
    text = str(text or "").strip()
    if not text: return []
    if len(text) <= chunk_size: return [text]
    separators = ["\n\n", "\n", ". ", "; ", ", ", " "]

    def split_text(text, seps):
        if len(text) <= chunk_size: return [text]
        for sep in seps:
            if sep in text:
                parts = text.split(sep)
                current, result = "", []
                for part in parts:
                    candidate = current + (sep if current else "") + part
                    if len(candidate) <= chunk_size:
                        current = candidate
                    else:
                        if current: result.append(current.strip())
                        if len(part) > chunk_size:
                            next_seps = seps[seps.index(sep)+1:] if sep in seps else []
                            if next_seps: result.extend(split_text(part, next_seps))
                            else:
                                for i in range(0, len(part), chunk_size-overlap):
                                    result.append(part[i:i+chunk_size].strip())
                        else: current = part
                if current: result.append(current.strip())
                return [r for r in result if r.strip()]
        return [text[i:i+chunk_size].strip() for i in range(0, len(text), chunk_size-overlap)]

    raw = split_text(text, separators)
    result = []
    for i, chunk in enumerate(raw):
        if i > 0:
            prev_tail = raw[i-1][-overlap:].strip()
            if not chunk.startswith(prev_tail[:20]):
                chunk = prev_tail + " " + chunk
        result.append(chunk.strip())
    return [c for c in result if c.strip()]


def make_chunk(record, chunk_text, idx, total, rt_override=None):
    chunk = dict(record)
    pid = (record.get("subsection_id") or record.get("section_id") or
           record.get("reg_id") or record.get("guidance_id") or
           record.get("action_id") or "unknown")
    suffix = rt_override.upper()[:5] if rt_override else f"C{idx+1:03d}"
    chunk.update({
        "chunk_id": f"{pid}_{suffix}",
        "chunk_index": idx+1, "total_chunks": total,
        "parent_record_id": pid, "chunk_text": chunk_text,
        "chunk_size_chars": len(chunk_text),
        "chunk_tokens_approx": len(chunk_text)//4,
    })
    if rt_override: chunk["record_type"] = rt_override
    return chunk


def make_nested_chunks(record):
    chunks = []
    law_name = record.get("law_name", record.get("section_title", ""))

    
    amends = record.get("amendment_history", [])
    if amends and isinstance(amends, list) and not record.get("subsection_id"):
        texts = []
        for a in amends:
            if isinstance(a, dict) and a.get("title"):
                texts.append(f"{a.get('title','')} ({a.get('publication_date','')}) {a.get('citation','')}")
        if texts:
            text = f"Amendment history of {law_name}: " + " | ".join(texts[:5])
            chunks.append(make_chunk(record, text[:CHUNK_SIZE_CHARS], 0, 1, "amendment_history"))

    # Definitions
    defs = record.get("definitions", {})
    if defs and isinstance(defs, dict):
        texts = [f'"{k}" means {v}' for k, v in defs.items()]
        if texts:
            text = f"Definitions in {law_name}: " + " | ".join(texts[:20])
            chunks.append(make_chunk(record, text[:CHUNK_SIZE_CHARS], 0, 1, "definitions"))

    # Penalties, Exemptions, Compliance, Reporting
    for field, label in [
        ("penalties", "Penalties"),
        ("exemptions", "Exemptions"),
        ("compliance_requirements", "Compliance requirements"),
        ("reporting_requirements", "Reporting requirements"),
    ]:
        val = record.get(field, "")
        if val and str(val).strip() and str(val) not in ["None", "Not Available", "null"]:
            text = f"{label} under {law_name}: {val}"
            chunks.append(make_chunk(record, text[:CHUNK_SIZE_CHARS], 0, 1, field))

    return chunks


def process_record(record):
    rt = record.get("record_type", "unknown")
    full_text = str(record.get("full_text", "") or "").strip()
    if not full_text or len(full_text) < 10: return []

    all_chunks = []

    # Main chunks
    if rt in DIRECT_EMBED_TYPES or len(full_text) <= CHUNK_SIZE_CHARS:
        all_chunks.append(make_chunk(record, full_text, 0, 1))
    else:
        parts = recursive_split(full_text)
        for i, part in enumerate(parts):
            if part.strip():
                all_chunks.append(make_chunk(record, part, i, len(parts)))

    # Nested field chunks
    all_chunks.extend(make_nested_chunks(record))
    return all_chunks


if __name__ == "__main__":
    input_path = PROCESSED_DIR / "final_dataset.jsonl"
    output_path = PROCESSED_DIR / "chunks.jsonl"

    if not input_path.exists():
        logger.error(f"Not found: {input_path}"); exit(1)

    logger.info("Starting chunking with nested fields (subsection fix applied)...")
    total_records = total_chunks = 0
    nested_counts = {"amendment_history":0,"definitions":0,"penalties":0,
                     "exemptions":0,"compliance_requirements":0,"reporting_requirements":0}
    type_stats = {}

    with open(input_path,"r",encoding="utf-8") as inp, \
         open(output_path,"w",encoding="utf-8") as out:
        for line in inp:
            line = line.strip()
            if not line: continue
            try:
                record = json.loads(line)
                total_records += 1
                chunks = process_record(record)
                rt = record.get("record_type","unknown")
                if rt not in type_stats: type_stats[rt] = {"records":0,"chunks":0}
                type_stats[rt]["records"] += 1
                type_stats[rt]["chunks"] += len(chunks)
                for chunk in chunks:
                    out.write(json.dumps(chunk, ensure_ascii=False)+"\n")
                    total_chunks += 1
                    crt = chunk.get("record_type","")
                    if crt in nested_counts: nested_counts[crt] += 1
                if total_records % 10000 == 0:
                    logger.info(f"  {total_records:,} records → {total_chunks:,} chunks...")
            except json.JSONDecodeError as e:
                logger.error(f"JSON error: {e}")

    logger.info(f"\n{'='*50}")
    logger.info(f"CHUNKING COMPLETE!")
    logger.info(f"Input:  {total_records:,} | Output: {total_chunks:,}")
    logger.info(f"\nBy record type:")
    for rt, s in sorted(type_stats.items()):
        logger.info(f"  {rt}: {s['records']:,} → {s['chunks']:,} chunks")
    logger.info(f"\nNested chunks added:")
    for f, c in nested_counts.items():
        if c > 0: logger.info(f"  {f}: {c:,}")
    logger.info(f"\nSaved: {output_path}")