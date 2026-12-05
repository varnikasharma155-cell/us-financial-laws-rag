"""
Convert chunks.jsonl into a readable .txt reference file
So anyone can open the file and verify a chunk actually exists in the dataset,
without running any query or retrieval.

Produces:
  - data/processed/chunks_reference.txt        (ALL chunks, combined)
  - data/processed/chunks_reference_by_industry/
        banking_chunks.txt
        securities_chunks.txt
        consumer_finance_chunks.txt
        commodities_chunks.txt
        fintech_chunks.txt

Path: utils/chunks_to_txt.py
Usage: python utils/chunks_to_txt.py
"""
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PROCESSED_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

INPUT_PATH = PROCESSED_DIR / "chunks.jsonl"
COMBINED_OUTPUT = PROCESSED_DIR / "chunks_reference.txt"
BY_INDUSTRY_DIR = PROCESSED_DIR / "chunks_reference_by_industry"

INDUSTRY_FILENAME_MAP = {
    "Banking": "banking_chunks.txt",
    "Securities": "securities_chunks.txt",
    "Consumer Finance": "consumer_finance_chunks.txt",
    "Commodities": "commodities_chunks.txt",
    "Fintech and Payment Processing": "fintech_chunks.txt",
}


def format_chunk_block(idx, chunk):
    citation = chunk.get("official_citation", "N/A")
    law_name = chunk.get("law_name", chunk.get("section_title", "N/A"))
    industry = chunk.get("industry", "N/A")
    category = chunk.get("law_category", "N/A")
    doc_type = chunk.get("document_type", "N/A")
    record_type = chunk.get("record_type", "N/A")
    chunk_id = chunk.get("chunk_id", "N/A")
    source_url = chunk.get("source_url", "N/A")
    text = str(chunk.get("chunk_text", "") or "").strip()

    lines = []
    lines.append(f"[{idx}] CHUNK ID       : {chunk_id}")
    lines.append(f"    INDUSTRY        : {industry}")
    lines.append(f"    DOCUMENT TYPE   : {doc_type}  (record_type: {record_type})")
    lines.append(f"    LAW/REGULATION  : {law_name}")
    lines.append(f"    CATEGORY        : {category}")
    lines.append(f"    OFFICIAL CITATION: {citation}")
    lines.append(f"    SOURCE URL      : {source_url}")
    lines.append(f"    TEXT:")
    lines.append(f"    {text}")
    lines.append("-" * 90)
    return "\n".join(lines) + "\n\n"


if __name__ == "__main__":
    if not INPUT_PATH.exists():
        logger.error(f"Not found: {INPUT_PATH}")
        exit(1)

    BY_INDUSTRY_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Converting chunks.jsonl to readable .txt reference files...")

    industry_file_handles = {}
    total = 0

    with open(INPUT_PATH, "r", encoding="utf-8") as inp, \
         open(COMBINED_OUTPUT, "w", encoding="utf-8") as combined_out:

        combined_out.write("US FINANCIAL LAWS RAG DATASET — FULL CHUNK REFERENCE\n")
        combined_out.write("This file lists every chunk stored in the vector database, exactly as embedded.\n")
        combined_out.write("=" * 90 + "\n\n")

        for line in inp:
            line = line.strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue

            total += 1
            block = format_chunk_block(total, chunk)

            # Write to combined file
            combined_out.write(block)

            # Write to per-industry file
            industry = chunk.get("industry", "Unknown")
            filename = INDUSTRY_FILENAME_MAP.get(industry, f"{industry.replace(' ', '_').lower()}_chunks.txt")

            if filename not in industry_file_handles:
                filepath = BY_INDUSTRY_DIR / filename
                fh = open(filepath, "w", encoding="utf-8")
                fh.write(f"{industry.upper()} — FULL CHUNK REFERENCE\n")
                fh.write("This file lists every chunk for this industry, exactly as embedded.\n")
                fh.write("=" * 90 + "\n\n")
                industry_file_handles[filename] = fh

            industry_file_handles[filename].write(block)

            if total % 20000 == 0:
                logger.info(f"  Processed {total:,} chunks...")

    for fh in industry_file_handles.values():
        fh.close()

    logger.info(f"\nDONE!")
    logger.info(f"Total chunks written: {total:,}")
    logger.info(f"Combined file: {COMBINED_OUTPUT}")
    logger.info(f"Per-industry files in: {BY_INDUSTRY_DIR}")
    for filename in industry_file_handles:
        logger.info(f"  {filename}")