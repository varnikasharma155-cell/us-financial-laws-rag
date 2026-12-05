"""
Merge + JSONL Converter (with amendment_history fix)
Step 1: Merges all 5 industry JSON files into final_dataset.json
Step 2: Converts to final_dataset.jsonl — NOTHING MISSED
  - Laws: one record per SUBSECTION (all fields preserved)
  - Regulations: one record each
  - Guidance: one record each
  - Enforcement: one record each

Path: utils/merge_and_convert.py
Usage: python utils/merge_and_convert.py
"""
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PROCESSED_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

INDUSTRY_FILES = [
    "banking.json",
    "securities.json",
    "consumer_finance.json",
    "commodities.json",
    "fintech.json",
]


def load_json(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    logger.warning(f"Not found: {path.name}")
    return None


def merge_all():
    """Step 1: Merge all 5 files into final_dataset.json"""
    logger.info("STEP 1: Merging all 5 industry files...")

    final = {
        "dataset_name": "US Financial Laws RAG Dataset",
        "version": "1.0",
        "industries": [],
        "total_records": 0,
        "summary": {},
        "data": {}
    }

    grand_total = 0
    for filename in INDUSTRY_FILES:
        data = load_json(PROCESSED_DIR / filename)
        if not data:
            continue

        industry = data.get("industry", filename.replace(".json", ""))
        total = data.get("total_records", 0)
        grand_total += total

        final["industries"].append(industry)
        final["data"][industry] = {
            "summary": data.get("summary", {}),
            "total_records": total,
            "laws": data.get("laws", []),
            "regulations": data.get("regulations", []),
            "guidance": data.get("guidance", []),
            "enforcement_actions": data.get("enforcement_actions", []),
        }
        final["summary"][industry] = data.get("summary", {})
        logger.info(f"  {industry}: {total:,} records")

    final["total_records"] = grand_total

    output_path = PROCESSED_DIR / "final_dataset.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved final_dataset.json — {grand_total:,} total records")
    return output_path


def convert_to_jsonl():
    """Step 2: Convert to JSONL — nothing missed, amendment_history included"""
    logger.info("STEP 2: Converting to JSONL (subsection level for laws)...")

    input_path = PROCESSED_DIR / "final_dataset.json"
    output_path = PROCESSED_DIR / "final_dataset.jsonl"

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    total_lines = 0
    counts = {"law_subsection": 0, "law_section_no_sub": 0, "regulation": 0, "guidance": 0, "enforcement": 0}

    with open(output_path, "w", encoding="utf-8") as out:

        for industry_name, industry_data in data["data"].items():

            # ── LAW SUBSECTIONS ──────────────────────────────────
            for law in industry_data.get("laws", []):

                # Law-level metadata (carried into every record)
                # FIX: amendment_history added here
                law_meta = {
                    "industry": industry_name,
                    "document_type": "Law",
                    "record_type": "law_subsection",
                    "law_id": law.get("law_id"),
                    "law_name": law.get("law_name"),
                    "popular_name": law.get("popular_name"),
                    "public_law_number": law.get("public_law_number"),
                    "statute_at_large": law.get("statute_at_large"),
                    "enacted_year": law.get("enacted_year"),
                    "last_amended": law.get("last_amended"),
                    "law_status": law.get("law_status"),
                    "supersedes": law.get("supersedes"),
                    "superseded_by": law.get("superseded_by"),
                    "related_laws": law.get("related_laws"),
                    "regulator": law.get("regulator"),
                    "implementing_agency": law.get("implementing_agency"),
                    "jurisdiction": law.get("jurisdiction"),
                    "us_code_title": law.get("us_code_title"),
                    "cfr_reference": law.get("cfr_reference"),
                    "federal_register_citation": law.get("federal_register_citation"),
                    "amendment_history": law.get("amendment_history", []),  # ← FIX
                    "data_version": "1.0",
                }

                for section in law.get("sections", []):

                    # Section-level metadata
                    section_meta = {
                        "section_id": section.get("section_id"),
                        "section_number": section.get("section_number"),
                        "section_title": section.get("section_title"),
                        "us_code_section": section.get("us_code_section"),
                        "official_citation": section.get("official_citation"),
                        "effective_date": section.get("effective_date"),
                        "section_full_text": section.get("full_text"),
                        "applies_to": section.get("applies_to"),
                        "enforcement_mechanism": section.get("enforcement_mechanism"),
                        "law_category": section.get("law_category"),
                        "is_active": section.get("is_active"),
                        "is_amended": section.get("is_amended"),
                        "applicability": section.get("applicability"),
                        "paragraph_number": section.get("paragraph_number"),
                    }

                    subsections = section.get("subsections", [])

                    if subsections:
                        # One record per subsection — nothing missed
                        for sub in subsections:
                            meta = sub.get("metadata", {}) or {}
                            record = {
                                **law_meta,
                                **section_meta,
                                # Subsection fields — all preserved
                                "subsection_id": sub.get("subsection_id"),
                                "subsection_number": sub.get("subsection_number"),
                                "subsection_title": sub.get("subsection_title"),
                                "subsection_text": sub.get("subsection_text"),
                                "full_text": sub.get("subsection_text"),  # for embedding
                                "definitions": sub.get("definitions"),
                                "penalties": sub.get("penalties"),
                                "exemptions": sub.get("exemptions"),
                                "compliance_requirements": sub.get("compliance_requirements"),
                                "reporting_requirements": sub.get("reporting_requirements"),
                                "keywords": sub.get("keywords"),
                                "source_url": meta.get("source_url"),
                                "date_fetched": meta.get("date_fetched"),
                            }
                            out.write(json.dumps(record, ensure_ascii=False) + "\n")
                            total_lines += 1
                            counts["law_subsection"] += 1
                    else:
                        # No subsections — write section as record
                        record = {
                            **law_meta,
                            **section_meta,
                            "record_type": "law_section",
                            "subsection_id": None,
                            "subsection_number": None,
                            "subsection_title": None,
                            "subsection_text": None,
                            "full_text": section.get("full_text"),
                            "definitions": None,
                            "penalties": None,
                            "exemptions": None,
                            "compliance_requirements": None,
                            "reporting_requirements": None,
                            "keywords": None,
                            "source_url": None,
                            "date_fetched": None,
                        }
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        total_lines += 1
                        counts["law_section_no_sub"] += 1

            # ── REGULATIONS ──────────────────────────────────────
            for reg in industry_data.get("regulations", []):
                meta = reg.get("metadata", {}) or {}
                record = {
                    "industry": industry_name,
                    "document_type": "Regulation",
                    "record_type": "regulation",
                    "reg_id": reg.get("reg_id"),
                    "cfr_title": reg.get("cfr_title"),
                    "cfr_chapter": reg.get("cfr_chapter"),
                    "cfr_part": reg.get("cfr_part"),
                    "cfr_section": reg.get("cfr_section"),
                    "section_title": reg.get("section_title"),
                    "full_text": reg.get("full_text"),
                    "effective_date": reg.get("effective_date"),
                    "regulator": reg.get("regulator"),
                    "related_law_id": reg.get("related_law_id"),
                    "law_category": reg.get("law_category"),
                    "is_active": reg.get("is_active"),
                    "applicability": reg.get("applicability"),
                    "official_citation": reg.get("official_citation"),
                    "source_url": meta.get("source_url"),
                    "date_fetched": meta.get("date_fetched"),
                    "data_version": "1.0",
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_lines += 1
                counts["regulation"] += 1

            # ── GUIDANCE ─────────────────────────────────────────
            for g in industry_data.get("guidance", []):
                meta = g.get("metadata", {}) or {}
                record = {
                    "industry": industry_name,
                    "document_type": "Guidance",
                    "record_type": "guidance",
                    "guidance_id": g.get("guidance_id"),
                    "agency_document_number": g.get("agency_document_number"),
                    "title": g.get("title"),
                    "issuing_agency": g.get("issuing_agency"),
                    "issued_date": g.get("issued_date"),
                    "effective_date": g.get("effective_date"),
                    "full_text": g.get("full_text"),
                    "related_law_id": g.get("related_law_id"),
                    "related_cfr": g.get("related_cfr"),
                    "law_category": g.get("law_category"),
                    "applicability": g.get("applicability"),
                    "official_citation": g.get("official_citation"),
                    "source_url": meta.get("source_url"),
                    "date_fetched": meta.get("date_fetched"),
                    "data_version": "1.0",
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_lines += 1
                counts["guidance"] += 1

            # ── ENFORCEMENT ACTIONS ───────────────────────────────
            for e in industry_data.get("enforcement_actions", []):
                meta = e.get("metadata", {}) or {}
                record = {
                    "industry": industry_name,
                    "document_type": "Enforcement Action",
                    "record_type": "enforcement_action",
                    "action_id": e.get("action_id"),
                    "action_type": e.get("action_type"),
                    "issuing_agency": e.get("issuing_agency"),
                    "respondent": e.get("respondent"),
                    "action_date": e.get("action_date"),
                    "effective_date": e.get("effective_date"),
                    "termination_date": e.get("termination_date"),
                    "violated_law": e.get("violated_law"),
                    "violated_cfr": e.get("violated_cfr"),
                    "related_law_id": e.get("related_law_id"),
                    "full_text": e.get("full_text"),
                    "penalties_imposed": e.get("penalties_imposed"),
                    "requirements_imposed": e.get("requirements_imposed"),
                    "law_category": e.get("law_category"),
                    "applicability": e.get("applicability"),
                    "official_citation": e.get("official_citation"),
                    "source_url": meta.get("source_url"),
                    "date_fetched": meta.get("date_fetched"),
                    "data_version": "1.0",
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_lines += 1
                counts["enforcement"] += 1

            logger.info(f"  {industry_name}: done")

    logger.info(f"\nJSONL breakdown:")
    logger.info(f"  Law subsections:      {counts['law_subsection']:,}")
    logger.info(f"  Law sections (no sub):{counts['law_section_no_sub']:,}")
    logger.info(f"  Regulations:          {counts['regulation']:,}")
    logger.info(f"  Guidance:             {counts['guidance']:,}")
    logger.info(f"  Enforcement:          {counts['enforcement']:,}")
    logger.info(f"  TOTAL LINES:          {total_lines:,}")

    return output_path, total_lines


if __name__ == "__main__":
    merge_all()
    output_path, total_lines = convert_to_jsonl()

    logger.info("=" * 50)
    logger.info("ALL DONE!")
    logger.info(f"  data/processed/final_dataset.json")
    logger.info(f"  data/processed/final_dataset.jsonl — {total_lines:,} records")
    logger.info("=" * 50)