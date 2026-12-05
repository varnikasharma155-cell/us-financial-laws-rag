"""
Fixed Merger
Properly flattens nested law structure
Path: utils/merger.py
"""
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PROCESSED_DIR, BANKING_LAWS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_json(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    logger.warning(f"Not found: {path.name} — skipping")
    return None


def flatten_laws(raw_data):
    """
    Flatten any nested law structure into a clean list of law objects.
    Handles:
    - List of law objects directly: [{law_id, law_name, ...}]
    - List of wrappers: [{industry, laws:[{law_id,...}], last_amended, ...}]
    - Single dict with laws key: {laws: [...]}
    """
    all_laws = []

    if isinstance(raw_data, list):
        for item in raw_data:
            if not isinstance(item, dict):
                continue

            # Case 1: direct law object
            if "law_id" in item:
                all_laws.append(item)

            # Case 2: wrapper with nested laws list
            elif "laws" in item:
                nested = item.get("laws", [])
                outer_amended = item.get("last_amended")
                outer_citation = item.get("federal_register_citation")

                for law in nested:
                    if not isinstance(law, dict):
                        continue
                    # Move outer fields into law if law doesn't have them
                    if outer_amended and not law.get("last_amended"):
                        law["last_amended"] = outer_amended
                    if outer_citation and not law.get("federal_register_citation"):
                        law["federal_register_citation"] = outer_citation
                    all_laws.append(law)

    elif isinstance(raw_data, dict):
        if "law_id" in raw_data:
            all_laws.append(raw_data)
        elif "laws" in raw_data:
            all_laws.extend(flatten_laws(raw_data["laws"]))

    return all_laws


def merge_banking_dataset():
    all_laws = []
    all_regulations = []
    all_guidance = []
    all_enforcement = []

    # Laws
    for filename in ["banking_scraped.json", "banking_govinfo.json"]:
        data = load_json(PROCESSED_DIR / filename)
        if data:
            all_laws.extend(flatten_laws(data))

    # Amendments
    amendments = load_json(PROCESSED_DIR / "banking_amendments.json") or {}
    for law in all_laws:
        law_id = law.get("law_id")
        if law_id and law_id in amendments:
            existing = law.get("amendment_history", [])
            if not existing:
                law["amendment_history"] = amendments[law_id]

    # Regulations
    cfr_data = load_json(PROCESSED_DIR / "banking_cfr.json")
    if cfr_data:
        all_regulations = cfr_data.get("regulations", [])

    # Guidance
    guidance_data = load_json(PROCESSED_DIR / "banking_guidance.json")
    if guidance_data:
        all_guidance = guidance_data.get("guidance", [])

    # Enforcement
    enforcement_data = load_json(PROCESSED_DIR / "banking_enforcement.json")
    if enforcement_data:
        all_enforcement = enforcement_data.get("enforcement_actions", [])

    # Sort laws by year
    all_laws = [l for l in all_laws if l.get("law_id")]  # Remove any None entries
    all_laws.sort(key=lambda x: x.get("enacted_year", 0))

    total = len(all_laws) + len(all_regulations) + len(all_guidance) + len(all_enforcement)

    final = {
        "industry": "Banking",
        "total_records": total,
        "summary": {
            "laws": len(all_laws),
            "regulations": len(all_regulations),
            "guidance": len(all_guidance),
            "enforcement_actions": len(all_enforcement),
        },
        "laws": all_laws,
        "regulations": all_regulations,
        "guidance": all_guidance,
        "enforcement_actions": all_enforcement,
    }

    output_path = PROCESSED_DIR / "banking.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    logger.info(f"banking.json saved — {total} total records")
    logger.info(f"  Laws: {len(all_laws)} | Regs: {len(all_regulations)} | Guidance: {len(all_guidance)} | Enforcement: {len(all_enforcement)}")
    return output_path


if __name__ == "__main__":
    merge_banking_dataset()