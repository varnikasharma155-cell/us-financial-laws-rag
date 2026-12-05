# download_data.py
import gzip, shutil
from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "varnika1215/us-financial-laws-rag-data"

local = snapshot_download(repo_id=REPO_ID, repo_type="dataset")

Path("data/processed").mkdir(parents=True, exist_ok=True)
with gzip.open(Path(local) / "chunks.jsonl.gz", "rb") as fin, \
     open("data/processed/chunks.jsonl", "wb") as fout:
    shutil.copyfileobj(fin, fout)

shutil.copytree(Path(local) / "chroma_db", "chroma_db", dirs_exist_ok=True)
print("Ready. Set CHROMA_PATH=./chroma_db in .env and run: uvicorn main:app --port 8001")