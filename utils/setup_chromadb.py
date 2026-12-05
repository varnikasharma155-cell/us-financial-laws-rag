import os
import json
import numpy as np
import chromadb
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PROCESSED_DIR, BASE_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Paths
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings.npy"
CHUNK_IDS_PATH = PROCESSED_DIR / "chunk_ids.json"
CHROMA_PATH = Path(os.getenv("CHROMA_PATH", "./chroma_db"))

METADATA_FIELDS = [
    "industry",
    "document_type",
    "record_type",
    "law_category",
    "law_id",
    "law_name",
    "popular_name",
    "official_citation",
    "regulator",
    "applicability",
    "enacted_year",
    "last_amended",
    "effective_date",
    "source_url",
    "cfr_part",
    "cfr_section",
    "section_title",
    "issuing_agency",
    "related_law_id",
    "chunk_index",
    "total_chunks",
    "parent_record_id",
    "data_version",
    "chunk_id",
]

BATCH_SIZE = 5000 


def clean_metadata(chunk):
    """Extract and clean metadata for ChromaDB — no None values allowed"""
    meta = {}
    for field in METADATA_FIELDS:
        val = chunk.get(field)
        if val is None:
            meta[field] = ""
        elif isinstance(val, list):
            meta[field] = ", ".join([str(v) for v in val if v])
        elif isinstance(val, bool):
            meta[field] = str(val)
        elif isinstance(val, (int, float)):
            meta[field] = val
        else:
            meta[field] = str(val)[:500]  # ChromaDB has string length limits
    return meta


def setup_chromadb():
    # Load embeddings
    logger.info("Loading embeddings...")
    embeddings = np.load(str(EMBEDDINGS_PATH))
    logger.info(f"Embeddings shape: {embeddings.shape}")

    # Load chunk IDs
    logger.info("Loading chunk IDs...")
    with open(CHUNK_IDS_PATH, "r") as f:
        chunk_ids = json.load(f)
    logger.info(f"Chunk IDs: {len(chunk_ids):,}")

    # Load chunks
    logger.info("Loading chunks...")
    chunks = []
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    logger.info(f"Chunks loaded: {len(chunks):,}")

    # Verify counts match
    assert len(embeddings) == len(chunks) == len(chunk_ids), \
        f"Mismatch! embeddings={len(embeddings)}, chunks={len(chunks)}, ids={len(chunk_ids)}"
    logger.info("✅ All counts match!")

    # Setup ChromaDB
    logger.info(f"Setting up ChromaDB at {CHROMA_PATH}...")
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    try:
        client.delete_collection("us_financial_laws")
        logger.info("Deleted existing collection")
    except:
        pass

    # Create collection
    collection = client.create_collection(
        name="us_financial_laws",
        metadata={"hnsw:space": "cosine"},  # cosine similarity
    )
    logger.info("Collection created!")

    # Insert in batches
    logger.info(f"Inserting {len(chunks):,} records in batches of {BATCH_SIZE}...")

    for i in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[i:i + BATCH_SIZE]
        batch_embeddings = embeddings[i:i + BATCH_SIZE]
        batch_ids = chunk_ids[i:i + BATCH_SIZE]

        # Prepare batch
        ids = []
        docs = []
        metas = []
        embeds = []

        for j, (chunk, embedding, cid) in enumerate(zip(batch_chunks, batch_embeddings, batch_ids)):
            record_id = f"{i+j}_{str(chunk.get('chunk_id', cid or f'chunk_{i+j}'))}"
            record_id = record_id[:100]

            ids.append(record_id)
            docs.append(str(chunk.get("chunk_text", "") or ""))
            metas.append(clean_metadata(chunk))
            embeds.append(embedding.tolist())

        collection.add(
            ids=ids,
            documents=docs,
            metadatas=metas,
            embeddings=embeds,
        )

        logger.info(f"  Inserted batch {i//BATCH_SIZE + 1}/{(len(chunks)-1)//BATCH_SIZE + 1} — {min(i+BATCH_SIZE, len(chunks)):,}/{len(chunks):,}")

    # Verify
    count = collection.count()
    logger.info(f"\n✅ ChromaDB setup complete!")
    logger.info(f"   Total records in DB: {count:,}")
    logger.info(f"   Location: {CHROMA_PATH}")

    # Test query
    logger.info("\nTest query: 'What is the penalty for BSA violation?'")
    results = collection.query(
        query_embeddings=[embeddings[0].tolist()],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )
    logger.info("Top 3 results:")
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    )):
        logger.info(f"\n  Result {i+1}:")
        logger.info(f"  Industry: {meta.get('industry')}")
        logger.info(f"  Category: {meta.get('law_category')}")
        logger.info(f"  Citation: {meta.get('official_citation')}")
        logger.info(f"  Distance: {dist:.4f}")
        logger.info(f"  Text: {doc[:100]}...")

    return collection


if __name__ == "__main__":
    setup_chromadb()