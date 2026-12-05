# US Financial Laws RAG

A retrieval-augmented question-answering system over US financial laws and regulations. Every answer is returned with inline source citations and a verification report that shows how well the answer is supported by the retrieved text.

Built as an internship project. This README describes what the project does, how it is put together, and, just as importantly, what it does not do yet.

![Answer with citations and verification](docs/ui.png)

*Example: an answer with inline citations, a verification score and the cited source chunk.*

---

## Overview

| | |
|---|---|
| Domain | US financial law across 5 industries: Banking, Securities, Consumer Finance, Commodities, Fintech and Payment Processing |
| Laws in the master list | 77 (Banking 26, Securities 14, Consumer Finance 12, Commodities 13, Fintech 12), plus related CFR regulations, guidance and enforcement records |
| Indexed chunks | 167,232 (ChromaDB collection) |
| Sources | US Code (uscode.house.gov), GovInfo (govinfo.gov), Federal Register API |
| Embedding model | `BAAI/bge-large-en-v1.5` |
| LLM | Groq, `openai/gpt-oss-20b` |
| Interface | FastAPI backend with a single-page web UI |

---

## Features

- **Hybrid retrieval.** Dense search (BGE embeddings in ChromaDB) and keyword search (BM25) run together. The top 15 results are merged and de-duplicated, so both meaning-based questions and exact legal terms are covered.
- **Acronym expansion.** 19 common regulatory acronyms (FDIC, OCC, SEC, CFPB, BSA, TILA, ...) are expanded to their full names, and the expanded query is searched as well.
- **Industry filter.** Restrict a question to one industry from the UI or the API.
- **Context-only answers.** The prompt tells the model to answer only from the retrieved context and to refuse out-of-scope questions.
- **Similarity threshold.** If the best retrieved chunk scores below 0.65, the system returns an out-of-scope message without calling the LLM.
- **Answer verification.** Three independent checks run on each answer (see below).
- **Source tracing.** Each `[n]` citation maps to a chunk ID and to the industry reference file that lists that chunk.
- **Query logging.** Each answered query is saved with its retrieved chunks for later inspection.

---

## Architecture

```
Official sources (US Code, GovInfo, Federal Register)
        |  data collection (scripts not included, see Limitations)
        v
Per-industry JSON  -->  merged dataset (final_dataset.json / .jsonl)
        |
        v
Chunker: recursive split, 2048 chars, 200 overlap.
Nested fields (definitions, penalties, exemptions, compliance and
reporting requirements) become separate searchable chunks.
        |
        +--> BGE embeddings --> ChromaDB (dense index)
        +--> BM25 index (built on first run, cached as pickle)

Question
   |  acronym expansion
   v
Hybrid retrieval (dense + BM25, top 15)
   |  best similarity < 0.65  -->  out-of-scope reply
   v
Answer generation (Groq, context-only prompt, inline [n] citations)
   v
Verification: citation check + overlap score + LLM claim check
   v
FastAPI  /query  -->  Web UI
```

---

## Verification layer

| Check | What it does | Output |
|---|---|---|
| Citation check | Looks for legal citations in the answer (U.S.C., CFR, FR patterns) and compares them with citations present in the retrieved chunks | verified and unverified citations |
| Overlap score | Fraction of the answer's words (4+ letters) that also appear in the retrieved context | `PASS` (>= 0.70 and no unverified citations), `PARTIAL` (>= 0.55), `LOW OVERLAP` |
| Claim check | A second LLM call acts as a fact-checker and compares the answer only against the chunks it cited | `SUPPORTED` or needs review, with the problem claims listed |

The three checks catch different things. The overlap score is a cheap lexical signal. The claim check is stricter and can catch a correct fact attached to the wrong source number. Because they are independent, they can disagree (for example, a high overlap score together with a claim check that asks for review), and the UI shows both.

---

## Project structure

```
main.py                  FastAPI app and web UI
rag_pipeline.py          retrieval, generation, verification
config.py                paths, source URLs, industries, master law lists
check.py                 helper to list the Groq models available to a key
utils/
  merger.py                  merges the Banking data sources into banking.json
  merge_and_convert.py       merges the 5 industry files, writes final_dataset.jsonl
  chunker.py                 builds chunks.jsonl from final_dataset.jsonl
  chunks_to_txt.py           writes readable chunk reference files per industry
  acronym_expansion.py       acronym map and query expansion
  setup_chromadb.py          loads chunks and precomputed embeddings into ChromaDB
samples/                 short samples of the chunk reference files
```

---

## Running it

### 1. Install

```bash
git clone https://github.com/varnikasharma155-cell/us-financial-laws-rag.git
cd us-financial-laws-rag
pip install -r requirements.txt
```

Tested with Python 3.14 and the package versions pinned in `requirements.txt`.

### 2. Environment variables

Create a `.env` file in the project root (do not commit it):

```
GROQ_API_KEY=your_groq_key
GOVINFO_API_KEY=your_govinfo_key
CHROMA_PATH=./chroma_db
```

### 3. Download the data and index

The processed dataset (`chunks.jsonl`, about 2.9 GB) and the prebuilt ChromaDB index (about 2.5 GB) are too large for GitHub, so they are hosted on Hugging Face:

**https://huggingface.co/datasets/varnika1215/us-financial-laws-rag-data**

```bash
pip install huggingface_hub
python download_data.py
```

The download is about 3 GB and may take a while depending on your connection. This puts the dataset in `data/processed/chunks.jsonl` and the index in `./chroma_db`. Make sure `CHROMA_PATH=./chroma_db` is set in your `.env`. The source text is taken from US government publications (US Code, GovInfo, Federal Register).

The index was built with the package versions listed in `requirements.txt`; use the same ChromaDB version, since the on-disk format can change between releases.

#### How the data was produced (for reference)

The raw data and embedding generation code are not included. The processing steps below are the order in which the included scripts consume each other's output:

```
merger.py            -> data/processed/banking.json   (Banking only)
merge_and_convert.py -> data/processed/final_dataset.json, final_dataset.jsonl
chunker.py           -> data/processed/chunks.jsonl
chunks_to_txt.py     -> data/processed/chunks_reference*.txt   (optional, for reference)
setup_chromadb.py    -> loads chunks.jsonl + embeddings.npy + chunk_ids.json into ChromaDB
```

### 4. Run the app

```bash
uvicorn main:app --host 0.0.0.0 --port 8001
```

Open `http://localhost:8001`. The first start loads the embedding model and the BM25 index, which takes a little while.

### API

```http
POST /query
{ "question": "What is the penalty for failing to file a SAR?", "industry": "Banking" }
```

The response contains the answer, the sources used, the verification report and the claim-check result. `GET /health` returns the ChromaDB record count and BM25 chunk count.

---

## Limitations

Listed openly so the project is judged for what it is:

- **Data pipeline is not fully reproducible from scratch.** The system itself runs end to end using the hosted dataset and index, but the data collection scripts (scraping and API collection) and the code that produced `embeddings.npy` are not included, and `merger.py` only covers the Banking industry. Rebuilding the dataset from the original sources would need those missing pieces.
- **Answers can be wrong or outdated.** The system is only as good as the ingested text. Some source records describe older versions of a rule (for example historical penalty amounts or coverage limits), and the verification layer checks agreement with the retrieved context, not whether the context itself is current. Always confirm against the official source.
- **Verification is a signal, not a guarantee.** The overlap score is lexical, and the claim check uses an LLM that can itself make mistakes.
- **Hybrid merging is simple.** Dense similarity and a scaled BM25 score are sorted together directly. These scores are not on the same scale, so a rank-based method would be more principled.
- **No evaluation set yet.** There are no formal retrieval or answer-faithfulness metrics, only manual testing.
- **Not legal advice.** This is a learning and portfolio project.

---

## Possible next steps

- Reciprocal Rank Fusion for hybrid retrieval
- Cross-encoder reranking
- A labelled evaluation set with retrieval and faithfulness metrics
- Moving file paths and model settings fully into configuration
- Freshness checks for amended or repealed provisions

---

## Author

**Varnika** · [LinkedIn](https://www.linkedin.com/in/varnika-sharma-029a1539b/) · [GitHub](https://github.com/varnikasharma155-cell)
