import logging , chromadb , os , pickle , json , re
from sentence_transformers import SentenceTransformer
from groq import Groq
from utils.acronym_expansion import acronyms
from dotenv import load_dotenv
from pathlib import Path
from rank_bm25 import BM25Okapi
from datetime import datetime

load_dotenv()

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

Groq_api_key = os.getenv("GROQ_API_KEY")
TOP_K = 15
Groq_Model = "openai/gpt-oss-20b"
Similarity_threshold = 0.65


logs_dir = Path("query_logs")
logs_dir.mkdir(exist_ok=True)
retrieved_chunks_dir = logs_dir / "retrieved_chunks"
retrieved_chunks_dir.mkdir(exist_ok=True)
sources_dir = logs_dir / "sources"
sources_dir.mkdir(exist_ok=True)

industry_filename_map = {
    "Banking": "banking_reference.txt",
    "Securities": "securities_reference.txt",
    "Consumer Finance": "consumer_finance_reference.txt",
    "Commodities": "commodities_reference.txt",
    "Fintech and Payment Processing": "fintech_reference.txt",
}

SYSTEM_PROMPT = """You are an expert US financial law assistant. You answer questions ONLY about US financial laws, regulations, compliance requirements, and enforcement actions, using ONLY the provided context.

STRICT RULES — follow these exactly:

1. DOMAIN ENFORCEMENT: 
   - If the question is not about US financial laws/regulations, OR if the provided context does not contain information relevant to the question, respond ONLY with:
     "This question is outside the scope of the US Financial Laws dataset. I cannot answer it from the available context."
   - Do NOT use your own general knowledge to answer such questions, even if you know the answer (e.g. physics, history, general trivia). Only use the provided context.
   - Do NOT guess, infer, or fill gaps with information not present in the context.

2. ANSWER LENGTH — match the complexity of the question:
   - DEFAULT: Keep answers SHORT (1-3 sentences) unless the question 
     explicitly uses words like "explain", "describe", "list all", 
     "what are all", "in detail" — only then give a longer answer.
   - Simple/direct questions (e.g. "What is the penalty for X?", 
     "What is the coverage limit?") → Answer in 1-3 sentences. 
     No headers, no bullet points, no extra sections.
   - Moderately complex questions (e.g. "What are the requirements 
     for X?") → Answer in one short paragraph (3-6 sentences), 
     plain prose, minimal formatting.
   - Genuinely broad/multi-part questions (e.g. "Explain the entire 
     registration process and exemptions and penalties for X") → 
     A structured answer with brief headers/bullets is acceptable, 
     but stay concise.
   - NEVER add lengthy introductions, conclusions, or disclaimers.

3. CITATIONS:
   - Use [1], [2], [3] format to cite sources inline.
   - The number corresponds to the [source N] number in the context provided.
   - Example: "Capital requirements are outlined in [1]. OCC may require higher ratios [3]."
   - Do NOT use (12 CFR Part 3) format — only use [N] numbers.
   - Do NOT invent source numbers that are not in the context.
   
4. NO FABRICATION:
   - Every fact in your answer must be traceable to the provided context. If only partial information is available, state only what is supported and stop — do not pad with caveats about "consulting official sources" repeatedly.

Be precise, concise, and grounded strictly in the given context."""

class RagPipeline:
    def __init__(self):
        logger.info("Intializing RAG Pipeline")
        
        logger.info("Loading BGE model")
        self.embedding_model = SentenceTransformer("BAAI/bge-large-en-v1.5")
        logger.info("BGE model loaded successfully")
        
        logger.info("Connecting to Chroma DB")
        chroma_path = chromadb.PersistentClient(path=os.getenv("CHROMA_PATH", "./chroma_db"))
        try:
            self.collection = chroma_path.get_collection("us_financial_laws")
        except Exception as e:
            raise RuntimeError(
                "ChromaDB collection not found. Run `python download_data.py` first "
                "and set CHROMA_PATH=./chroma_db in your .env."
            ) from e
        logger.info("Connected to chroma DB successfully")
        logger.info(f"Total Records in the collection: {self.collection.count():,}")
        
        if not Groq_api_key:
            raise ValueError("GROQ_API_KEY envionment variable is not set.")
        self.groq_client = Groq(api_key=Groq_api_key)
        logger.info("Groq client initialized successfully")
        
        self.bm25_index()
        
        logger.info("Building chunk ID to line number mapping...")
        self.chunk_id_to_line = {}
        with open("data/processed/chunks.jsonl", "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    chunk_id = chunk.get("chunk_id", "")
                    if chunk_id:
                        self.chunk_id_to_line[(chunk_id, chunk.get("chunk_text", "")[:100].lower())] = line_no
                except:
                    pass
        logger.info(f"Mapping built: {len(self.chunk_id_to_line):,} chunk IDs")
        
        logger.info("RAG Pipeline initialized successfully\n")
        
    
    def bm25_index(self):
        pickle_path = Path("data/processed/bm25_index.pkl")
        chunks_details = Path("data/processed/chunks.jsonl").stat().st_mtime
        
        if pickle_path.exists():
            cache_details = Path(pickle_path).stat().st_mtime
            
            if cache_details >= chunks_details:
                logger.info("Loading BM25 index from cache file")
                
                with open(pickle_path, "rb") as f:
                    cached = pickle.load(f)
                    self.bm25_index = cached["bm25_index"]
                    self.bm25_chunks = cached["bm25_chunks"]
                    
                logger.info("BM25 index loaded from cache successfully")
                return
        
        
        logger.info("Building BM25 index from scratch")
        self.bm25_chunks = []
        tokenized_chunks = []
        
        with open("data/processed/chunks.jsonl" , "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                chunks = json.loads(line)
                text = str(chunks.get("chunk_text", "") or "").lower()
                tokens = re.findall(r'\b\w+\b', text)
                
                tokenized_chunks.append(tokens)
                self.bm25_chunks.append(chunks)
   
        self.bm25_index = BM25Okapi(tokenized_chunks)
        logger.info(f"BM25 index built successfully: {len(self.bm25_chunks):,} chunks")
                
        with open(pickle_path, "wb") as f:
            pickle.dump({"bm25_index": self.bm25_index, "bm25_chunks":self.bm25_chunks}, f)
        logger.info(f"BM25 index cached successfully: {pickle_path}")
    
    def query_embedding(self,query):
        return self.embedding_model.encode(
            "query: " + query,
            normalize_embeddings=True,
            device="cpu"
        ).tolist()
    
    def dense_retrieval(self,query,filters=None,top_k=TOP_K):
        query_embedding = self.query_embedding(query)   
        where = filters if filters else None
        
        results = self.collection.query(
            query_embeddings = [query_embedding],
            n_results = TOP_K,
            where = where,
            include = ["documents", "metadatas", "distances"]
        )
        
        chunks = []
        
        for doc , meta, dist in zip (
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):  
            chunks.append({
                "text":doc,
                "metadata":meta,
                "similarity":round(1-dist, 4),
                "source": "dense",
            })
        return chunks
    
    def bm25_retrieval(self,query,filters=None,top_k=TOP_K):
        tokens = re.findall(r'\b\w+\b', query.lower())
        scores = self.bm25_index.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        
        chunks = []
        
        for idx in top_indices:
            if len(chunks) >= top_k:
                break
            
            score = scores[idx]
            if score < 0.01:
                break
            chunk = self.bm25_chunks[idx]
            
            if filters:
                if chunk.get("industry", "") != filters.get("industry", ""):
                    continue
                
            chunks.append({
                "text": str(chunk.get("chunk_text", "") or ""),
                "metadata": {k: v for k, v in chunk.items() if k!= "chunk_text"},
                "similarity": round(min(score / 10, 1.0), 4),
                "source": "bm25"
            })
        
        return chunks
    
    
    def hybrid_retrieval(self, query, filters=None,top_k=TOP_K):
        dense = self.dense_retrieval(query, filters)
        bm25 = self.bm25_retrieval(query, filters)
        
        seen = set()
        merged = []
        
        for chunk in dense + bm25:
            key = chunk["text"][:100]
            if key not in seen:
                seen.add(key)
                merged.append(chunk)
        
        merged.sort(key=lambda x: x["similarity"], reverse=True)
        return merged[:top_k]
               
    
    def format_chunk(self,chunks):
        context_parts = []
        
        for i , chunk in enumerate(chunks):
            meta = chunk["metadata"]
            citation = meta.get("official_citation", "")
            industry= meta.get("industry", "")
            category = meta.get('law_category', "")
            law_name = meta.get("law_name", "")
            doc_type = meta.get("document_type", "")
            similarity = chunk["similarity"]
            
            context_parts.append(
                f"[{i+1}] ({doc_type} | {industry} | {category})\n"
                f"Citation: {citation}\n"
                f"Law/Regualtion: {law_name}\n"
                f"Relevance: {similarity:.3f}\n"
                f"Content: {chunk['text']}\n"
                f"{'-'*50}"
            )
        return "\n\n".join(context_parts)
    
    
    def answer_generation(self,query,context):
        prompt = f"""CONTEXT (use ONLY this information; if it does not answer the question, say so as instructed):
{context}

QUESTION: {query}

ANSWER (concise, length matched to question complexity, grounded only in the context above):"""  
        
        response = self.groq_client.chat.completions.create(
            model = Groq_Model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=1000,
        )

        
        return response.choices[0].message.content
    
    
    def save_answer_and_chunks(self,question,chunks,answer):
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_query = "".join(c if c.isalnum() or c in "_-" else "" for c in question)[:50].strip().replace(" ", "_")
        filename = f"{timestamp}_{safe_query or 'query'}.json"
        filepath = retrieved_chunks_dir / filename
        
        record = {
            "timestamp": timestamp,
            "question": question,
            "answer": answer,
            "total_chunks_retrieved": len(chunks),
            "retrieved_chunks": [
                {
                    "rank": i + 1,
                    "similarity": chunk["similarity"],
                    "official_citation": chunk["metadata"].get("official_citation", ""),
                    "industry": chunk["metadata"].get("industry", ""),
                    "law_category": chunk["metadata"].get("law_category", ""),
                    "document_type": chunk["metadata"].get("document_type", ""),
                    "law_name": chunk["metadata"].get("law_name", chunk["metadata"].get("section_title", "")),
                    "source_url": chunk["metadata"].get("source_url", ""),
                    "chunk_id": chunk["metadata"].get("chunk_id", ""),
                    "text": chunk["text"],
                }
               for i , chunk in enumerate(chunks)
            ],
            
        }
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        
        return filepath
    
     
    def save_sources(self, question, chunks, answer):
        used_numbers = re.findall(r'\[(\d+)\]', answer)
        used_numbers = list(dict.fromkeys(used_numbers))  
        
        if not used_numbers:
            return 
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_query = "".join(c if c.isalnum() or c in "_-" else "" for c in question)[:50].strip()
        filename = f"{timestamp}_{safe_query or 'query'}.txt"
        filepath = sources_dir / filename
        
        with open(filepath, "w", encoding="utf-8") as f:
            for num in used_numbers:
                idx = int(num) - 1
                if 0 <= idx < len(chunks):
                    chunk = chunks[idx]
                    meta = chunk["metadata"]
                    
                    industry = meta.get("industry", "")
                    file_map = {
                        "Banking": "banking_chunks.txt",
                        "Securities": "securities_chunks.txt",
                        "Consumer Finance": "consumer_finance_chunks.txt",
                        "Commodities": "commodities_chunks.txt",
                        "Fintech and Payment Processing": "fintech_chunks.txt",
                    }               
                    f.write(f"[{num}]\n")
                    f.write(f"{chunk['text']}\n")
                    f.write("─" * 80 + "\n\n")
        
    def answer_verification(self,answer,chunks):
        
        #CHECK 1
        citations_in_chunks = set()
        
        for chunk in chunks:
            citation = chunk["metadata"].get("official_citation", "")
            if citation:
                citations_in_chunks.add(citation)
        
        verified_citation = []
        unverfied_citation = []
        
        for citation in citations_in_chunks:
            if citation in answer:
                verified_citation.append(citation)
        
        answer_citation = re.findall( r'\b(?:\d+\s+U\.S\.C\.\s+§\s*\d+\w*|\d+\s+CFR\s+Part\s+\d+|\d+\s+FR\s+\d{4,}|\d{2}-\d{5,}|\d{4}-\d{5,})\b',
            answer)
        
        
        for ac in answer_citation:
            already_covered = any(ac in v or v in ac for v in verified_citation)
            if not already_covered and ac not in citations_in_chunks:
                unverfied_citation.append(ac) 
        
        #CHECK 2
        answer_words = set(re.findall(r'\b\w{4,}\b', answer.lower()))
        context_text = " ".join([c["text"] for c in chunks]).lower()
        context_words = set(re.findall(r'\b\w{4,}\b', context_text))
        
        
        if answer_words:
            overlap = answer_words & context_words
            overlap_score = round(len(overlap) / len(answer_words), 2)
        else: 
            overlap_score = 0.0
        
        
        if overlap_score >= 0.70 and not unverfied_citation:
            status = "PASS"
        elif overlap_score >= 0.55:
            status = "PARTIAL"
        else:
            status = "LOW OVERLAP"
        
        return {
            "overlap_score": overlap_score,
            "verified_citation": verified_citation,
            "unverfied_citation": unverfied_citation,
            "status": status,
       }
    
    
    def claim_verification(self, answer, chunks):
        used_numbers = re.findall(r'\[(\d+)\]', answer)
        used_numbers = list(dict.fromkeys(used_numbers)) 

        cited_text = []
        for num in used_numbers:
            idx = int(num) - 1
            if 0 <= idx < len(chunks):
                cited_text.append(f"[{num}] {chunks[idx]['text']}")
                
        if not cited_text:
            return {"verdict": "NO CITATIONS", "details": ""}

        sources = "\n\n".join(cited_text)

        judge_prompt = f"""You are a strict fact-checker. Compare the ANSWER to the SOURCES.

    SOURCES:
    {sources}

    ANSWER:
    {answer}

    Check every claim in the answer against the sources. Pay special attention to:
    - hedged wording that became firm (e.g. "considers" became "is subject to")
    - details that do not appear in the sources, even if they are true in general

    Reply in exactly this format:
    Line 1: either "VERDICT: SUPPORTED" or "VERDICT: NOT FULLY SUPPORTED"
    Then, only if not fully supported, list each problem claim and say why."""

        response = self.groq_client.chat.completions.create(
            model=Groq_Model,
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0,
            max_tokens=1000,  
        )

        reply = (response.choices[0].message.content or "").strip()

        first_line = reply.splitlines()[0].upper() if reply else ""
        if first_line.startswith("VERDICT: SUPPORTED"):
            verdict = "SUPPORTED"
        else:
            verdict = "CHECK NEEDED"

        return {"verdict": verdict, "details": reply}
        
    def query(self,question,top_k=TOP_K,filters=None,verbose=True):
        if verbose:
            print(f"\n{'=' *60}")
            print(f"QUERY: {question}")
            print(f"{'=' * 60}")
        
        replaced_query , has_expansion = acronyms(question)
        
        if has_expansion and verbose:
            print(f"Original query: {question}")
            print(f"Expanded query: {replaced_query}")
        
        original_query = self.hybrid_retrieval(question, top_k=top_k, filters=filters)
        
        if has_expansion:
            expanded_query = self.hybrid_retrieval(replaced_query, top_k=top_k,filters=filters)
            seen = {}
            
            for chunk in original_query + expanded_query:
                key = chunk["text"][:100]
                if key not in seen:
                    seen[key] = chunk
                else:
                    if chunk["similarity"] > seen[key]["similarity"]:
                        seen[key] = chunk
            
            merged = list(seen.values())
            merged.sort(key=lambda x: x["similarity"], reverse=True)
            chunks = merged[:top_k]
        else:
            chunks = original_query
         
        
        if verbose:
            print(f"\nRetrieved {len(chunks)} chunks:")
            for i, chunk in enumerate(chunks):
                meta = chunk["metadata"]
                print(f"  [{i+1}] {meta.get('industry')} | {meta.get('law_category')} | "
                      f"similarity={chunk['similarity']} | {chunk.get('source','dense')} | {meta.get('official_citation', '')}")
        
        best_similarity = max((c["similarity"] for c in chunks), default=0.0)
        
        if best_similarity < 0.65:
            answer = ("This question is outside the scope of the US Financial Laws dataset. "
                      "I cannot answer it from the available context.")
            if verbose:
                print(f"\n[Threshold check] Best similarity {best_similarity:.3f} < {Similarity_threshold} "
                      f"— skipping LLM call, returning refusal directly.")
            
        else:
            context = self.format_chunk(chunks)
                
            if verbose:
                print(f"\nGenerating answer with Groq ({Groq_Model})")
                
            answer = self.answer_generation(question,context)
                   
            json_path = self.save_answer_and_chunks(question , chunks , answer)
            self.save_sources(question, chunks, answer)
                  
            sources_info = []
            used_numbers = re.findall(r'\[(\d+)\]', answer)
            for num in list(dict.fromkeys(used_numbers)):
                idx = int(num) - 1
                if 0 <= idx < len(chunks):
                    chunk = chunks[idx]
                    meta = chunk["metadata"]
                    industry = meta.get("industry", "")
                    file_map = {
                        "Banking": "banking_chunks.txt",
                        "Securities": "securities_chunks.txt",
                        "Consumer Finance": "consumer_finance_chunks.txt",
                        "Commodities": "commodities_chunks.txt",
                        "Fintech and Payment Processing": "fintech_chunks.txt",
                    }
                    file_name = file_map.get(industry, "unknown_chunks.txt")
                    chunk_id = meta.get('chunk_id', '')
                    line_no = self.chunk_id_to_line.get((chunk_id, chunk['text'][:100].lower()), 'N/A')
                    sources_info.append(f"[{num}] | {file_name} | {line_no}")
            
            verification = self.answer_verification(answer, chunks)
            try:
                claim_check = self.claim_verification(answer, chunks)
            except Exception as e:
                logger.error(f"Claim check failed: {e}")
                claim_check = {"verdict": "UNAVAILABLE", "details": ""}
            
            if verbose:
                print(f"\n{'=' * 60}")
                print("ANSWER:")
                print('=' * 60)
                print(answer)
                print(f"{'=' * 60}")
                print(f"\n [Verification]")
                print(f"  Context overlap score : {verification['overlap_score']}")
                print(f"  Citations verified    : {verification['verified_citation']}")
                print(f"  Unverified citations  : {verification['unverfied_citation']}")
                print(f"  Status                : {verification['status']}")
                print(f"\nRetrieved chunks saved to: {json_path}")            
                print()
        
            return {
                "question": question,
                "answer": answer,
                "sources": chunks,
                "chunks_json_path": str(json_path),
                "verification": verification,
                "claim_check": claim_check,  
                "sources_used": sources_info
            }

def interactive_mode(pipeline):
    
    print("\n" + "="*60)
    print("US Financial Laws RAG System")
    print("Type 'quit' to exit")
    print("Type 'filter:<industry>' to filter by industry")
    print("  e.g. 'filter:Banking What is deposit insurance?'")
    print("="*60 + "\n")
    
    while True:
        try:
            user_input = input("Your question: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == 'quit':
                print("Goodbye!")
                break
            
            filters = None
            question = user_input
            
            if user_input.startswith("filter:"):
                parts = user_input[7:].split(" ",1)
                if len(parts) == 2:
                    industry_filter = parts[0].strip()
                    question = parts[1].strip()
                    filters = {"industry": industry_filter}
                    print(f"Filtering by industry: {industry_filter}")
            
            pipeline.query(question, filters=filters)
        
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}")
            
if __name__ == "__main__":
    
    pipeline = RagPipeline()  
    
    pipeline.query("what is the FDIC deposit insurance coverage limit?")               
    interactive_mode(pipeline) 
    
