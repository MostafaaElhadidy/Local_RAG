"""
RAG Chatbot Backend — Encyclopedia of Ancient Egypt
Uses Ollama for LLM + ChromaDB for vector store + sentence-transformers for embeddings
"""

import os
import re
import json
import httpx
import pdfplumber
import chromadb
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────
PDF_PATH = Path(__file__).parent.parent / "pdf" / "encyclopedia.pdf"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHUNK_SIZE = 400          # words per chunk
CHUNK_OVERLAP = 50        # overlap words
TOP_K = 4                 # chunks to retrieve
EMBED_MODEL = "all-MiniLM-L6-v2"

# ── Greeting detection ────────────────────────────────────────────────────────
GREETINGS = {
    r"\b(hi|hello|hey|howdy|greetings|salam|مرحبا|السلام عليكم)\b": (
        "Hi there! 👋 How are you doing today? I'm your Ancient Egypt knowledge assistant. "
        "I can answer any questions about ancient Egyptian history, pharaohs, gods, culture, and more "
        "based on Margaret Bunson's *Encyclopedia of Ancient Egypt*. How can I help you today?"
    ),
    r"\bhow are you\b": (
        "I'm doing great, thank you for asking! 😊 Ready to explore the wonders of Ancient Egypt with you. "
        "What would you like to know?"
    ),
    r"\bthank(s| you)\b": (
        "You're welcome! Feel free to ask anything else about Ancient Egypt. 🏺"
    ),
    r"\b(bye|goodbye|see you|cya)\b": (
        "Goodbye! It was a pleasure exploring Ancient Egypt with you. Come back anytime! 👋"
    ),
    r"\bwhat can you do\b|\bwhat are you\b|\bwho are you\b": (
        "I'm an AI chatbot specialized in **Ancient Egyptian history**! 🏛️\n\n"
        "I can answer questions about:\n"
        "- Pharaohs & dynasties\n"
        "- Gods & mythology\n"
        "- Monuments & temples\n"
        "- Daily life, culture & society\n"
        "- Military history & trade\n\n"
        "All my answers come directly from Margaret Bunson's *Encyclopedia of Ancient Egypt*. "
        "Just ask me anything!"
    ),
}

# ── App init ──────────────────────────────────────────────────────────────────
app = FastAPI(title="Ancient Egypt RAG Chatbot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount frontend
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

# ── Global state ──────────────────────────────────────────────────────────────
embed_model: Optional[SentenceTransformer] = None
chroma_collection = None
is_ready = False
init_error = ""

# ── Schemas ───────────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str
    model: str = "llama3.2"

class AskResponse(BaseModel):
    answer: str
    chunks_used: List[str]
    is_greeting: bool = False

class ModelsResponse(BaseModel):
    models: List[str]

# ── PDF chunking ──────────────────────────────────────────────────────────────
def extract_and_chunk_pdf(pdf_path: Path) -> List[dict]:
    """Extract text from PDF and split into overlapping word-based chunks."""
    print(f"📄 Extracting text from {pdf_path}...")
    
    full_text = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                full_text.append(text.strip())
    
    combined = "\n".join(full_text)
    words = combined.split()
    
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for i in range(0, len(words), step):
        chunk_words = words[i : i + CHUNK_SIZE]
        if len(chunk_words) < 30:  # skip tiny trailing chunks
            continue
        chunks.append({
            "id": f"chunk_{i}",
            "text": " ".join(chunk_words),
        })
    
    print(f"✅ Created {len(chunks)} chunks from {len(words)} words")
    return chunks

# ── Vector store ──────────────────────────────────────────────────────────────
def build_or_load_vectorstore(chunks: List[dict]):
    """Build ChromaDB collection or load existing one."""
    global embed_model
    
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    
    # Check if already indexed
    existing = [c.name for c in client.list_collections()]
    if "ancient_egypt" in existing:
        print("✅ Loading existing ChromaDB collection...")
        return client.get_collection("ancient_egypt")
    
    print("🔨 Building vector store (first run — may take a minute)...")
    collection = client.create_collection(
        "ancient_egypt",
        metadata={"hnsw:space": "cosine"}
    )
    
    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    
    # Batch embed
    print(f"🧠 Embedding {len(texts)} chunks with {EMBED_MODEL}...")
    embeddings = embed_model.encode(texts, batch_size=32, show_progress_bar=True).tolist()
    
    # Add in batches of 500
    batch = 500
    for i in range(0, len(texts), batch):
        collection.add(
            ids=ids[i:i+batch],
            documents=texts[i:i+batch],
            embeddings=embeddings[i:i+batch],
        )
    
    print(f"✅ Vector store built with {collection.count()} chunks")
    return collection

# ── Retrieval ─────────────────────────────────────────────────────────────────
def retrieve(query: str, k: int = TOP_K) -> List[str]:
    query_embedding = embed_model.encode([query]).tolist()
    results = chroma_collection.query(
        query_embeddings=query_embedding,
        n_results=k,
    )
    return results["documents"][0]

# ── Ollama LLM call ───────────────────────────────────────────────────────────
async def call_ollama(model: str, prompt: str) -> str:
    system = (
        "You are a knowledgeable assistant specializing in Ancient Egypt. "
        "Answer ONLY based on the provided context from the Encyclopedia of Ancient Egypt by Margaret Bunson. "
        "If the answer is not found in the context, say: 'I couldn't find information about that in the encyclopedia. "
        "Please try rephrasing your question or ask about a different topic.' "
        "Do not use any external knowledge. Be concise and accurate."
    )
    
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"]

# ── Greeting check ────────────────────────────────────────────────────────────
def check_greeting(text: str) -> Optional[str]:
    lower = text.lower().strip()
    for pattern, reply in GREETINGS.items():
        if re.search(pattern, lower):
            return reply
    return None

# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global embed_model, chroma_collection, is_ready, init_error
    try:
        print("🚀 Starting RAG system...")
        
        if not PDF_PATH.exists():
            raise FileNotFoundError(f"PDF not found at {PDF_PATH}")
        
        print(f"📦 Loading embedding model: {EMBED_MODEL}")
        embed_model = SentenceTransformer(EMBED_MODEL)
        
        chunks = extract_and_chunk_pdf(PDF_PATH)
        chroma_collection = build_or_load_vectorstore(chunks)
        
        is_ready = True
        print("🎉 RAG system ready!")
    except Exception as e:
        init_error = str(e)
        print(f"❌ Startup error: {e}")

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
async def index():
    index_path = frontend_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Ancient Egypt RAG API — visit /docs"}

@app.get("/health")
async def health():
    return {
        "status": "ok" if is_ready else "initializing",
        "ready": is_ready,
        "error": init_error or None,
        "chunks_indexed": chroma_collection.count() if chroma_collection else 0,
    }

@app.get("/models", response_model=ModelsResponse)
async def list_models():
    """Fetch available models from local Ollama instance."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            r.raise_for_status()
            data = r.json()
            models = [m["name"] for m in data.get("models", [])]
            return {"models": models if models else ["llama3.2"]}
    except Exception:
        return {"models": ["llama3.2"]}

@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    if not is_ready:
        raise HTTPException(503, detail=f"System not ready yet. {init_error}")
    
    question = req.question.strip()
    if not question:
        raise HTTPException(400, detail="Question cannot be empty")
    
    # Check for greeting/small-talk first
    greeting_reply = check_greeting(question)
    if greeting_reply:
        return AskResponse(answer=greeting_reply, chunks_used=[], is_greeting=True)
    
    # RAG pipeline
    chunks = retrieve(question)
    context = "\n\n---\n\n".join(chunks)
    
    prompt = (
        f"Context from the Encyclopedia of Ancient Egypt:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer based solely on the context above:"
    )
    
    answer = await call_ollama(req.model, prompt)
    
    return AskResponse(
        answer=answer,
        chunks_used=chunks,
        is_greeting=False,
    )


# ── Evaluation endpoints ─────────────────────────────────────────────────────
from evaluator import EvalSample, evaluate_sample, evaluate_batch

class EvalRequest(BaseModel):
    question: str
    answer: str
    contexts: List[str]
    ground_truth: Optional[str] = None
    model: str = "llama3.2"

class BatchEvalRequest(BaseModel):
    samples: List[EvalRequest]
    model: str = "llama3.2"

@app.post("/evaluate")
async def evaluate_single(req: EvalRequest):
    """Evaluate a single QA pair with all 4 RAGAS-style metrics."""
    if not is_ready:
        raise HTTPException(503, detail="System not ready yet.")
    sample = EvalSample(
        question=req.question,
        answer=req.answer,
        contexts=req.contexts,
        ground_truth=req.ground_truth,
    )
    from evaluator import evaluate_sample
    result = await evaluate_sample(sample, req.model)
    return {
        "scores": {
            "faithfulness":      result.faithfulness,
            "answer_relevancy":  result.answer_relevancy,
            "context_precision": result.context_precision,
            "context_recall":    result.context_recall,
        },
        "details": {
            "faithfulness":      result.faithfulness_detail,
            "answer_relevancy":  result.relevancy_detail,
            "context_precision": result.precision_detail,
            "context_recall":    result.recall_detail,
        }
    }

@app.post("/evaluate/batch")
async def evaluate_batch_endpoint(req: BatchEvalRequest):
    """Evaluate multiple QA pairs and return per-sample + aggregate scores."""
    if not is_ready:
        raise HTTPException(503, detail="System not ready yet.")
    from evaluator import EvalSample, evaluate_batch
    samples = [
        EvalSample(
            question=s.question,
            answer=s.answer,
            contexts=s.contexts,
            ground_truth=s.ground_truth,
        )
        for s in req.samples
    ]
    results = await evaluate_batch(samples, req.model)
    per_sample_out = []
    for i, r in enumerate(results["per_sample"]):
        per_sample_out.append({
            "question": req.samples[i].question,
            "scores": {
                "faithfulness":      r.faithfulness,
                "answer_relevancy":  r.answer_relevancy,
                "context_precision": r.context_precision,
                "context_recall":    r.context_recall,
            }
        })
    return {
        "per_sample": per_sample_out,
        "aggregate":  results["aggregate"],
    }
