"""
FASTAPI SERVER
===============
This wraps the query pipeline in an HTTP API.

Endpoints:
  POST /chat    — Send a question, get an answer + retrieved context
  GET  /health  — Check if the server is running

Run with:
  uvicorn src.app:app --reload --port 8000

Then test with:
  curl -X POST http://localhost:8000/chat \
    -H "Content-Type: application/json" \
    -d '{"question": "What is Manimala'\''s current role?"}'
"""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
import anthropic

load_dotenv()

# ---------------------------------------------------------------------------
# Global resources (loaded once at startup)
# ---------------------------------------------------------------------------
# We store these in a dict so we can initialize them in the lifespan handler.
resources = {}

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about a person's resume.

RULES:
1. Only answer based on the provided resume context below.
2. If the context doesn't contain enough information to answer, say so honestly.
3. Be concise and specific. Cite details from the resume when possible.
4. Do not make up information that isn't in the context.
5. When asked about skills, experience, or qualifications, reference specific
   roles, companies, and time periods from the resume.
"""


# ---------------------------------------------------------------------------
# Lifespan: load models once at startup, clean up on shutdown
# ---------------------------------------------------------------------------
# This runs ONCE when the server starts. Loading the embedding model here
# means we don't reload it on every request (which would be slow).

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Loading embedding model...")
    resources["embedding_model"] = SentenceTransformer("all-MiniLM-L6-v2")

    print("🗄️  Connecting to ChromaDB...")
    db_path = os.path.join(BASE_DIR, "chroma_db")
    client = chromadb.PersistentClient(path=db_path)
    resources["collection"] = client.get_collection(name="resume")

    print("🔑 Initializing Claude client...")
    resources["claude"] = anthropic.Anthropic()

    print("✅ Server ready!")
    yield
    print("👋 Shutting down...")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Chat with Resume",
    description="Ask questions about Manimala Chandra's resume using RAG",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow frontend (running on a different port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class HistoryMessage(BaseModel):
    role: str       # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    history: list[HistoryMessage] = []  # previous conversation turns
    top_k: int = 5  # how many chunks to retrieve (default 5)


# Max number of history exchanges to send to Claude (to control token usage).
# Each exchange = 1 user message + 1 assistant message = 2 entries.
MAX_HISTORY_MESSAGES = 20  # last 10 exchanges


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]       # the retrieved chunks (so user can see what was used)
    similarity_scores: list[float]  # how relevant each chunk was


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check():
    """Simple health check — returns OK if the server is running."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Main RAG endpoint. The flow:
    1. Embed the question
    2. Search ChromaDB for similar chunks
    3. Build a prompt with the context
    4. Call Claude
    5. Return the answer + sources
    """
    model = resources["embedding_model"]
    collection = resources["collection"]
    claude = resources["claude"]

    # 1. Embed the question
    question_embedding = model.encode([request.question]).tolist()

    # 2. Search for relevant chunks
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=request.top_k,
    )
    retrieved_chunks = results["documents"][0]
    distances = results["distances"][0]
    similarity_scores = [round(1 - d, 3) for d in distances]

    # 3. Build prompt with conversation history
    #
    # The messages array sent to Claude looks like:
    #   [
    #     {role: "user",      content: "previous question 1"},
    #     {role: "assistant", content: "previous answer 1"},
    #     {role: "user",      content: "previous question 2"},
    #     {role: "assistant", content: "previous answer 2"},
    #     {role: "user",      content: "[resume context] + current question"},
    #   ]
    #
    # Only the LAST user message includes the resume context.
    # Prior turns are passed as-is so Claude can resolve references
    # like "there", "that role", "tell me more", etc.

    context = "\n\n---\n\n".join(retrieved_chunks)
    current_message = f"""Here are the relevant sections from the resume:

{context}

---

Question: {request.question}"""

    # Build messages: history (capped) + current question with context
    messages = []
    history_to_send = request.history[-MAX_HISTORY_MESSAGES:]
    for msg in history_to_send:
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": current_message})

    # 4. Call Claude with full conversation
    response = claude.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=messages,
    )

    answer = response.content[0].text

    # 5. Return answer + sources
    return ChatResponse(
        answer=answer,
        sources=retrieved_chunks,
        similarity_scores=similarity_scores,
    )


# ---------------------------------------------------------------------------
# Serve Frontend
# ---------------------------------------------------------------------------
# The root URL "/" serves the chat UI. Static files (CSS/JS if split later)
# are served from the /static directory.

STATIC_DIR = os.path.join(BASE_DIR, "static")


@app.get("/")
def serve_frontend():
    """Serve the chat UI at the root URL."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
