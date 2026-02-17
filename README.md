# Chat with Resume

A **Retrieval-Augmented Generation (RAG)** application that lets you have a conversation with a resume. Built from scratch — no LangChain, no abstractions — to understand every step of the RAG pipeline.

**Stack**: Python | FastAPI | ChromaDB | Claude (Anthropic) | Sentence Transformers

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [System Architecture Diagram](#system-architecture-diagram)
- [Data Flow](#data-flow)
  - [Ingestion Pipeline](#1-ingestion-pipeline)
  - [Query Pipeline](#2-query-pipeline)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Key Design Decisions](#key-design-decisions)
- [Future Scalability](#future-scalability)

---

## Architecture Overview

The system has two main pipelines:

| Pipeline | Purpose | When it runs |
|----------|---------|-------------|
| **Ingestion** | PDF → Chunks → Embeddings → Vector DB | Once per resume |
| **Query** | Question → Retrieve → Augment → Generate | Every chat message |

The core RAG idea: instead of sending the entire resume to Claude, we **retrieve only the relevant sections** and include them as context. This keeps responses accurate, reduces token usage, and prevents hallucination.

---

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CHAT WITH RESUME                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐         ┌──────────────────────────────────────┐  │
│  │              │  HTTP   │          FastAPI Server               │  │
│  │   Browser    │────────►│            (app.py)                  │  │
│  │   Chat UI    │◄────────│                                      │  │
│  │              │         │  ┌─────────┐  ┌────────┐  ┌───────┐ │  │
│  │ - Dark/Light │         │  │Embedding│  │ChromaDB│  │Claude │ │  │
│  │ - History    │         │  │ Model   │  │ Vector │  │  API  │ │  │
│  │ - Sources    │         │  │(MiniLM) │  │  Store │  │       │ │  │
│  └──────────────┘         │  └─────────┘  └────────┘  └───────┘ │  │
│                           └──────────────────────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │              Ingestion Pipeline (ingest.py)                  │   │
│  │   PDF ──► Text ──► Sections ──► Chunks ──► Embeddings ──► DB│   │
│  └──────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Frontend      │     │   Backend        │     │  External       │
│   (index.html)  │     │   (app.py)       │     │  Services       │
├─────────────────┤     ├──────────────────┤     ├─────────────────┤
│ Chat interface  │     │ POST /chat       │     │ Claude API      │
│ Theme toggle    │     │ GET /health      │     │ (Generation)    │
│ Conversation    │     │ GET /            │     │                 │
│   memory        │     │ Embedding model  │     │                 │
│ Source viewer   │     │ Vector search    │     │                 │
│ Auto-resize     │     │ Prompt assembly  │     │                 │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

---

## Data Flow

### 1. Ingestion Pipeline

Runs **once** to process the resume PDF and store it in the vector database.

```
 ┌──────────┐     ┌──────────┐     ┌───────────┐     ┌──────────┐     ┌──────────┐
 │  Resume  │     │   Raw    │     │  Section  │     │  Embed   │     │ ChromaDB │
 │   PDF    │────►│   Text   │────►│  Chunks   │────►│  Vectors │────►│  Store   │
 │          │     │          │     │           │     │          │     │          │
 └──────────┘     └──────────┘     └───────────┘     └──────────┘     └──────────┘
   pypdf           clean_text()    split_into_       MiniLM-L6-v2     Persistent
   extract         remove dup      sections()        384 dimensions   local DB
                   headers         + sub_chunk()
```

**Step-by-step:**

| Step | Action | Detail |
|------|--------|--------|
| 1 | **Extract text** | `pypdf` reads all pages from the PDF |
| 2 | **Clean text** | Remove duplicate page headers (name/email repeated on each page) |
| 3 | **Split into sections** | 11 regex patterns detect section boundaries (Skills, each company, etc.) |
| 4 | **Sub-chunk** | Sections > 800 chars are split with 100-char overlap |
| 5 | **Embed** | `all-MiniLM-L6-v2` converts each chunk to a 384-dim vector |
| 6 | **Store** | Chunks + embeddings + section metadata saved to ChromaDB |

**Why section-aware chunking?** Fixed-size chunking (v1) split "Skills" and "Certifications" across chunk boundaries, causing retrieval to miss half the answer. Section-aware chunking (v2) keeps semantically related content together.

```
 v1 (Fixed 500-char):  "...AWS, Azure, GC│P, Docker..."   ← Skills split mid-list
 v2 (Section-aware):   "Skills: AWS, Azure, GCP, Docker, Kubernetes..."  ← Complete
```

---

### 2. Query Pipeline

Runs on **every chat message** from the user.

```
 ┌──────────┐     ┌──────────┐     ┌───────────┐     ┌──────────┐     ┌──────────┐
 │  User    │     │  Embed   │     │  Vector   │     │  Build   │     │  Claude  │
 │ Question │────►│ Question │────►│  Search   │────►│  Prompt  │────►│ Response │
 │          │     │          │     │ (top k=5) │     │          │     │          │
 └──────────┘     └──────────┘     └───────────┘     └──────────┘     └──────────┘
   "What are       [0.23, -0.1,    Cosine            System prompt     Grounded
    her skills?"    0.87, ...]     similarity         + history         answer
                                   ranking            + context
                                                      + question
```

**Detailed query flow with conversation memory:**

```
  Browser                    FastAPI                  ChromaDB          Claude API
    │                          │                        │                  │
    │  POST /chat              │                        │                  │
    │  {question, history}     │                        │                  │
    │─────────────────────────►│                        │                  │
    │                          │                        │                  │
    │                          │  1. Embed question     │                  │
    │                          │  (MiniLM-L6-v2)       │                  │
    │                          │                        │                  │
    │                          │  2. Query vectors      │                  │
    │                          │───────────────────────►│                  │
    │                          │   top 5 chunks         │                  │
    │                          │◄───────────────────────│                  │
    │                          │                        │                  │
    │                          │  3. Build messages:                       │
    │                          │     [history...] +                        │
    │                          │     [context + question]                  │
    │                          │                                           │
    │                          │  4. Generate answer                       │
    │                          │──────────────────────────────────────────►│
    │                          │         answer text                       │
    │                          │◄──────────────────────────────────────────│
    │                          │                        │                  │
    │  {answer, sources,       │                        │                  │
    │   similarity_scores}     │                        │                  │
    │◄─────────────────────────│                        │                  │
    │                          │                        │                  │
    │  5. Browser appends to   │                        │                  │
    │     chatHistory[]        │                        │                  │
    │                          │                        │                  │
```

**Conversation memory model:**
- History is stored **client-side** (`chatHistory[]` array in the browser)
- Each request sends the last 20 messages (10 exchanges) to maintain context
- Only the **last** user message includes resume chunks — prior turns are passed as-is
- This lets Claude resolve references like "tell me more about that role"

---

## Project Structure

```
chat-with-resume/
├── data/
│   └── ManimalaChandra_Resume_C3AI.pdf   # Source resume
├── chroma_db/                             # Vector database (gitignored)
├── src/
│   ├── ingest.py                          # Ingestion: PDF → ChromaDB
│   ├── query.py                           # CLI chat interface
│   └── app.py                             # FastAPI server + API
├── static/
│   └── index.html                         # Chat UI (single-file)
├── .env                                   # API key (gitignored)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com/)

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/ManimalaChandra/chat-with-resume.git
cd chat-with-resume

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
echo "ANTHROPIC_API_KEY=your-key-here" > .env

# 5. Ingest the resume (run once)
python src/ingest.py

# 6. Start the server
uvicorn src.app:app --reload --port 8000
```

Open http://localhost:8000 in your browser.

---

## Usage

### Web UI
Navigate to `http://localhost:8000` — type questions in the chat interface. Click the theme toggle for dark/light mode. Expand "View Sources" to see which resume chunks were retrieved.

### CLI
```bash
python src/query.py
```

### API
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What are her technical skills?"}'
```

With conversation history:
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Tell me more about the first one",
    "history": [
      {"role": "user", "content": "What companies has she worked at?"},
      {"role": "assistant", "content": "She has worked at C3 AI, Wells Fargo, NTT DATA, Cognizant, and TCS."}
    ]
  }'
```

---

## Key Design Decisions

| Decision | Why |
|----------|-----|
| **No LangChain** | Every step is explicit — easier to learn, debug, and customize |
| **Section-aware chunking** | Keeps skills, certs, and job details intact instead of splitting mid-sentence |
| **Client-side history** | Server stays stateless — no session storage needed, scales horizontally |
| **Single-file frontend** | No build step, no npm — just HTML/CSS/JS served by FastAPI |
| **Lifespan model loading** | Embedding model loads once at startup, not per-request |
| **ChromaDB (local)** | Zero infrastructure — persists to disk, no external DB needed |

---

## Future Scalability

### Current Limitations

| Area | Current State | Limitation |
|------|---------------|------------|
| Vector DB | ChromaDB (local disk) | Single machine, no replication |
| Embedding | Loaded in-process | Blocks the API server |
| LLM | Direct Anthropic API calls | No caching, no fallback |
| Frontend | Single HTML file | No component reuse |
| Auth | None | Anyone with the URL can use it |

### Scaling the RAG Pipeline

#### Phase 1: Production Hardening

```
┌─────────┐     ┌──────────┐     ┌───────────┐     ┌──────────┐
│ Nginx / │     │ FastAPI  │     │  Pinecone │     │  Claude  │
│ Cloud   │────►│ + Gunicorn│────►│  / Weaviate│────►│  API     │
│ Front   │     │ (workers)│     │  (managed)│     │+ cache   │
└─────────┘     └──────────┘     └───────────┘     └──────────┘
     │                │
     │           ┌────┴─────┐
     │           │  Redis   │
     │           │  Cache   │
     │           └──────────┘
     │
┌────┴─────┐
│  Auth    │
│  Layer   │
└──────────┘
```

| Change | What | Why |
|--------|------|-----|
| **Managed vector DB** | Pinecone, Weaviate, or Qdrant Cloud | Auto-scaling, replication, backups |
| **Response caching** | Redis cache for repeated questions | Reduce API costs, faster responses |
| **Rate limiting** | Limit requests per user/IP | Prevent API key abuse |
| **Auth layer** | API keys or OAuth | Control access |
| **Gunicorn workers** | Multiple FastAPI worker processes | Handle concurrent users |

#### Phase 2: Multi-Resume & Multi-User

```
┌──────────┐     ┌──────────┐     ┌───────────────────────┐
│  Users   │     │  API     │     │    Vector DB          │
│          │────►│ Gateway  │────►│  ┌─────────────────┐  │
│ User A   │     │          │     │  │ Collection: A   │  │
│ User B   │     │  Auth +  │     │  │ Collection: B   │  │
│ User C   │     │  Routing │     │  │ Collection: C   │  │
└──────────┘     └──────────┘     │  └─────────────────┘  │
                                  └───────────────────────┘
```

| Change | What | Why |
|--------|------|-----|
| **Per-user collections** | Each resume in its own ChromaDB collection | Data isolation |
| **Upload endpoint** | `POST /upload` to ingest new resumes | Self-service |
| **User accounts** | Database for users + their collections | Multi-tenancy |
| **Async ingestion** | Background task queue (Celery/ARQ) | Don't block upload response |

#### Phase 3: Advanced RAG

```
  Question
     │
     ▼
┌──────────┐     ┌──────────┐     ┌──────────┐
│  Query   │     │ Hybrid   │     │ Re-rank  │
│ Rewrite  │────►│ Search   │────►│ (Cross-  │──── Top chunks ──► LLM
│ (LLM)    │     │ Vector + │     │ Encoder) │
└──────────┘     │ Keyword  │     └──────────┘
                 └──────────┘
```

| Technique | What | Impact |
|-----------|------|--------|
| **Query rewriting** | LLM rephrases vague questions before search | Better retrieval for ambiguous queries |
| **Hybrid search** | Combine vector similarity + BM25 keyword search | Catches exact matches that embeddings miss |
| **Cross-encoder reranking** | After retrieval, rerank with a more accurate model | Higher precision in top results |
| **Streaming responses** | Server-Sent Events for token-by-token output | Better UX — user sees answer forming |
| **Larger embedding models** | Switch from MiniLM (384d) to e.g. BGE-large (1024d) | More nuanced semantic understanding |
| **Metadata filtering** | Filter by section before vector search | Targeted retrieval ("only search work experience") |
| **Evaluation pipeline** | Automated tests with known Q&A pairs | Measure retrieval quality and answer accuracy |

### Deployment Options

| Option | Complexity | Cost | Best For |
|--------|-----------|------|----------|
| **Railway / Render** | Low | ~$7/mo | Personal demo |
| **AWS EC2 + S3** | Medium | ~$15/mo | Small team |
| **Docker + ECS/GKE** | High | ~$30/mo+ | Production multi-user |
| **Vercel (frontend) + Lambda** | Medium | Pay-per-use | Serverless |

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| LLM | Claude Sonnet 4.5 | Answer generation |
| Embeddings | all-MiniLM-L6-v2 | Sentence → 384-dim vectors |
| Vector Store | ChromaDB | Similarity search |
| Backend | FastAPI | HTTP API |
| Frontend | Vanilla HTML/CSS/JS | Chat interface |
| PDF Parser | pypdf | Text extraction |
