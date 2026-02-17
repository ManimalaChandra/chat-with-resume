"""
QUERY PIPELINE
===============
This script handles the "chat" part. For each user question it:
1. Converts the question into an embedding vector
2. Searches ChromaDB to find the most relevant resume chunks
3. Builds a prompt with those chunks as context
4. Sends everything to Claude and returns the answer

The key idea: Claude only sees the relevant parts of your resume,
not the whole thing. This is what makes it RAG — Retrieval-Augmented
Generation.
"""

import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
import anthropic

load_dotenv()

# ---------------------------------------------------------------------------
# STEP 1: Load the same embedding model used during ingestion
# ---------------------------------------------------------------------------
# IMPORTANT: You must use the same model for querying as you did for
# ingestion. If you used 'all-MiniLM-L6-v2' to embed chunks, you must
# use the same model to embed questions. Otherwise the vectors live in
# different "spaces" and similarity search won't work.

print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------------------------------------------------------------------
# STEP 2: Connect to ChromaDB (same path as ingestion)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
db_path = os.path.join(BASE_DIR, "chroma_db")
chroma_client = chromadb.PersistentClient(path=db_path)
collection = chroma_client.get_collection(name="resume")

# ---------------------------------------------------------------------------
# STEP 3: Initialize Claude client
# ---------------------------------------------------------------------------
claude_client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

# ---------------------------------------------------------------------------
# The system prompt tells Claude HOW to behave
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a helpful assistant that answers questions about a person's resume.

RULES:
1. Only answer based on the provided resume context below.
2. If the context doesn't contain enough information to answer, say so honestly.
3. Be concise and specific. Cite details from the resume when possible.
4. Do not make up information that isn't in the context.
5. When asked about skills, experience, or qualifications, reference specific
   roles, companies, and time periods from the resume.
"""


def query_resume(question: str, top_k: int = 5) -> str:
    """
    Full query pipeline:
    Question → Embed → Search → Build Prompt → Claude → Answer
    """

    # --- RETRIEVE: Find relevant chunks ---
    # We embed the question with the same model, then ask ChromaDB
    # to find the top_k most similar chunks by cosine distance.
    question_embedding = embedding_model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=top_k,
    )

    # results["documents"] is a list of lists: [[chunk1, chunk2, ...]]
    retrieved_chunks = results["documents"][0]
    distances = results["distances"][0]

    # --- BUILD CONTEXT ---
    # We join the retrieved chunks into a single context block.
    # This is what Claude will "see" from your resume.
    context = "\n\n---\n\n".join(retrieved_chunks)

    # --- PROMPT ASSEMBLY ---
    # The user message includes both the context and the question.
    # This keeps the system prompt clean and reusable.
    user_message = f"""Here are the relevant sections from the resume:

{context}

---

Question: {question}"""

    # --- CALL CLAUDE ---
    response = claude_client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": user_message}
        ],
    )

    answer = response.content[0].text

    return answer, retrieved_chunks, distances


# ---------------------------------------------------------------------------
# Interactive mode: ask questions from the terminal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n💬 Chat with Resume (type 'quit' to exit)\n")
    print("=" * 50)

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not question:
            continue

        print("\n🔍 Searching resume...")
        answer, chunks, distances = query_resume(question)

        print(f"\n📎 Retrieved {len(chunks)} relevant chunks")
        print(f"   Similarity scores: {[round(1 - d, 3) for d in distances]}")
        print(f"\n🤖 Claude: {answer}")
