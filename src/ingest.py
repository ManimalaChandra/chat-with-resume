"""
INGESTION PIPELINE (v2 — Section-Aware Chunking)
==================================================
This script runs ONCE per resume. It:
1. Reads the PDF and extracts text from every page
2. Splits the text into SEMANTIC SECTIONS (not arbitrary character boundaries)
3. Sub-chunks large sections with overlap so nothing is lost
4. Stores each chunk with metadata (section name) in ChromaDB

WHY SECTION-AWARE CHUNKING?
----------------------------
v1 used fixed 500-char windows. This caused problems:
  - "Skills" got split across two chunks
  - "Certifications" landed half in one chunk, half in another
  - A question about certifications would miss half the answer

v2 first splits by resume sections (EXECUTIVE PROFILE, Skills, each company),
then only sub-chunks sections that exceed max_chunk_size. Each chunk also
carries metadata about which section it belongs to.
"""

import os
import re
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb


# ---------------------------------------------------------------------------
# STEP 1: Parse PDF → raw text
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    """Read a PDF file and return all text as a single string."""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


# ---------------------------------------------------------------------------
# STEP 2: Clean up repeated headers
# ---------------------------------------------------------------------------
# PDF extraction often repeats the name/contact header on every page.
# We remove duplicates so they don't pollute every chunk.

def clean_text(text: str) -> str:
    """Remove repeated page headers (name + contact info).

    The PDF repeats 'Manimala Chandra *manimala.chandra07@gmail.com...'
    at the top of every page. But sometimes the header is on the SAME LINE
    as real content (e.g., 'Manimala Chandra ...  NTT DATA Consulting,...').

    So instead of dropping the whole line, we strip just the header prefix
    from duplicate occurrences, preserving any content after it.
    """
    # This regex matches the repeated header prefix
    header_pattern = re.compile(
        r"Manimala Chandra\s*\*?manimala\.chandra07@gmail\.com\S*\s*"
        r"(?:\+?1[-\s]*510[-\s]*391[-\s]*2891)?\s*"
        r"(?:www\.linkedin\.com/in/ManimalaChandra07)?\s*",
        re.IGNORECASE
    )

    lines = text.split("\n")
    seen_header = False
    cleaned = []
    for line in lines:
        if header_pattern.search(line):
            if seen_header:
                # Strip just the header prefix, keep everything after it
                line = header_pattern.sub("", line).strip()
                if not line:
                    continue  # Nothing left after removing the header
            seen_header = True
        cleaned.append(line)
    return "\n".join(cleaned)


# ---------------------------------------------------------------------------
# STEP 3: Section-aware chunking
# ---------------------------------------------------------------------------
# Strategy:
#   1. Define section markers that appear in the resume text
#   2. Split the full text at these markers
#   3. Each section becomes one chunk (with its header as metadata)
#   4. If a section exceeds max_chunk_size, sub-chunk it with overlap
#
# This ensures "Skills", "Certifications", and each job stay together.

# These patterns mark the START of a new section in the resume.
# Order matters: we match top-to-bottom.
SECTION_PATTERNS = [
    (r"EXECUTIVE PROFILE",                          "Executive Profile"),
    (r"Skills:",                                     "Skills"),
    (r"Technical Certifications:",                   "Technical Certifications"),
    (r"PROFESSIONAL EXPERIENCE",                     "Professional Experience Header"),
    (r"C3 AI,",                                      "C3 AI — Senior Manager"),
    (r"Tech Stack:",                                 "C3 AI — Tech Stack"),
    (r"Wells Fargo Bank,",                           "Wells Fargo — Engineering Manager"),
    (r"NTT DATA Consulting,",                        "NTT DATA — Lead Software Engineer"),
    (r"Cognizant Technology Solutions",              "Cognizant — Consultant"),
    (r"TCS for Eli Lilly",                           "TCS — Software Engineer"),
    (r"Academic Qualification",                      "Academic Qualification"),
]


def split_into_sections(text: str) -> list[dict]:
    """
    Split resume text into named sections using pattern matching.

    Returns a list of dicts:
      [{"section": "Skills", "text": "..."}, ...]
    """
    # Find all section start positions
    markers = []
    for pattern, name in SECTION_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            markers.append((match.start(), name))

    # Sort by position in text
    markers.sort(key=lambda x: x[0])

    # Extract text between consecutive markers
    sections = []
    for i, (start, name) in enumerate(markers):
        end = markers[i + 1][0] if i + 1 < len(markers) else len(text)
        section_text = text[start:end].strip()
        if section_text:
            sections.append({"section": name, "text": section_text})

    # If no markers found, fall back to the full text
    if not sections:
        sections.append({"section": "Full Resume", "text": text.strip()})

    return sections


def sub_chunk_section(section_text: str, max_size: int = 800, overlap: int = 100) -> list[str]:
    """
    If a section is too long, split it into smaller overlapping pieces.
    Uses a larger max_size (800) than v1 (500) because sections are already
    semantically coherent — we just need to fit embedding model limits.
    """
    if len(section_text) <= max_size:
        return [section_text]

    chunks = []
    start = 0
    while start < len(section_text):
        end = start + max_size
        chunk = section_text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += max_size - overlap
    return chunks


def chunk_resume(text: str, max_chunk_size: int = 800) -> list[dict]:
    """
    Full chunking pipeline:
    1. Clean repeated headers
    2. Split into named sections
    3. Sub-chunk large sections
    4. Return list of {section, text} dicts

    Each chunk knows which section it came from (metadata for ChromaDB).
    """
    text = clean_text(text)
    sections = split_into_sections(text)

    chunks = []
    for section in sections:
        sub_chunks = sub_chunk_section(section["text"], max_size=max_chunk_size)
        for j, chunk_text in enumerate(sub_chunks):
            label = section["section"]
            if len(sub_chunks) > 1:
                label += f" (part {j + 1}/{len(sub_chunks)})"
            chunks.append({"section": label, "text": chunk_text})

    return chunks


# ---------------------------------------------------------------------------
# STEP 4: Embed chunks + Store in ChromaDB (with metadata)
# ---------------------------------------------------------------------------

def ingest_resume(pdf_path: str, db_path: str = "chroma_db", collection_name: str = "resume"):
    """Full ingestion pipeline: PDF → sections → embeddings → ChromaDB."""

    print(f"📄 Reading PDF: {pdf_path}")
    raw_text = extract_text_from_pdf(pdf_path)
    print(f"   Extracted {len(raw_text)} characters of text\n")

    print(f"✂️  Section-aware chunking (max 800 chars per chunk)...")
    chunks = chunk_resume(raw_text, max_chunk_size=800)
    print(f"   Created {len(chunks)} chunks from {len(set(c['section'].split(' (part')[0] for c in chunks))} sections\n")

    # Show all chunks so you can verify the sections
    for i, chunk in enumerate(chunks):
        print(f"   [{i:2d}] {chunk['section']:<45s} ({len(chunk['text']):>4d} chars)")
    print()

    print(f"🧠 Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    print(f"   Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts).tolist()
    print(f"   Each embedding has {len(embeddings[0])} dimensions\n")

    print(f"💾 Storing in ChromaDB at {db_path}/")
    client = chromadb.PersistentClient(path=db_path)
    # Delete existing collection if re-running (idempotent)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(name=collection_name)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        embeddings=embeddings,
        documents=texts,
        metadatas=[{"section": c["section"]} for c in chunks],
    )
    print(f"   Stored {len(chunks)} chunks in collection '{collection_name}'\n")
    print("✅ Ingestion complete! Your resume is now searchable by section.")


# ---------------------------------------------------------------------------
# Run it
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdf_path = os.path.join(BASE_DIR, "data", "ManimalaChandra_Resume_C3AI.pdf")
    db_path = os.path.join(BASE_DIR, "chroma_db")
    ingest_resume(pdf_path, db_path)
