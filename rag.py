"""Agentic RAG flow: router -> KB -> grade -> web -> grade -> fallback."""
import io, os, time
from typing import TypedDict
import chromadb
from ddgs import DDGS
from docx import Document
from google import genai
from google.genai import errors
from langgraph.graph import StateGraph, START, END
from pypdf import PdfReader

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
_db = None

def llm(prompt):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    last_error = None
    for attempt in range(3):
        for model in (MODEL, "gemini-3.1-flash-lite"):
            try:
                reply = client.models.generate_content(model=model, contents=prompt)
                return (reply.text or "").strip()
            except errors.APIError as e:
                if e.code not in (429, 500, 503):
                    raise
                last_error = e
        time.sleep(5 * (attempt + 1))
    raise last_error

def collection():
    # Default embedding function is all-MiniLM-L6-v2, run locally and free
    global _db
    if _db is None:
        _db = chromadb.PersistentClient(path="chroma_db").get_or_create_collection("it_kb")
    return _db

def read_file(name, data):
    if name.lower().endswith(".pdf"):
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
