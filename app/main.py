"""FastAPI application for NoteMind — RAG Document & Lecture Q&A Assistant."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.rag_engine import extract_text_from_pdf, kb

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(
    title="NoteMind RAG API",
    description="PDF/TXT lecture note indexing, TF-IDF retrieval, and Gemini/Fallback Q&A.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class TextUploadRequest(BaseModel):
    doc_name: str = Field(default="Ders_Notu.txt", min_length=1, max_length=120)
    content: str = Field(..., min_length=10)
    replace_existing: bool = False


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=400)
    top_k: int = Field(default=3, ge=1, le=6)
    api_key: str = Field(default="")


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "indexed_chunks": len(kb.chunks)}


@app.post("/api/documents/demo")
def reload_demo() -> dict:
    count = kb.load_demo_notes()
    return {"status": "loaded", "chunks": count}


@app.post("/api/documents/text", status_code=201)
def upload_text_document(payload: TextUploadRequest) -> dict:
    if payload.replace_existing:
        added = kb.reset_and_load_text(payload.content, doc_name=payload.doc_name)
    else:
        added = kb.add_document_pages([(1, payload.content)], doc_name=payload.doc_name)
    return {"doc_name": payload.doc_name, "chunks_added": added, "total_chunks": len(kb.chunks)}


@app.post("/api/documents/upload", status_code=201)
async def upload_file(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    filename = file.filename or "dokuman.txt"
    lower = filename.lower()
    if lower.endswith(".pdf"):
        pages = extract_text_from_pdf(raw, filename)
        if not pages:
            raise HTTPException(status_code=400, detail="PDF içinden metin okunamadı.")
        added = kb.add_document_pages(pages, doc_name=filename)
    else:
        text = raw.decode("utf-8", errors="ignore").strip()
        if not text:
            raise HTTPException(status_code=400, detail="Dosya içeriği boş.")
        added = kb.add_document_pages([(1, text)], doc_name=filename)
    return {"doc_name": filename, "chunks_added": added, "total_chunks": len(kb.chunks)}


@app.post("/api/ask")
def ask_question(payload: AskRequest) -> dict:
    return kb.answer_question(payload.question, top_k=payload.top_k, api_key=payload.api_key)


@app.get("/api/quiz")
def get_quiz(count: int = 3) -> dict:
    return {"questions": kb.generate_quiz(count=max(1, min(6, count)))}
