"""Automated tests for NoteMind RAG indexing, retrieval, and Q&A endpoints."""

from fastapi.testclient import TestClient

from app.main import app
from app.rag_engine import kb


def test_demo_notes_loaded_and_retrieval():
    kb.load_demo_notes()
    results = kb.retrieve("veri sızıntısı ve StandardScaler pipeline", top_k=2)
    assert len(results) >= 1
    assert results[0]["score"] > 0.05
    assert "Pipeline" in results[0]["text"] or "StandardScaler" in results[0]["text"]


def test_upload_text_and_ask_question():
    client = TestClient(app)
    up_res = client.post(
        "/api/documents/text",
        json={
            "doc_name": "FastAPI_Ozet.txt",
            "content": "FastAPI, Python tip ipuçlarını kullanarak otomatik OpenAPI dokümantasyonu ve yüksek performanslı REST API geliştirme imkanı sunar.",
            "replace_existing": True,
        },
    )
    assert up_res.status_code == 201
    assert up_res.json()["chunks_added"] >= 1

    ask_res = client.post(
        "/api/ask",
        json={"question": "FastAPI nasıl OpenAPI dokümantasyonu sunar?"},
    )
    assert ask_res.status_code == 200
    data = ask_res.json()
    assert data["mode"] == "extractive-fallback"
    assert "OpenAPI" in data["answer"]
    assert data["sources"][0]["doc_name"] == "FastAPI_Ozet.txt"


def test_quiz_generation():
    kb.load_demo_notes()
    client = TestClient(app)
    res = client.get("/api/quiz?count=2")
    assert res.status_code == 200
    assert len(res.json()["questions"]) == 2
