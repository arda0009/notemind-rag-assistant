"""Document chunking, TF-IDF vector retrieval, extractive fallback, and Gemini RAG generation."""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEMO_NOTES_TEXT = """
Makine Öğrenmesi ve Yapay Zekâ Temel Ders Notları

1. Denetimli Öğrenme (Supervised Learning):
Denetimli öğrenmede model, etiketli (girdi-çıktı çiftleri içeren) veri kümesinden öğrenir.
Sınıflandırma (Classification) ayrık sınıf etiketlerini (ör. spam/normal, hastalık var/yok) tahmin eder.
Regresyon (Regression) ise sürekli sayısal değerleri (ör. ev fiyatı, hastalık ilerleme skoru) tahmin eder.

2. Veri Sızıntısı (Data Leakage) ve Pipeline Kullanımı:
Ölçekleme (StandardScaler) ve kategorik kodlama (OneHotEncoder) gibi ön işleme adımları yalnızca eğitim verisi (X_train) üzerinde fit edilmeli, test verisine (X_test) sadece transform uygulanmalıdır. Scikit-learn Pipeline ve ColumnTransformer kullanmak veri sızıntısını önler.

3. Çapraz Doğrulama (Cross-Validation):
K-Katlı Çapraz Doğrulama (K-Fold / StratifiedKFold), veri kümesini k parçaya bölerek modelin tek bir train-test ayrımına bağımlı kalmasını engeller ve genelleme performansını daha güvenilir ölçer.

4. Değerlendirme Metrikleri:
Sınıflandırmada Accuracy, Precision, Recall, F1-Skor ve ROC-AUC kullanılır. Dengesiz veri kümelerinde tek başına Accuracy yanıltıcı olabilir; F1-Skor ve ROC-AUC birlikte incelenmelidir.
Regresyonda MAE (Ortalama Mutlak Hata), RMSE (Kök Ortalama Kare Hata) ve R2 (Belirlilik Katsayısı) kullanılır.

5. RAG (Retrieval-Augmented Generation) Mimarisi:
RAG sistemleri, büyük dil modellerinin (LLM) yanıt üretmeden önce harici bir doküman koleksiyonundan ilgili pasajları arayıp (Retrieval) bağlam olarak kullanmasını sağlar. Bu yaklaşım halüsinasyonu azaltır ve kaynak gösterilebilir yanıtlar üretir.
""".strip()


@dataclass
class TextChunk:
    doc_name: str
    page: int
    chunk_id: int
    text: str


def extract_text_from_pdf(raw_bytes: bytes, doc_name: str) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs from PDF bytes."""
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append((idx, txt))
    return pages


def chunk_pages(pages: list[tuple[int, str]], doc_name: str, chunk_size: int = 420, overlap: int = 80) -> list[TextChunk]:
    """Split page text into overlapping chunks for retrieval."""
    chunks: list[TextChunk] = []
    cid = 0
    for page_num, text in pages:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            continue
        start = 0
        while start < len(cleaned):
            end = start + chunk_size
            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(TextChunk(doc_name=doc_name, page=page_num, chunk_id=cid, text=piece))
                cid += 1
            if end >= len(cleaned):
                break
            start = max(0, end - overlap)
    return chunks


class RagKnowledgeBase:
    """In-memory vector-indexed document store using TF-IDF cosine similarity."""

    def __init__(self) -> None:
        self.chunks: list[TextChunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.load_demo_notes()

    def reset_and_load_text(self, text: str, doc_name: str = "Ders_Notu.txt") -> int:
        self.chunks = chunk_pages([(1, text)], doc_name=doc_name)
        self._rebuild_index()
        return len(self.chunks)

    def add_document_pages(self, pages: list[tuple[int, str]], doc_name: str) -> int:
        new_chunks = chunk_pages(pages, doc_name=doc_name)
        self.chunks.extend(new_chunks)
        self._rebuild_index()
        return len(new_chunks)

    def load_demo_notes(self) -> int:
        self.chunks = chunk_pages([(1, DEMO_NOTES_TEXT)], doc_name="Yapay_Zeka_Ders_Notlari.txt")
        self._rebuild_index()
        return len(self.chunks)

    def _rebuild_index(self) -> None:
        if not self.chunks:
            self.vectorizer = None
            self.matrix = None
            return
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if not self.chunks or self.vectorizer is None or self.matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        ranked_indices = sims.argsort()[::-1][:top_k]
        results = []
        for idx in ranked_indices:
            score = float(sims[idx])
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "doc_name": chunk.doc_name,
                    "page": chunk.page,
                    "chunk_id": chunk.chunk_id,
                    "score": round(score, 4),
                    "text": chunk.text,
                }
            )
        return results

    def answer_question(self, query: str, top_k: int = 3, api_key: str = "") -> dict[str, Any]:
        contexts = self.retrieve(query, top_k=top_k)
        if not contexts or contexts[0]["score"] <= 0.01:
            return {
                "mode": "extractive-fallback",
                "answer": "Yüklenen dokümanlarda bu soruyla doğrudan eşleşen bir bölüm bulunamadı.",
                "sources": contexts,
            }

        key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if key:
            llm_answer = self._call_gemini(query, contexts, key)
            if llm_answer:
                return {"mode": "gemini-rag", "answer": llm_answer, "sources": contexts}

        # Deterministic extractive synthesis when no API key is supplied
        top_text = " ".join(c["text"] for c in contexts[:2])
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", top_text) if len(s.strip()) > 20]
        summary = " ".join(sentences[:3]) if sentences else contexts[0]["text"]
        return {
            "mode": "extractive-fallback",
            "answer": f"Dokümanlara göre: {summary}",
            "sources": contexts,
        }

    def generate_quiz(self, count: int = 3) -> list[dict[str, str]]:
        """Generate quick study review questions from indexed chunks."""
        questions = []
        for chunk in self.chunks[:count]:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text) if len(s.strip()) > 25]
            fact = sentences[0] if sentences else chunk.text[:160]
            questions.append(
                {
                    "source": f"{chunk.doc_name} (Sayfa {chunk.page})",
                    "question": f"Kaynak metne dayanarak '{fact[:65]}...' kavramını açıklayınız.",
                    "reference_answer": fact,
                }
            )
        return questions

    @staticmethod
    def _call_gemini(query: str, contexts: list[dict[str, Any]], api_key: str) -> str | None:
        context_block = "\n\n".join(
            f"[Kaynak: {c['doc_name']} s.{c['page']}] {c['text']}" for c in contexts
        )
        prompt = (
            "Aşağıdaki kaynak metinlere sadık kalarak soruyu Türkçe yanıtla. "
            "Yanıtında hangi kaynaktan yararlandığını belirt.\n\n"
            f"KAYNAKLAR:\n{context_block}\n\nSORU: {query}"
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
        try:
            with httpx.Client(timeout=12.0) as client:
                res = client.post(url, json={"contents": [{"parts": [{"text": prompt}]}]})
                if res.status_code == 200:
                    data = res.json()
                    return data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            return None
        return None


kb = RagKnowledgeBase()
