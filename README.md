# NoteMind — RAG Tabanlı Doküman & Ders Soru-Cevap Asistanı

**NoteMind**, yüklenen PDF veya metin ders notlarını örtüşmeli parçalara (**chunking**) ayıran, **TF-IDF + Kosinüs Benzerliği** ile en alakalı kaynak pasajları bulan ve **Gemini API** (veya API anahtarı olmadan yerel çıkarımsal RAG fallback) üzerinden kaynak gösterimli yanıt ve çalışma soruları üreten **FastAPI** uygulamasıdır.

## Öne Çıkan Özellikler
- **PDF & Metin İndeksleme:** `pypdf` ile sayfa bazlı metin çıkarımı ve örtüşmeli parça oluşturma.
- **Vektör Benzerlik Arama:** `Scikit-learn TfidfVectorizer` ile kaynak/sayfa skorlu pasaj getirme (`Top-K Retrieval`).
- **Çift Modlu Yanıt Motoru:** `GEMINI_API_KEY` sağlandığında Gemini RAG yanıtı; anahtar olmadığında deterministik yerel çıkarımsal yanıt (sıfır bağımlılıkla test edilebilir).
- **Otomatik Çalışma Soruları (Quiz):** İndekslenmiş dokümanlardan referanslı çalışma soruları üretimi.

## Kurulum ve Test
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Testleri çalıştırmak için:
```bash
pytest
```
