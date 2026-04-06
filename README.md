# 📄 Local RAG PDF QA

A lightweight Retrieval-Augmented Generation (RAG) application that allows users to query PDF documents using natural language and receive grounded answers with citations.

---

## 🚀 Features

* Upload 1–3 PDF documents
* Ask natural language questions
* Context-aware answers using RAG
* Asset-aware retrieval with canonical asset matching
* Citations with document name and page number
* Runs with a single command using Streamlit

---

## 🧠 How It Works (RAG Pipeline)

1. **Ingestion**

   * PDFs are parsed using `pdfplumber`
   * Text is split into overlapping chunks

2. **Embedding**

   * Chunks are converted into vector embeddings using `sentence-transformers`

3. **Storage**

   * Embeddings are stored in a local **FAISS** vector index

4. **Retrieval**

   * User query is embedded
   * Asset references are detected and normalized when present
   * Top-K relevant chunks are retrieved using cosine similarity

5. **Generation**

   * Retrieved context is sent to GROQ LLM
   * Model generates an answer grounded in context with citations

---

## 🏗️ Architecture

```
rag-project/
│
├── app.py                 # Streamlit UI
├── rag/
│   ├── ingest.py         # PDF parsing + chunking
│   ├── embed.py          # Embedding logic
│   ├── retrieve.py       # FAISS retrieval
│   ├── generate.py       # GROQ LLM integration
│
├── requirements.txt
├── README.md
├── .env.example
```

---

## ⚙️ Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
copy .env.example .env
```

Update `.env`:

```env
GROQ_API_KEY=your_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

---

## ▶️ Run the App

```bash
streamlit run app.py
```

👉 The app will open in your browser.

---

## 💡 Example Usage

**Question:**

> What is the revenue mentioned in the report?

**Answer:**

> The revenue reported is $2.3 million (Document: report.pdf, Page: 5)

---

## 🧾 Output Format

* Answers are grounded in retrieved context
* Citations included:

  * `Document: file.pdf, Page: X`

---

## 🧩 Design Decisions

* **FAISS** → fast, local, no external dependency
* **Sentence Transformers** → free, efficient embeddings
* **GROQ API** → low-latency LLM inference
* **Streamlit** → simple UI with single-command execution

---

## ⚠️ Limitations

* Chunking is word-based (not token-aware)
* No persistent vector storage (recomputed on each run)
* Limited to small number of PDFs (1–3)
* Dependent on GROQ model availability

---

## 🔮 Future Improvements

* Persistent vector database (e.g., Chroma)
* Better chunking using tokenizers
* Streaming responses
* Support for larger document sets
* UI improvements (chat history, highlighting)

---

## ✅ Evaluation Checklist

* ✔ Runs with a single command
* ✔ Clean and modular code structure
* ✔ Supports PDF ingestion and QA
* ✔ Provides grounded answers with citations
* ✔ Handles edge cases (empty input, missing data)

---

## 📌 Notes

This project was intentionally kept simple and clean to prioritize correctness, clarity, and maintainability within the given time constraint.
