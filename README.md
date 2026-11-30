# Basic PDF RAG Tutor (Python + ChromaDB + Cross-Encoder + Gemini)

An educational, modular Retrieval-Augmented Generation (RAG) system built with Python, ChromaDB, Sentence-Transformers, Cross-Encoder reranking, and Google Gemini API for accurate, grounded document-based Q&A.

---

## 🏗️ Architecture & Pipeline Flow

```text
  [PDF Document] (documents/sample.pdf)
         │
         ▼ (load_document.py)
   [Raw Pages JSON] (data/pages.json)
         │
         ▼ (clean_document.py)
 [Sanitized Text JSON] (data/cleaned.json)
         │
         ▼ (chunk_document.py)
  [Overlapping Chunks] (data/chunks.json)
         │
         ├─────────────────────────────────────────┐
         ▼ (embeddings.py)                         ▼ (evaluation.py)
   [Dense Vectors] (all-MiniLM-L6-v2)        [Hit Rate@K & MRR@K Metrics]
         │                                         ▲
         ▼ (vector_database.py)                    │
    [ChromaDB] (Cosine Space Index)                │
         │                                         │
         ▼ Stage 1: Vector Retrieval (Top-10) ─────┤
         │                                         │
         ▼ (cross_encoder.py)                      │
    [Reranker] (ms-marco-MiniLM-L-6-v2) ───────────┘
         │
         ▼ Stage 2: Reranked Candidates (Top-5)
         │
         ▼ (chatbot.py)
   [Gemini API] (Strict Context Grounding)
         │
         ▼
  [Accurate Answer / Grounded Refusal]
```

---

## ✨ Key Features

- **📄 Document Extraction:** Extracts selectable text from multi-page PDFs using `pypdf`.
- **🧹 Text Preprocessing:** Normalizes irregular whitespace, line breaks, and control characters.
- **✂️ Sliding Window Chunking:** Configurable chunk size (500 chars) and overlap (100 chars) preserving contextual boundaries.
- **🧠 Dense Vector Embeddings:** Normalized 384-dimensional dense embeddings via `sentence-transformers/all-MiniLM-L6-v2`.
- **⚡ Persistent Vector Store:** Embedded ChromaDB collection using cosine similarity metric.
- **🎯 Two-Stage Retrieval (Cross-Encoder Reranking):** Reranks top vector search candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` for significantly higher relevance.
- **🛡️ Strict Grounding & Refusal:** Prevents hallucinations by enforcing a minimum relevance score threshold (`MIN_RERANK_SCORE`) and explicit refusal instructions.
- **📊 Evaluation Suite:** Benchmark retrieval performance with **Hit Rate@K** and **Mean Reciprocal Rank (MRR)** comparing standard vector search against Cross-Encoder reranking.
- **🚀 Unified Orchestrator:** Single CLI command via `pipeline.py` to ingest, chat, or query.

---

## 🛠️ Requirements & Tech Stack

- **Language:** Python 3.9+
- **Vector DB:** [ChromaDB](https://docs.trychroma.com/)
- **Embeddings & Reranker:** [Sentence-Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`)
- **LLM Provider:** [Google GenAI SDK](https://github.com/googleapis/python-genai) (`gemini-2.5-flash`)
- **PDF Extraction:** [PyPDF](https://pypdf.readthedocs.io/)

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/dipesh-singh07/BASIC-TUTOR.git
cd BASIC-TUTOR
```

### 2. Set Up Virtual Environment

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and add your Google Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

> Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey).

---

## 📖 Usage

### Option A: Unified Pipeline (Recommended)

Run the full end-to-end ingestion and interactive chat in one command:

```bash
# Run ingestion only
python pipeline.py --ingest

# Launch interactive chat (auto-ingests if index is missing)
python pipeline.py --chat

# Ask a one-off question
python pipeline.py --query "Explain binary search in a sorted array."
```

---

### Option B: Step-by-Step Modular Execution

You can also run each pipeline step independently for learning and debugging:

```bash
# Step 1: Extract text from documents/sample.pdf -> data/pages.json
python load_document.py

# Step 2: Clean and normalize text -> data/cleaned.json
python clean_document.py

# Step 3: Split text into overlapping chunks -> data/chunks.json
python chunk_document.py

# Step 4: Verify embedding generation
python embeddings.py

# Step 5: Store chunk embeddings in ChromaDB
python vector_database.py

# Step 6: Test cross-encoder reranking
python cross_encoder.py

# Step 7: Launch the interactive tutor chatbot
python chatbot.py
```

---

## 📊 Retrieval Evaluation

Benchmark retrieval quality by comparing standard vector retrieval against Cross-Encoder reranking:

```bash
python evaluation.py
```

This runs both evaluation phases across test questions and reports side-by-side metrics:
- **Hit Rate@5**: Percentage of questions where at least one ground-truth chunk appeared in top-5.
- **MRR@5 (Mean Reciprocal Rank)**: Evaluates how high the first relevant chunk was ranked.

---

## 📂 Project Structure

```text
BASIC-TUTOR/
├── documents/
│   ├── sample.pdf              # Target PDF document to index
│   └── ADD_YOUR_PDF_HERE.txt   # Instructions for adding custom PDFs
├── data/                       # Intermediate generated files (git-ignored)
│   ├── pages.json              # Extracted raw page text
│   ├── cleaned.json            # Sanitized text
│   └── chunks.json             # 500-char overlapping chunks
├── chroma_db/                  # Persistent ChromaDB vector storage (git-ignored)
├── pipeline.py                 # Unified CLI orchestrator (--ingest, --chat, --query)
├── load_document.py            # PDF text extractor using PyPDF
├── clean_document.py           # Text cleaner and whitespace sanitizer
├── chunk_document.py           # Fixed-size overlapping chunk generator
├── embeddings.py               # Sentence-Transformers embedding loader
├── vector_database.py          # ChromaDB collection management and cosine search
├── cross_encoder.py            # Second-stage cross-encoder reranker
├── chatbot.py                  # Grounded Q&A tutor powered by Gemini
├── evaluation.py               # Retrieval evaluation suite (Hit Rate@K, MRR@K)
├── requirements.txt            # Python dependencies
├── .env.example                # Template environment variables
└── README.md                   # Project documentation
```

---

## 📄 License

This project is licensed under the MIT License.
