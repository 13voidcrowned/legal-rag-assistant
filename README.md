# Legal Document Assistant using Retrieval-Augmented Generation (RAG)

**Capstone Project — Final Submission**  
- **Department:** Computer Science & Engineering  
- **Student Name:** Godbole Bhargav Gnanesh  
- **Roll Number:** 2301201006  
- **Guide Name:** Ms. Bharati Salimath  
- **Presentation Date:** 26th June 2026  

---

## 1. Project Overview & Objectives

Legal documents such as Indian bare acts, statutes, and regulatory circulars are dense, technical, and largely inaccessible to non-lawyers. Traditional keyword-based search fails to capture legal semantics, returning irrelevant results for plain-language questions. 

This project implements an end-to-end **Legal Document Assistant** powered by **Retrieval-Augmented Generation (RAG)**, combining dense semantic vector search with a Large Language Model (LLM) to produce grounded, citation-backed answers from Indian bare acts:
- **Information Technology Act, 2000**
- **Bharatiya Nyaya Sanhita, 2023 (BNS)**

### Key Objectives
1. **Section-Aware Chunking**: Preserve legal meaning by splitting documents at statutory section boundaries using regular expressions, tagging chunks with section numbers, titles, and act names.
2. **Dense Semantic Retrieval**: Build a FAISS vector index with `sentence-transformers/all-MiniLM-L6-v2` embeddings calculating exact cosine similarity.
3. **Sparse Baseline Comparison**: Construct a BM25 keyword index for comparative evaluation against dense retrieval.
4. **Calibrated Confidence Scorer & Hallucination Guard**: Gate queries using a calibrated similarity threshold ($\theta = 0.55$). Queries below this threshold bypass LLM generation and return a standardized *"not found in document"* response to eliminate hallucinations.
5. **Grounded Section Citations**: Prompt the LLM to synthesize concise answers with explicit statutory citations (e.g., `Section 66D of Information Technology Act, 2000`).
6. **Empirical Evaluation Suite**: Conduct 3 rigorous experiments:
   - **Experiment 1**: RAG Dense vs BM25 Keyword Search Baseline (Hit@3, Citation Accuracy).
   - **Experiment 2**: Embedding Model Ablation (`all-MiniLM-L6-v2` vs `nlpaueb/legal-bert-base-uncased` on Hit@3).
   - **Experiment 3**: Confidence Threshold Calibration (testing $\theta \in \{0.45, 0.55, 0.65\}$ for FPR, FNR, Precision, Recall, and F1).

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Ingestion Pipeline
        A["Raw Legal PDFs (IT Act, BNS)"] --> B["PyMuPDF Text Extractor<br/>(Strips TOC / Arrangement of Sections)"]
        B --> C["Section-Aware Chunker<br/>(Regex for Section X + Metadata Tagging)"]
        C --> D{"Chunk Length > Limit?"}
        D -- Yes --> E["RecursiveCharacterTextSplitter<br/>(Fallback Sub-chunking)"]
        D -- No --> F["Final Legal Chunks (628 chunks)"]
        E --> F
        F --> G["all-MiniLM-L6-v2 Embeddings"]
        G --> H["FAISS Vector Store (Cosine Similarity)"]
        F --> I["BM25 Sparse Index (rank-bm25)"]
    end

    subgraph Query & Generation Pipeline
        J["User Plain-English Query"] --> K["Dense Embedder (MiniLM)"]
        K --> L["FAISS Top-3 Retrieval"]
        L --> M["Confidence Scorer (Threshold θ = 0.55)"]
        M -- "Similarity < 0.55" --> N["Standardized Response:<br/>'Not found in document' (Hallucination Guard)"]
        M -- "Similarity >= 0.55" --> O["Structured Legal Prompt<br/>(Context + Strict Section Citation)"]
        O --> P["LLM (Local Ollama llama3.2 / Groq API)"]
        P --> Q["Grounded Answer + Section Badge + Confidence Indicator"]
    end
```

---

## 3. Empirical Evaluation Results

Evaluated on a benchmark of **30 curated ground-truth question-answer pairs** (25 in-domain legal questions from IT Act and BNS, plus 5 out-of-domain adversarial queries to test hallucination detection).

### Experiment 1: RAG Dense vs BM25 Keyword Search Baseline
| Metric | RAG Dense (`all-MiniLM-L6-v2` + FAISS) | BM25 Sparse Baseline | Improvement |
|---|:---:|:---:|:---:|
| **Hit@3 Retrieval Rate** | **92.0%** | 88.0% | **+4.0%** |
| **Citation Accuracy** | **88.0%** | N/A (No LLM Synthesis) | — |
| **Mean Latency (ms)** | 20.46 ms | 3.73 ms | — |

> **Key Finding:** Dense semantic retrieval outperforms BM25 on queries with paraphrased language or non-legal terminology, correctly retrieving the relevant sections where keyword overlap was missing.

### Experiment 2: Embedding Model Ablation Study
| Embedding Model | Architecture Type | Vector Dim | Hit@1 | Hit@3 | Latency (ms) |
|---|---|:---:|:---:|:---:|:---:|
| `all-MiniLM-L6-v2` | General-Purpose Bi-Encoder (MiniLM) | 384 | **80.0%** | **92.0%** | **7.35 ms** |
| `nlpaueb/legal-bert-base-uncased` | Domain-Tuned Masked LM (Legal-BERT) | 768 | 32.0% | 44.0% | 32.07 ms |

> **Key Finding:** Pre-trained sentence-transformer bi-encoders (`all-MiniLM-L6-v2`) dramatically outperform raw masked language models (`Legal-BERT`) for sentence similarity retrieval because they are contrastively fine-tuned for semantic cosine similarity.

### Experiment 3: Confidence Threshold Calibration
| Threshold ($\theta$) | False Positive Rate (FPR) | False Negative Rate (FNR) | Precision | Recall | F1 Score | Accuracy |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.45** | 20.0% | 0.0% | 96.15% | 100.0% | 98.04% | 96.67% |
| **0.55** *(Calibrated Default)* | **0.0%** | **0.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **0.65** | 0.0% | 20.0% | 100.0% | 80.0% | 88.89% | 83.33% |

> **Key Finding:** Setting $\theta = 0.55$ achieves **0% False Positive Rate** (zero hallucinations admitted on out-of-domain queries) and **0% False Negative Rate** (zero valid legal queries rejected), achieving a perfect 100% calibration F1 score.

---

## 4. Directory Structure

```
LEGAL_RAG/
├── web/
│   ├── app.py                     # Hardened Flask Web Application & JSON API
│   ├── templates/
│   │   └── index.html             # Dashboard Template
│   └── static/
│       ├── css/style.css          # Custom Dark Legal-Tech UI Styles
│       └── js/main.js             # Client-Side Controller
├── data/
│   ├── raw/
│   │   ├── IT_Act.pdf             # Information Technology Act, 2000 (36 pages)
│   │   └── BNS.pdf                # Bharatiya Nyaya Sanhita, 2023 (112 pages)
│   └── index/
│       ├── faiss_index.bin        # Serialized FAISS IndexFlatIP (628 vectors, 384d)
│       ├── bm25_index.pkl         # Serialized BM25 Sparse Index
│       ├── chunks_metadata.json   # 628 Section Chunks with Full Metadata
│       └── index_manifest.json    # Corpus Summary & Ingestion Statistics
├── evaluation/
│   ├── ground_truth.json          # 30 Curated Question-Answer Evaluation Pairs
│   ├── evaluate.py                # Automated Evaluation Runner (Exps 1, 2, 3)
│   └── results/
│       ├── benchmark_results.json # Full Machine-Readable Evaluation Metrics
│       └── summary_table.md       # Formatted Markdown Summary
├── notebooks/
│   └── pdf-extractor.ipynb        # Exploratory Extraction & Chunking Notebook
├── src/
│   ├── embeddings.py              # Cached Offline-First Embedding Model Loader
│   ├── ingestion/
│   │   ├── pdf_extractor.py       # PyMuPDF Extractor with TOC Filtering
│   │   ├── chunker.py             # Section-Aware Regex Chunker with Fallback
│   │   └── indexer.py             # FAISS + BM25 Index Builder & Serializer
│   ├── retrieval/
│   │   ├── dense_retriever.py     # FAISS Dense Semantic Retriever
│   │   ├── bm25_retriever.py      # BM25 Keyword Retriever
│   │   └── confidence.py          # Calibrated Confidence Scorer & Guard
│   └── generation/
│       ├── llm.py                 # Unified LLM Client (Ollama & Groq API)
│       ├── prompts.py             # Strict Grounded Legal Prompts
│       └── rag_chain.py           # End-to-End RAG Orchestration Chain
├── tests/
│   └── test_pipeline.py           # Automated Test Suite (Unit & Integration Tests)
├── .env.example                   # Environment Variable Template (no secrets)
├── .gitignore                     # Excludes venvs, caches, and secrets
├── requirements.txt               # Dependencies
└── README.md                      # Project Documentation
```

---

## 5. Setup & Execution Guide

### 1. Environment Setup
The project runs on Python 3.11. Create/activate a virtual environment and install dependencies:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and set values. Never commit `.env`.

- `FLASK_SECRET_KEY` — session signing key (required in production).
- `GROQ_API_KEY` — optional; enables the Groq cloud LLM (otherwise local Ollama is used).
- `API_AUTH_TOKEN` — optional bearer token protecting the POST API endpoints.
- `TRUST_PROXY=1` — only if running behind a trusted reverse proxy.
- `SESSION_COOKIE_SECURE=1` — when serving over HTTPS.

### 3. Document Ingestion & Indexing
To re-index raw PDFs from `data/raw/` into FAISS and BM25:
```powershell
python -m src.ingestion.indexer
```

### 4. Run Automated Evaluation Suite
To execute all three capstone experiments and update results:
```powershell
python -m evaluation.evaluate
```

### 5. Run Unit Tests
To verify all pipeline components:
```powershell
python -m unittest tests/test_pipeline.py
```

### 6. Launch the Web Application
Run the Flask app (uses the production `waitress` WSGI server when installed):
```powershell
python web/app.py
```
Open your browser at **`http://localhost:5000`**.

---

## 6. Flask Web Interface Features

1. **💬 Legal Assistant Tab**:
   - Natural language question input with sample legal question chips.
   - Dynamic **Color-Coded Confidence Badge**:
     - 🟢 **Green (High $\ge 0.70$)**: High semantic confidence match.
     - 🟡 **Amber (Moderate $0.55 - 0.70$)**: Grounded answer in legal context.
     - 🔴 **Red (Low $< 0.55$)**: Hallucination Guard triggered, returning standardized *"not found in document"*.
   - **Section Citation Pills**: Highlights cited sections (e.g. `📌 Section 66D • IT Act`).
   - **Retrieved Statutory Context Inspector**: Expandable top-3 chunks with exact cosine similarity scores.
2. **⚡ RAG vs BM25 Head-to-Head Tab**:
   - Live side-by-side comparison of dense semantic retrieval vs BM25 keyword search for any user query.
3. **📊 Capstone Evaluation Dashboard Tab**:
   - Full visualization of Experiments 1, 2, and 3 with metric scorecards, comparative dataframes, and analytical takeaways.
4. **📖 Bare Acts Corpus Explorer Tab**:
   - Search and browse all 628 parsed legal sections from IT Act and BNS.
