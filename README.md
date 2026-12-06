# 🛒 Autonomous E-Commerce Catalog & Support Copilot

[![Live Demo](https://shields.io)]([https://streamlit.app](https://ecommerce-langgraph-copilot-chejydykh9bkmnklzww9s3.streamlit.app/))
[![GitHub Repo](https://shields.io)](https://github.com)
[![Python 3.11+](https://shields.io)](https://python.org)
[![LangGraph](https://shields.io)](https://github.io)
[![FastAPI](https://shields.io)](https://tiangolo.com)

An agentic, production-oriented **E-Commerce Product Discovery & Customer Support Copilot** built with **LangGraph**, **Hybrid RAG (FAISS + BM25)**, **FastAPI**, and **Streamlit**, with full node-level tracing via **LangSmith**.

👉 **[Try the Live Interactive App](https://ecommerce-langgraph-copilot-chejydykh9bkmnklzww9s3.streamlit.app/))**

---

## 🎯 Problem Statement
Standard naive RAG chatbots struggle in e-commerce environments because customer queries mix **hard structured constraints** (*budget ceilings, minimum ratings, normalized brand names*), **exact lexical identifiers** (*model numbers, chipset names, SKU codes*), and **semantic intent** (*"phone with good low-light camera and fast charging"*), while hallucinating specifications when catalog matches are sparse.

This system solves these challenges by combining **stateful multi-node LangGraph routing**, **Pydantic metadata extraction**, **two-stage Hybrid Retrieval (Dense Vector + BM25)**, and a **self-reflecting relevance grader** that rewrites failed queries before synthesis.

---

## 🏗️ System Architecture

```text
                        ┌─────────────────────────┐
                        │       User Query        │
                        └────────────┬────────────┘
                                     ▼
                     ┌───────────────────────────────┐
                     │   1. Intent & Guardrail Router │
                     └───────┬───────────────┬───────┘
                             │               │ (out_of_scope)
        (product_search /    │               ▼
         policy_inquiry)     │     ┌───────────────────┐
                             ▼     │ Guardrail Refusal │
               ┌───────────────────────────┐└───────────────────┘
               │ 2. Metadata Filter Parser │
               │  (Price, Rating, Brand)   │
               └─────────────┬─────────────┘
                             ▼
               ┌───────────────────────────┐
               │   3. Hybrid RAG Search    │
               │ (FAISS Dense + BM25 +     │
               │   Metadata Filtering)     │
               └─────────────┬─────────────┘
                             ▼
               ┌───────────────────────────┐
               │ 4. Self-Reflection Grader │──┐ (Low relevance: rewrite
               └─────────────┬─────────────┘  │  query / relax filter,
                             │ (Relevant)     │  up to 2 retries)
                             ▼                └─► [Back to Step 3]
               ┌───────────────────────────┐
               │ 5. Grounded Answer & SKU  │
               │   Citation Synthesizer    │
               └───────────────────────────┘
```

### Key Engineering Highlights
* **Stateful Agent Orchestration (`LangGraph`):** Deterministic state transitions across routing, structured filter extraction, retrieval, self-reflection grading, and grounded response generation.
* **Two-Stage Hybrid Retrieval (`FAISS` + `BM25`):** Combines semantic similarity (`IndexFlatIP` / `IndexIVFFlat` with disk-cached Parquet metadata) and lexical keyword scoring (`BM25Okapi`) with structured price, rating, and normalized brand filters.
* **Self-Correcting Query Loop:** Automatically detects empty or low-relevance retrievals, relaxes overly strict constraints or rewrites semantic queries, and retries before falling back gracefully—preventing spec hallucinations.
* **Full Observability (`LangSmith`):** Logs every node execution, structured filter payload, retry transition, and latency breakdown.
* **Dual Deployment Interfaces:** Interactive **Streamlit** UI with live Agent Trace inspection (`streamlit_app.py`) plus a containerized **FastAPI** REST microservice (`app/main.py`) with `/chat`, `/health`, and Swagger `/docs`.

---

## 📊 Evaluation & Benchmark Results

Evaluated using the automated benchmark harness (`evaluate.py`) across multi-constraint product discovery, exact specification lookup, store return/warranty policy Q&A, and out-of-scope guardrail test cases:

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Intent Router Accuracy** | **100.0%** | Zero false positives across product, policy, and out-of-scope prompts |
| **Retrieval Recall@3** | **100.0%** | Exact SKU and policy document retrieval with structured budget/brand filters |
| **Grounded Citation Rate** | **100.0%** | Every recommended SKU and policy rule explicitly cited (`[SKU-ID]`) |
| **Self-Correction Loop** | **Active (≤ 2 retries)** | Recovers from zero-hit strict brand/rating queries via automatic filter relaxation |

---

## 🛠️ Tech Stack
* **Agent Framework & Tracing:** LangGraph, LangChain, LangSmith
* **LLM Inference:** Groq (`openai/gpt-oss-120b` with Pydantic structured outputs)
* **Search & Vector Indexing:** FAISS (`faiss-cpu`), Rank-BM25, Scikit-Learn (TF-IDF + TruncatedSVD), Pandas, PyArrow
* **APIs & Frontend:** FastAPI, Uvicorn, Pydantic v2, Streamlit, Gradio, Docker

---

## 📁 Project Structure

```text
ecommerce-langgraph-copilot/
├── app/
│   ├── __init__.py
│   ├── schemas.py          # TypedDict GraphState & Pydantic structured output schemas
│   ├── retriever.py        # Disk-cached Hybrid FAISS + BM25 retriever with metadata filters
│   ├── graph.py            # Multi-node LangGraph workflow & conditional retry edges
│   ├── ui.py               # Gradio interface mounted on FastAPI
│   └── main.py             # FastAPI REST service (/chat, /health, /docs)
├── data/
│   ├── __init__.py
│   └── sample_data.py      # Standardized SKU catalog & store return/warranty policies
├── streamlit_app.py        # Live Streamlit Cloud UI with real-time Agent Trace footer
├── evaluate.py             # Automated evaluation script for Router Accuracy & Recall@3
├── requirements.txt
├── Dockerfile
└── .env.example
```

---

## 🚀 Quickstart (Run Locally)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com
cd ecommerce-langgraph-copilot
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1 | Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Add your API keys inside `.env`:
```env
GROQ_API_KEY=gsk_your_groq_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_your_langsmith_key
LANGCHAIN_PROJECT=ecommerce-langgraph-copilot
```

### 3. Run Evaluation & Launch Apps
```bash
# Run automated benchmark
python evaluate.py

# Launch Streamlit UI
streamlit run streamlit_app.py

# Or launch FastAPI REST server + Swagger docs (/docs)
uvicorn app.main:app --reload --port 7860
```

---

## 👤 Author
**KP Jeevanandam** — Applied AI / ML Engineer (Ex-Amazon Retail Data Operations & Analytics)  
* **Live Demo:** [ecommerce-langgraph-copilot.streamlit.app](https://ecommerce-langgraph-copilot-chejydykh9bkmnklzww9s3.streamlit.app/)
* **GitHub:** [@jeevakpq](https://github.com)
