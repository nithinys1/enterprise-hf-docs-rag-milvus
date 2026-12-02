<div align="center">

# Enterprise Domain-Specific RAG Pipeline

**Production-Grade Retrieval-Augmented Generation for Technical Documentation using Milvus, BGE & Qwen2**

[![Python 3.10+](https://shields.io)](https://python.org)
[![Milvus](https://shields.io)](https://milvus.io)
[![HuggingFace](https://shields.io)](https://huggingface.co)
[![License: MIT](https://shields.io)](https://opensource.org)

</div>

---

## Overview
Keyword-based search fails on complex developer documentation because it matches exact tokens rather than semantic intent. This repository implements an end-to-end **Retrieval-Augmented Generation (RAG)** system indexed over **5,500+ chunks** of HuggingFace technical documentation (`m-ric/huggingface_doc`), featuring **L2-normalized Inner Product search**, **two-tier anti-hallucination guardrails**, and **automated QA evaluation**.

---

## System Architecture

```mermaid
flowchart LR
    A[("HF Docs Corpus\n(m-ric/huggingface_doc)")] --> B["Denoising & Filtering\n(Regex License Strip + EN Filter)"]
    B --> C["Sliding-Window Chunker\n(1000 chars / 200 overlap)"]
    C --> D["BAAI/bge-small-en-v1.5\n(384-d L2-Normalized Vectors)"]
    D --> E[("Milvus Vector Store\n(FLAT Index | IP Metric)")]
    Q["Developer Query"] --> D
    E -->|Top-K Retrieval| F{"Similarity Gate\nScore >= 0.45?"}
    F -->|No| G["Safe Refusal:\nInsufficient Information"]
    F -->|Yes| H["Qwen2-1.5B-Instruct\n(Greedy Decoding + Closed-Book Prompt)"]
    H --> I["Grounded Answer +\nSource Citations"]
```

---

## Key Engineering Highlights
* **Corpus Denoising & Lineage Tracking:** Strips boilerplate Apache 2.0 HTML headers and non-English subdirectories prior to chunking while preserving `chunk_id` and repository `source` URIs for verifiable citations.
* **Metric Equivalence Optimization:** Enforces unit L2 vector normalization, making Milvus **Inner Product (`IP`)** mathematically identical to **Cosine Similarity** with zero runtime norm overhead.
* **Two-Tier Hallucination Control:** Combines a pre-generation similarity threshold (`score < 0.45`) with deterministic greedy decoding (`do_sample=False`) and closed-book prompting to prevent fabrication on out-of-scope queries.

---

## Evaluation Benchmarks (7-Query Stress Suite)

| Metric | Score | Engineering Takeaway |
| :--- | :---: | :--- |
| **Avg Retrieval IP Similarity** | `0.8391` | High semantic recall across deployment, API, and RL queries |
| **Avg Answer Relevance** | `0.9129` | Strong alignment between developer intent and synthesized output |
| **Avg Hallucination Risk** | `0.0794` | `0.0000` hallucination risk on out-of-scope adversarial queries |
| **Warm Query Latency** | `1.7s – 5.7s` | Benchmarked end-to-end on NVIDIA T4 GPU |

---

## Project Structure

```text
enterprise-hf-docs-rag-milvus/
├── notebooks/
│   └── 01_rag_pipeline_experiment.ipynb   # Full end-to-end experiment & evaluation outputs
├── src/
│   ├── __init__.py
│   ├── config.py                          # Hyperparameters, model IDs & Milvus settings
│   ├── ingest.py                          # Document cleaning, sliding-window chunking & indexing
│   ├── pipeline.py                        # Dense retrieval & closed-book Qwen2 generation
│   └── evaluate.py                        # Grounding & answer relevance evaluation suite
├── requirements.txt                       # Pinned dependencies
└── .gitignore                             # Excludes local *.db vector stores & cache files
```

---

## Quickstart & Usage

### 1. Clone & Install
```bash
git clone https://github.com
cd enterprise-hf-docs-rag-milvus
pip install -r requirements.txt
```

### 2. Build the Milvus Vector Index
```bash
python -m src.ingest
```

### 3. Query the RAG Pipeline in Python
```python
from src.pipeline import RAGPipeline

rag = RAGPipeline()
response = rag.query("How do I create and deploy an Inference Endpoint on Hugging Face?")

print("Answer:\n", response["answer"])
print("Sources:", response["sources"])
```
