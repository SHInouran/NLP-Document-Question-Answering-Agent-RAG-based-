# NLP Document Question-Answering Agent (RAG)

A Retrieval-Augmented Generation (RAG) question-answering system for querying document collections using semantic embeddings, keyword search (BM25), reranking, and LLM response generation.

## Overview

This project separates document indexing from query-time retrieval and answer generation, with dedicated scripts for diagnostics and evaluation.

## Architecture & Pipeline

### 1. Ingestion & Indexing
- **Documents (`documents/`)**: Source files (such as `.md` and other supported documents).
- **Ingestion & Chunking (`ingestion.py`)**: Extracts text and splits documents into retrievable chunks.
- **Embeddings & Vector Store (`Embedding_model.py`, `Vector_database.py`, `build_index.py`)**: Generates dense vector embeddings and builds/persists the vector index.

### 2. Retrieval & Generation
- **Query Processing & Integration (`Integration.py`)**: Coordinates user queries across retrieval and generation components.
- **Candidate Retrieval (`Retriever.py`, `bm25_retriever.py`)**: Combines dense vector similarity search with keyword/BM25 retrieval (plus reranking and context selection where configured).
- **Answer Generation (`Generator.py`)**: Sends retrieved context and the user query to the LLM to produce a grounded response.
- **Application Entrypoint (`app.py`)**: Exposes the user interface or API for asking questions.

### 3. Evaluation & Diagnostics
- **Retrieval Quality**: Recall@5, Recall@10, MRR (`evaluation.py`).
- **Generation Quality**: Groundedness, answer correctness, citation accuracy.
- **System Performance**: Latency, memory usage, and cost (`diagnose_rag.py`).

## Project Structure

- `app.py` — Application UI / API entrypoint
- `ingestion.py` — Document loading and chunking
- `Embedding_model.py` — Embedding model wrapper
- `Vector_database.py` — Vector database interface
- `build_index.py` — Script to build and store indexes
- `bm25_retriever.py` & `Retriever.py` — Lexical and dense/hybrid retrieval logic
- `Integration.py` — End-to-end RAG orchestration
- `Generator.py` — LLM answer generation
- `evaluation.py` — Retrieval and answer quality evaluation
- `diagnose_rag.py` — Pipeline debugging, latency/performance checks
- `documents/` — Input documents directory
- `requirement.txt` — Python dependencies

## Setup & Usage

1. **Install dependencies**
   ```bash
   pip install -r requirement.txt
