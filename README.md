# RAG Arena Lab: Vector Databases, Standard RAG & GraphRAG

A hands-on exploration of **Retrieval-Augmented Generation (RAG)** using Postgres (pgvector) and Neo4j.

## Overview

This lab demonstrates how to turn book descriptions into vector embeddings and retrieve relevant information using two different approaches:

- **Standard RAG** (Postgres + pgvector): Pure semantic similarity search
- **GraphRAG** (Neo4j): Vector search combined with graph relationship traversal

## Key Concepts

- **Embeddings**: Converting text into numerical vectors that capture meaning
- **Vector Search**: Finding items with similar meaning using cosine similarity
- **Standard vs Graph RAG**: When to use simple similarity vs relationship-aware retrieval

## Tech Stack

- Docker Compose (Postgres, Neo4j, Ollama, App)
- Ollama (`all-minilm` model) for local embeddings
- Python scripts for scraping, embedding, loading, and retrieval

## Quick Start

### 1. Start Services
```bash
docker compose up -d
docker compose exec ollama ollama pull all-minilm
```

### 2. Run The Pipeline
```bash
# Scrape books from books.toscrape.com
docker compose exec app python cli.py scrape

# Generate embeddings
docker compose exec app python cli.py embed

# Load data into both databases
docker compose exec app python cli.py load --room all
```

### 3. Test Retrieval
```bash
# Standard RAG (Postgres)
docker compose exec app python cli.py retrieve --room postgres --query "a magical kingdom with dragons"

# GraphRAG (Neo4j)
docker compose exec app python cli.py retrieve --room neo4j --query "a magical kingdom with dragons"
```

## Experiments Conducted
- Compared Standard RAG vs GraphRAG performance
- Tested effect of top_k (Postgres) and expand_limit (Neo4j)
- Observed how chunk size and retrieval parameters impact relevance

## Key Takeaways

- Standard RAG is simple and effective for direct semantic matches.
- GraphRAG shines when meaningful relationships exist between items.
- Retrieval quality directly determines how useful an LLM-powered agent can be.

# Project Structure
```
rag-arena-starter/
├── data/                    # Raw and processed data (JSON, embeddings)
├── docker-compose.yml
├── app/
│   ├── cli.py
│   ├── embed_books.py
│   ├── load_postgres.py
│   ├── load_neo4j.py
│   ├── retrieve_postgres.py
│   └── retrieve_neo4j.py
└── README.md
```



