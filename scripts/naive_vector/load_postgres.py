"""
Script:   load_postgres.py
Phase:    A (shared setup) -- Stage 3a
Room:     Postgres / Naive RAG

Purpose
-------
Loads precomputed Ollama text embeddings (from embed_books.py's output) into
the Postgres+pgvector "books" table. Reads data/raw/books.json for metadata
and data/processed/ollama_text_embeddings.npy + embedding_index.json for the
vectors, joining them by row index -> book_id.

Inputs
------
- data/raw/books.json
- data/processed/ollama_text_embeddings.npy
- data/processed/embedding_index.json

Outputs
-------
- Populates (or updates) the `books` table in the rag_naive Postgres database

LAB EXERCISE -- read this before running anything
-------------------------------------------------
The INSERT statement below is intentionally incomplete. Run `load --room
postgres` TWICE in a row, as-is, and watch what happens on the second run.
Then read the explanation in the lab walkthrough (Part 3, "Build Method 1:
Postgres"), uncomment the `ON CONFLICT ... DO UPDATE` lines below, and run
it twice again.

Gotchas
-------
- A plain INSERT fails on the second run with "duplicate key value violates
  unique constraint" -- you'll see this yourself in a moment. The fix is
  ON CONFLICT (id) DO UPDATE: rerunning this script after a re-scrape or
  re-embed UPDATES existing rows instead of erroring or duplicating. This
  pattern is called an upsert.
- Table creation (CREATE TABLE IF NOT EXISTS) is intentionally separate from
  the per-row load loop -- dropping and recreating the table on every load
  would also "solve" the duplicate-key issue, but destructively.
"""

from __future__ import annotations
import psycopg2
import json
import numpy as np
import os
from typing import Dict, List, Any
from rich.console import Console
from rich.table import Table

console = Console()

BOOKS_JSON = "data/raw/books.json"
EMBEDDINGS_NPY = "data/processed/ollama_text_embeddings.npy"
EMBEDDING_INDEX = "data/processed/embedding_index.json"


def get_connection():
    """Connect to Postgres using POSTGRES_HOST env var (set to 'postgres' in
    docker-compose; defaults to 'localhost' when running on the host)."""
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        dbname="rag_naive", user="rag", password="ragpass",
    )


def ensure_schema(conn, dim: int) -> None:
    """Create the pgvector extension and books table if they don't exist yet.

    Args:
        conn: An open psycopg2 connection.
        dim: Embedding dimension -- must match embeddings.shape[1] exactly.
    """
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS books (
            id INT PRIMARY KEY, title TEXT, description TEXT, embedding VECTOR({dim})
        );
    """)
    conn.commit()


def load_books(conn, books: Dict[str, Any], embeddings: np.ndarray, book_ids: List[str]) -> int:
    """Upsert every book + its embedding into the books table.

    Args:
        conn: An open psycopg2 connection.
        books: Full books dict, keyed by book_id (from books.json).
        embeddings: Array of shape (n_books, dim), row order matching book_ids.
        book_ids: row_to_book_id list from embedding_index.json -- row i's
            embedding belongs to books[book_ids[i]].

    Returns:
        Number of rows upserted.
    """
    cur = conn.cursor()
    for i, book_id in enumerate(book_ids):
        record = books[book_id]
        cur.execute(
            """
            INSERT INTO books (id, title, description, embedding)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE
                SET title = EXCLUDED.title,
                    description = EXCLUDED.description,
                    embedding = EXCLUDED.embedding;
            """,
            (int(book_id), record["title"], record["description"], embeddings[i].tolist()),
        )
    conn.commit()
    return len(book_ids)


def print_load_summary(conn, n_loaded: int) -> None:
    """Print a count + sample of what's actually in the table after loading."""
    console.print(f"\n[bold green]✓[/bold green] Upserted [bold]{n_loaded}[/bold] books into Postgres.\n")
    cur = conn.cursor()
    cur.execute("SELECT id, title FROM books ORDER BY id LIMIT 5;")
    rows = cur.fetchall()

    table = Table(title="Sample rows now in `books`")
    table.add_column("ID", style="dim")
    table.add_column("Title", style="cyan")
    for row_id, title in rows:
        table.add_row(str(row_id), title)
    console.print(table)


if __name__ == "__main__":
    with open(BOOKS_JSON, "r", encoding="utf-8") as f:
        books = json.load(f)
    embeddings = np.load(EMBEDDINGS_NPY)
    with open(EMBEDDING_INDEX, "r") as f:
        book_ids = json.load(f)["row_to_book_id"]

    conn = get_connection()
    ensure_schema(conn, dim=embeddings.shape[1])
    n = load_books(conn, books, embeddings, book_ids)
    print_load_summary(conn, n)
