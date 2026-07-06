"""
Script:   retrieve_postgres.py
Phase:    B (Stage 4 -- retrieval)
Room:     1 -- Naive RAG (Postgres + pgvector)

Purpose
-------
Embeds a user's query with the SAME model used at ingest time (Ollama's
all-minilm, 384-dim) and runs a cosine-similarity nearest-neighbor search
against the `books` table via pgvector's <=> operator. This is the
"baseline" retrieval pattern Room 2's GraphRAG retrieval gets compared
against: embed -> store -> cosine similarity via SQL, nothing more.

Inputs
------
- A running Postgres instance with the `books` table already populated by
  load_postgres.py (POSTGRES_HOST env var, defaults to 'localhost').
- A running Ollama instance serving the all-minilm model (OLLAMA_HOST env
  var, defaults to 'localhost') -- same embedding source load_postgres.py's
  upstream embed_books.py used, so query and stored vectors share a space.

Outputs
-------
- retrieve_naive(query, top_k) returns a list of dicts:
    [{"id": int, "title": str, "description": str, "distance": float}, ...]
  sorted by distance ascending (0.0 = identical, larger = less similar).

LAB EXERCISE -- read this before running anything
---------------------------------------------------
The query below is intentionally missing a type cast. Run a retrieval
as-is and read the error. Then read the explanation in the lab walkthrough
(Part 3, "Build Method 1: Postgres"), comment out the first SELECT line
(add "-- " at the start) and uncomment the second one (remove the "-- "),
and run it again.

Gotchas
-------
- pgvector's <=> operator cannot resolve against a bare query parameter.
  Passing a Python list straight into `embedding <=> %s` fails with
      "operator does not exist: vector <=> numeric[]"
  because psycopg2 adapts the list to a `numeric[]` array literal, and no
  <=> overload exists for (vector, numeric[]). The INSERT side in
  load_postgres.py doesn't hit this because the destination column already
  has a declared type (VECTOR(dim)), so Postgres coerces on assignment --
  but a raw expression in SELECT/ORDER BY has no destination type to coerce
  to. Fix: explicit cast on the parameter -- `embedding <=> %s::vector`.
- <=> returns cosine DISTANCE, not similarity -- lower is better. It's easy
  to accidentally read it like a similarity score (where higher is usually
  better) and draw the wrong conclusion. This script always sorts ascending
  and labels the column "distance" (never "score") to keep that straight.
- The query embedding dimension must exactly match the stored embedding
  dimension (384 for all-minilm). If embed_books.py is ever pointed at a
  different Ollama model, this script's queries will fail loudly with a
  dimension-mismatch error from pgvector -- not silently return garbage.
- An empty `books` table (e.g. load_postgres.py hasn't been run yet) returns
  an empty list, not an error -- callers should handle zero results.

Swap points
-----------
- embed_query_ollama() is the only function tied to the embedding source.
  If a room ever needed a different text embedder, only this function (and
  the dimension check) would need to change -- the SQL/distance logic is
  embedder-agnostic.
"""

from __future__ import annotations
import os
from typing import List, Dict, Any

import numpy as np
import psycopg2
import requests
from rich.console import Console
from rich.table import Table

console = Console()

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "localhost")
OLLAMA_MODEL = "all-minilm"


def embed_query_ollama(text: str) -> np.ndarray:
    """Embed a query string via Ollama's REST API.

    Uses the exact same model/endpoint embed_books.py used at ingest time --
    query and stored vectors must come from the same embedding space, or
    cosine distance is meaningless.

    Args:
        text: The user's natural-language query.

    Returns:
        1D numpy array, 384-dim for all-minilm.
    """
    resp = requests.post(
        f"http://{OLLAMA_HOST}:11434/api/embeddings",
        json={"model": OLLAMA_MODEL, "prompt": text},
    )
    resp.raise_for_status()
    return np.array(resp.json()["embedding"])


def get_connection():
    """Connect to Postgres using POSTGRES_HOST env var (set to 'postgres' in
    docker-compose; defaults to 'localhost' when running on the host)."""
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        dbname="rag_naive", user="rag", password="ragpass",
    )


def retrieve_naive(query: str, top_k: int = 5, conn=None) -> List[Dict[str, Any]]:
    """Embed `query` and return the top_k nearest books by cosine distance.

    Args:
        query: Natural-language search text.
        top_k: How many results to return.
        conn: Optional existing psycopg2 connection (mainly for testing /
            reuse across calls). A new connection is opened if not given.

    Returns:
        List of dicts (id, title, description, distance), ascending by
        distance -- distance[0] is the closest match. Empty list if the
        table has no rows.
    """
    own_conn = conn is None
    conn = conn or get_connection()
    try:
        query_embedding = embed_query_ollama(query)
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, title, description, embedding <=> %s::vector AS distance
            FROM books
            ORDER BY distance ASC
            LIMIT %s;
            """,
            # TODO (lab exercise): run this as-is first and read the error.
            # Then go back up to the line that says "embedding <=> %s AS
            # distance" and change it to "embedding <=> %s::vector AS
            # distance" (add ::vector right after the %s), then run again.
            (query_embedding.tolist(), top_k),
        )
        rows = cur.fetchall()
        return [
            {"id": row[0], "title": row[1], "description": row[2], "distance": float(row[3])}
            for row in rows
        ]
    finally:
        if own_conn:
            conn.close()


def print_retrieval_results(query: str, results: List[Dict[str, Any]]) -> None:
    """Pretty-print retrieval results to the terminal.

    Args:
        query: The original query string, for display.
        results: Output of retrieve_naive().

    Returns:
        None -- display-only helper.
    """
    console.print(f"\n[bold]Query:[/bold] \"{query}\"\n")
    if not results:
        console.print("[yellow]No results -- is the `books` table populated?[/yellow]")
        return

    table = Table(title=f"Top {len(results)} matches (Room 1: Naive RAG / pgvector)")
    table.add_column("Rank", style="dim", width=4)
    table.add_column("ID", style="dim", width=4)
    table.add_column("Title", style="cyan")
    table.add_column("Distance", style="green", justify="right")

    for rank, r in enumerate(results, start=1):
        table.add_row(str(rank), str(r["id"]), r["title"], f"{r['distance']:.4f}")
    console.print(table)


if __name__ == "__main__":
    query = "a magical kingdom with dragons"
    results = retrieve_naive(query, top_k=5)
    print_retrieval_results(query, results)
