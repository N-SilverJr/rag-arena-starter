"""
Script:   load_neo4j.py
Phase:    A (shared setup) -- Stage 3b
Room:     Neo4j / GraphRAG

Purpose
-------
Loads books as :Book nodes (with their Ollama text embedding as a property)
and connects them to :Category nodes via :BELONGS_TO edges. Also creates a
native vector index on Book.embedding, so Room 2's retriever can do a real
vector-similarity lookup to find an entry node, then traverse BELONGS_TO
outward to pull in category-related books -- the hybrid GraphRAG pattern
(vector entry + graph expansion), not pure vector search running inside a
graph database.

Inputs
------
- data/raw/books.json
- data/processed/ollama_text_embeddings.npy
- data/processed/embedding_index.json
(Same embedding source as Room 1/Postgres -- both rooms reason about text
semantic similarity.)

Outputs
-------
- :Book nodes, :Category nodes, :BELONGS_TO edges in Neo4j
- A vector index named "book_embeddings" on Book.embedding

LAB EXERCISE -- read this before running anything
--------------------------------------------------
The MERGE statement below is intentionally incomplete. Run `load --room
neo4j` TWICE in a row, as-is. Nothing will visibly crash, that's the trap.
Open http://localhost:7474 and count the :Book nodes -- you'll have double
what you expect. Read the explanation in the lab walkthrough (Part 3,
"Build Method 2: Neo4j"), delete the "// " at the start of the SET line
below (this is real Cypher comment syntax), and run it twice again.

Gotchas
-------
- Cypher's MERGE matches on the FULL property pattern given to it, not just
  a key. Merging on {id, title, description, embedding} all at once will
  silently create a SECOND node if any property changes between runs (e.g.
  embedding numbers almost always differ slightly between runs due to
  floating point rounding) -- confirmed with a faithful simulation of this
  exact behavior in dev testing. The fix: MERGE on the unique key ONLY
  (id), then SET the rest of the properties separately, which is what the
  commented-out line below does once you uncomment it.
- Neo4j vector indexes require Neo4j 5.11+. Creating the index is itself
  idempotent here (CREATE VECTOR INDEX IF NOT EXISTS), but the index won't
  return meaningful results until nodes actually have the embedding
  property set.
"""

from __future__ import annotations
import json
import numpy as np
import os
from typing import Dict, List, Any
from neo4j import GraphDatabase
from rich.console import Console
from rich.table import Table

console = Console()

BOOKS_JSON = "data/raw/books.json"
EMBEDDINGS_NPY = "data/processed/ollama_text_embeddings.npy"
EMBEDDING_INDEX = "data/processed/embedding_index.json"

NEO4J_URI = f"bolt://{os.environ.get('NEO4J_HOST', 'localhost')}:7687"
NEO4J_AUTH = ("neo4j", "ragpass123")


def get_driver():
    """Returns a Neo4j driver connected via NEO4J_HOST env var (set to
    'neo4j' in docker-compose; defaults to 'localhost' on the host)."""
    return GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)


def ensure_vector_index(driver, dim: int) -> None:
    """Create the vector index on Book.embedding if it doesn't already exist.

    Args:
        driver: An open Neo4j driver.
        dim: Embedding dimension (384 for Ollama's all-minilm).
    """
    with driver.session() as session:
        session.run(
            f"""
            CREATE VECTOR INDEX book_embeddings IF NOT EXISTS
            FOR (b:Book) ON (b.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}
        """
        )


def load_books(
    driver, books: Dict[str, Any], embeddings: np.ndarray, book_ids: List[str]
) -> int:
    """Upsert every book as a :Book node, linked to its :Category via :BELONGS_TO.

    Args:
        driver: An open Neo4j driver.
        books: Full books dict, keyed by book_id.
        embeddings: Array of shape (n_books, dim), row order matching book_ids.
        book_ids: row_to_book_id list -- row i's embedding belongs to books[book_ids[i]].

    Returns:
        Number of books upserted.
    """
    with driver.session() as session:
        for i, book_id in enumerate(book_ids):
            record = books[book_id]
            session.run(
                """
                MERGE (b:Book {id: $id})
                // TODO (lab exercise): run this twice as-is first and check
                // the node count in the Neo4j browser. Then delete the
                // "// " at the start of the line below (real Cypher
                // comment syntax) and run it twice again.
                SET b.title = $title, b.description = $description, b.embedding = $embedding
                MERGE (c:Category {name: $category})
                MERGE (b)-[:BELONGS_TO]->(c)
                """,
                id=int(book_id),
                title=record["title"],
                description=record["description"],
                embedding=embeddings[i].tolist(),
                category=record["category"],
            )
    return len(book_ids)


def print_load_summary(driver, n_loaded: int) -> None:
    """Print a count + sample of what's actually in the graph after loading."""
    console.print(
        f"\n[bold green]✓[/bold green] Upserted [bold]{n_loaded}[/bold] books into Neo4j.\n"
    )
    with driver.session() as session:
        result = session.run(
            "MATCH (b:Book)-[:BELONGS_TO]->(c:Category) RETURN b.id, b.title, c.name LIMIT 5"
        )
        rows = list(result)

    table = Table(title="Sample :Book -[:BELONGS_TO]-> :Category")
    table.add_column("ID", style="dim")
    table.add_column("Title", style="cyan")
    table.add_column("Category", style="magenta")
    for row in rows:
        table.add_row(str(row["b.id"]), row["b.title"], row["c.name"])
    console.print(table)


if __name__ == "__main__":
    with open(BOOKS_JSON, "r", encoding="utf-8") as f:
        books = json.load(f)
    embeddings = np.load(EMBEDDINGS_NPY)
    with open(EMBEDDING_INDEX, "r") as f:
        book_ids = json.load(f)["row_to_book_id"]

    driver = get_driver()
    ensure_vector_index(driver, dim=embeddings.shape[1])
    n = load_books(driver, books, embeddings, book_ids)
    print_load_summary(driver, n)
    driver.close()
