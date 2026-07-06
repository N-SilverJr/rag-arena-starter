"""
Script:   retrieve_neo4j.py
Phase:    B (Stage 4 -- retrieval)
Room:     2 -- GraphRAG (Neo4j)

Purpose
-------
Implements the hybrid GraphRAG pattern: vector similarity search finds an
ENTRY node (the single book closest to the query), then graph traversal
along :BELONGS_TO expands outward to pull in other books that share the
entry node's category. The result is not just "top-k nearest vectors" --
it's one strong vector match plus its graph neighborhood, which is what
makes this room's retrieval architecture genuinely different from Room 1's
pure vector lookup.

Inputs
------
- A running Neo4j instance with :Book / :Category / :BELONGS_TO data and
  the "book_embeddings" vector index already created by load_neo4j.py
  (NEO4J_HOST env var, defaults to 'localhost').
- A running Ollama instance serving all-minilm (OLLAMA_HOST env var) --
  same embedding source as load_neo4j.py used, so query and stored vectors
  share a space. (Same embedding source as Room 1/Postgres.)

Outputs
-------
- retrieve_graphrag(query, expand_limit) returns a list of dicts, the first
  of which is the vector entry point and the rest its graph-expanded
  neighbors, with expanded_from_id/expanded_from_title making explicit
  which entry each expansion came from:
    [
      {"id": int, "title": str, "category": str, "score": float, "source": "vector_entry",
       "expanded_from_id": None, "expanded_from_title": None},
      {"id": int, "title": str, "category": str, "score": None,  "source": "graph_expansion",
       "expanded_from_id": <entry's id>, "expanded_from_title": <entry's title>},
      ...
    ]

LAB EXERCISE -- read this before running anything
---------------------------------------------------
The expansion query below is intentionally missing a filter. Run a
retrieval as-is and look at the "Expanded From" column in the results --
you'll find a book that shows up as having expanded from itself. Then read
the explanation in the lab walkthrough (Part 3, "Build Method 2: Neo4j"),
delete the "// " at the start of the WHERE line below (this is real Cypher
comment syntax), and run it again.

Gotchas
-------
- SCORE CONVENTION IS OPPOSITE ROOM 1's. Neo4j's vector index returns a
  SIMILARITY score from db.index.vector.queryNodes -- higher is better.
  Room 1/Postgres's pgvector <=> operator returns cosine DISTANCE -- lower
  is better. These are inverses of each other. This script deliberately
  sets expanded-context entries' score to None rather than 0 or -1, so a
  careless cross-room comparison fails loudly instead of quietly looking
  like a real number.
- ENTRY-NODE SELF-MATCH. The expansion pattern
  (b:Book)-[:BELONGS_TO]->(c:Category)<-[:BELONGS_TO]-(related:Book)
  matches the entry node itself as one of its own "related" results,
  because the entry node satisfies both the `b` and `related` sides of the
  pattern. Without an explicit `WHERE related.id <> $entry_id`, a book
  would appear in its own expanded context -- you'll see this yourself
  before fixing it.
- The Python Neo4j driver does not auto-convert numpy types. The query
  vector must be a plain Python list of floats, hence the .tolist() call.
- Expansion order is deterministic (ORDER BY related.id ASC), not
  similarity-ranked. This means "expanded context" reflects graph
  structure, not relevance: if a category has more books than
  expand_limit, the ones kept are whichever have the lowest IDs, not the
  ones most similar to the query.

Swap points
-----------
- embed_query_ollama() is identical to Room 1's -- both rooms share the
  Ollama all-minilm embedding space by design.
- expand_limit controls how many graph-neighbors are pulled in; raising it
  trades "more context" for "more graph-structural noise" since expansion
  isn't relevance-ranked (see Gotchas).
"""

from __future__ import annotations
import os
from typing import List, Dict, Any, Optional

import numpy as np
import requests
from neo4j import GraphDatabase
from rich.console import Console
from rich.table import Table

console = Console()

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "localhost")
OLLAMA_MODEL = "all-minilm"

NEO4J_URI = f"bolt://{os.environ.get('NEO4J_HOST', 'localhost')}:7687"
NEO4J_AUTH = ("neo4j", "ragpass123")


def embed_query_ollama(text: str) -> np.ndarray:
    """Embed a query string via Ollama's REST API.

    Identical embedding source to Room 1 and to load_neo4j.py's ingest-time
    embeddings -- query and stored vectors must share a space.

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


def get_driver():
    """Returns a Neo4j driver connected via NEO4J_HOST env var (set to
    'neo4j' in docker-compose; defaults to 'localhost' on the host)."""
    return GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)


def vector_search_entry(driver, query_embedding: np.ndarray) -> Optional[Dict[str, Any]]:
    """Find the single closest :Book node to the query via the vector index.

    Args:
        driver: An open Neo4j driver.
        query_embedding: The query's embedding, same dim as the index (384).

    Returns:
        Dict with id, title, category, score (similarity, higher=better),
        or None if the graph has no Book nodes yet.
    """
    with driver.session() as session:
        result = session.run(
            """
            CALL db.index.vector.queryNodes('book_embeddings', 1, $query_vector)
            YIELD node, score
            MATCH (node)-[:BELONGS_TO]->(c:Category)
            RETURN node.id AS id, node.title AS title, c.name AS category, score
            """,
            query_vector=query_embedding.tolist(),
        )
        record = result.single()
        if record is None:
            return None
        return {
            "id": record["id"],
            "title": record["title"],
            "category": record["category"],
            "score": float(record["score"]),
            "source": "vector_entry",
            "expanded_from_id": None,
            "expanded_from_title": None,
        }


def expand_via_category(driver, entry_id: int, entry_title: str, expand_limit: int = 5) -> List[Dict[str, Any]]:
    """Traverse outward from the entry node to other books in its category.

    Args:
        driver: An open Neo4j driver.
        entry_id: The id of the vector-search entry node (excluded from
            results once the lab exercise's WHERE filter is uncommented).
        entry_title: The entry node's title, attached to each result as
            expanded_from_title so the lineage is visible without the
            caller having to look it up.
        expand_limit: Max number of sibling books to return.

    Returns:
        List of dicts (id, title, category, score=None, source="graph_expansion",
        expanded_from_id, expanded_from_title), ordered deterministically by
        id ascending. Empty list if the entry node has no category-siblings.
    """
    with driver.session() as session:
        result = session.run(
            """
            MATCH (b:Book {id: $entry_id})-[:BELONGS_TO]->(c:Category)<-[:BELONGS_TO]-(related:Book)
            // TODO (lab exercise): run this as-is first and check the
            // "Expanded From" column for a book that expanded from itself.
            // Then delete the "// " at the start of the line below (real
            // Cypher comment syntax) and run it again.
             WHERE related.id <> $entry_id
            RETURN related.id AS id, related.title AS title, c.name AS category
            ORDER BY related.id ASC
            LIMIT $expand_limit
            """,
            entry_id=entry_id,
            expand_limit=expand_limit,
        )
        return [
            {
                "id": record["id"],
                "title": record["title"],
                "category": record["category"],
                "score": None,
                "source": "graph_expansion",
                "expanded_from_id": entry_id,
                "expanded_from_title": entry_title,
            }
            for record in result
        ]


def retrieve_graphrag(query: str, expand_limit: int = 5, driver=None) -> List[Dict[str, Any]]:
    """Run the full hybrid GraphRAG retrieval: vector entry + graph expansion.

    Args:
        query: Natural-language search text.
        expand_limit: How many category-sibling books to pull in.
        driver: Optional existing Neo4j driver (mainly for testing/reuse).
            A new driver is opened and closed if not given.

    Returns:
        List of dicts -- first element is the vector entry point (source=
        "vector_entry", expanded_from_title=None), remaining elements are
        its graph-expanded neighbors (source="graph_expansion",
        expanded_from_title=<the entry's title>). Empty list if the graph
        has no Book nodes yet.
    """
    own_driver = driver is None
    driver = driver or get_driver()
    try:
        query_embedding = embed_query_ollama(query)
        entry = vector_search_entry(driver, query_embedding)
        if entry is None:
            return []
        neighbors = expand_via_category(driver, entry["id"], entry["title"], expand_limit)
        return [entry] + neighbors
    finally:
        if own_driver:
            driver.close()


def print_retrieval_results(query: str, results: List[Dict[str, Any]]) -> None:
    """Pretty-print retrieval results to the terminal.

    Args:
        query: The original query string, for display.
        results: Output of retrieve_graphrag().

    Returns:
        None -- display-only helper.
    """
    console.print(f"\n[bold]Query:[/bold] \"{query}\"\n")
    if not results:
        console.print("[yellow]No results -- is the graph populated?[/yellow]")
        return

    table = Table(title="Room 2: GraphRAG (vector entry + category expansion)")
    table.add_column("Source", style="dim")
    table.add_column("ID", style="dim", width=4)
    table.add_column("Title", style="cyan")
    table.add_column("Category", style="magenta")
    table.add_column("Score (similarity)", style="green", justify="right")
    table.add_column("Expanded From", style="yellow")

    for r in results:
        score_str = f"{r['score']:.4f}" if r["score"] is not None else "-"
        expanded_from = (
            f"#{r['expanded_from_id']} {r['expanded_from_title']}"
            if r["expanded_from_title"] is not None else "-"
        )
        table.add_row(r["source"], str(r["id"]), r["title"], r["category"], score_str, expanded_from)
    console.print(table)


if __name__ == "__main__":
    query = "a magical kingdom with dragons"
    results = retrieve_graphrag(query, expand_limit=5)
    print_retrieval_results(query, results)
