"""
Script:   cli.py
Phase:    Orchestration (wraps Stages 1-4)
Room:     all (Postgres + Neo4j -- see Gotchas re: the dropped Mongo room)

Purpose
-------
Single entry point for the whole pipeline: scrape -> embed -> load (per
room) -> retrieve (per room). Lets a student or instructor run any stage
without remembering each script's exact file path, e.g.:
    python cli.py scrape
    python cli.py embed
    python cli.py load --room postgres
    python cli.py load --room all
    python cli.py retrieve --room neo4j --query "a magical kingdom" --top-k 5

Inputs
------
- Must be run from the repo root (same assumption every underlying script
  already makes: they all read/write paths like "data/raw/books.json"
  relative to the process's current working directory, not relative to
  the script's own location). Running `python cli.py ...` from anywhere
  else will fail the same way running the underlying scripts directly from
  the wrong directory would -- this wrapper doesn't change that contract.

Outputs
-------
- Delegates entirely to the existing, already-verified scripts: prints
  whatever they print, returns their exit status. cli.py adds no new
  business logic of its own beyond argument parsing and wiring.

Gotchas
-------
- ONLY TWO ROOMS NOW. The original third room (Multimodal RAG / MongoDB,
  CLIP text+image embeddings) was dropped to avoid the sentence-transformers
  /torch download in the lab environment, and because it had no native
  vector index in self-hosted MongoDB anyway (brute-force cosine in
  Python). --room only accepts postgres/neo4j now; `load --room all` runs
  exactly those two. MongoDB itself is NOT removed from docker-compose --
  it's kept as a lightweight, non-replica-set logging store for
  monitor_step()'s trace logs, which is unrelated to retrieval.
- Scripts are loaded by FILE PATH via importlib, not by package import
  (`import scripts.shared.scrape_books`), because none of the scripts/
  folders have __init__.py and several already use a sys.path bootstrap
  of their own (see retrieve_postgres.py/retrieve_neo4j.py importing
  scripts/shared/monitoring.py) -- that bootstrap is relative to each
  script's own __file__, so it works correctly regardless of how cli.py
  loaded the script. Mixing package-style imports with that existing
  bootstrap would have created two different ways of resolving the same
  module and was avoided on purpose.
- Loading a script via spec_from_file_location does NOT execute its
  `if __name__ == "__main__":` block (the loaded module's __name__ is the
  file's stem, not "__main__") -- this is intentional. cli.py calls the
  underlying functions directly (scrape_all(), embed_books(), load_books(),
  retrieve_naive(), etc.) and replicates each script's own __main__ wiring
  explicitly, rather than re-running the whole file as a side effect of
  importing it.
- `load --room all` runs Postgres, then Neo4j, sequentially, in one
  process. If one room's load fails, this script does NOT swallow that and
  continue to the next room -- it fails loudly and stops, since silently
  skipping a room would violate the project's core design principle that
  all rooms must retrieve from the same shared dataset (a partially-loaded
  room would defeat that).

Swap points
-----------
- _load_module()'s file-path-based loading is the one thing that would
  change if the scripts/ folders ever became real Python packages with
  __init__.py files -- everything downstream of it (the command functions)
  would stay the same.
"""

from __future__ import annotations
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent


def _load_module(relative_path: str):
    """Load a script as a module by file path, without requiring __init__.py
    packages and without triggering its `if __name__ == "__main__":` block.

    Args:
        relative_path: Path to the script, relative to the repo root.

    Returns:
        The loaded module object.
    """
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cmd_scrape(args: argparse.Namespace) -> None:
    """Run Stage 1: scrape books.toscrape.com -> data/raw/books.json."""
    mod = _load_module("scripts/shared/scrape_books.py")
    books = mod.scrape_all()
    mod.print_books_summary(books)


def cmd_embed(args: argparse.Namespace) -> None:
    """Run Stage 2: embed scraped books -> data/processed/*.npy."""
    mod = _load_module("scripts/shared/embed_books.py")
    with open(mod.BOOKS_JSON, "r", encoding="utf-8") as f:
        books = json.load(f)

    ollama_text, book_ids = mod.embed_books(books)
    mod.save_embeddings(ollama_text, book_ids)
    mod.print_embedding_summary(ollama_text, book_ids)


def _load_books_and_embeddings(embeddings_path: str):
    """Shared helper: load books.json + an embeddings .npy + the alignment
    index, used by every load_* command (all three rooms need this same
    trio of inputs, just pointed at different embedding files)."""
    books_json = REPO_ROOT / "data/raw/books.json"
    embedding_index = REPO_ROOT / "data/processed/embedding_index.json"
    with open(books_json, "r", encoding="utf-8") as f:
        books = json.load(f)
    embeddings = np.load(embeddings_path)
    with open(embedding_index, "r") as f:
        book_ids = json.load(f)["row_to_book_id"]
    return books, embeddings, book_ids


def _load_postgres() -> None:
    mod = _load_module("scripts/naive_vector/load_postgres.py")
    books, embeddings, book_ids = _load_books_and_embeddings(REPO_ROOT / "data/processed/ollama_text_embeddings.npy")
    conn = mod.get_connection()
    mod.ensure_schema(conn, dim=embeddings.shape[1])
    n = mod.load_books(conn, books, embeddings, book_ids)
    mod.print_load_summary(conn, n)


def _load_neo4j() -> None:
    mod = _load_module("scripts/graph_rag/load_neo4j.py")
    books, embeddings, book_ids = _load_books_and_embeddings(REPO_ROOT / "data/processed/ollama_text_embeddings.npy")
    driver = mod.get_driver()
    mod.ensure_vector_index(driver, dim=embeddings.shape[1])
    n = mod.load_books(driver, books, embeddings, book_ids)
    mod.print_load_summary(driver, n)
    driver.close()


_LOAD_DISPATCH = {"postgres": _load_postgres, "neo4j": _load_neo4j}


def cmd_load(args: argparse.Namespace) -> None:
    """Run Stage 3: load embeddings into one room, or all three in sequence.

    Note: 'all' runs sequentially and stops on the first failure rather than
    continuing past a broken room -- see module Gotchas for why.
    """
    rooms = list(_LOAD_DISPATCH.keys()) if args.room == "all" else [args.room]
    for room in rooms:
        print(f"\n=== Loading room: {room} ===")
        _LOAD_DISPATCH[room]()


def _retrieve_postgres(query: str, top_k: int, expand_limit: int) -> None:
    mod = _load_module("scripts/naive_vector/retrieve_postgres.py")
    results = mod.retrieve_naive(query, top_k=top_k)
    mod.print_retrieval_results(query, results)


def _retrieve_neo4j(query: str, top_k: int, expand_limit: int) -> None:
    mod = _load_module("scripts/graph_rag/retrieve_neo4j.py")
    results = mod.retrieve_graphrag(query, expand_limit=expand_limit)
    mod.print_retrieval_results(query, results)


_RETRIEVE_DISPATCH = {"postgres": _retrieve_postgres, "neo4j": _retrieve_neo4j}


def cmd_retrieve(args: argparse.Namespace) -> None:
    """Run Stage 4: retrieve from one room with a given query."""
    _RETRIEVE_DISPATCH[args.room](args.query, args.top_k, args.expand_limit)


def build_parser() -> argparse.ArgumentParser:
    """Build the full argparse CLI surface."""
    parser = argparse.ArgumentParser(prog="cli.py", description="RAG Arena pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("scrape", help="Stage 1: scrape books.toscrape.com").set_defaults(func=cmd_scrape)

    sub.add_parser("embed", help="Stage 2: embed scraped books").set_defaults(func=cmd_embed)

    p_load = sub.add_parser("load", help="Stage 3: load embeddings into a room's database")
    p_load.add_argument("--room", choices=["postgres", "neo4j", "all"], required=True)
    p_load.set_defaults(func=cmd_load)

    p_retrieve = sub.add_parser("retrieve", help="Stage 4: retrieve from a room")
    p_retrieve.add_argument("--room", choices=["postgres", "neo4j"], required=True)
    p_retrieve.add_argument("--query", required=True)
    p_retrieve.add_argument("--top-k", type=int, default=5, dest="top_k")
    p_retrieve.add_argument("--expand-limit", type=int, default=5, dest="expand_limit",
                             help="Neo4j only -- ignored by other rooms")
    p_retrieve.set_defaults(func=cmd_retrieve)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
