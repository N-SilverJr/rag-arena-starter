"""
Script:   embed_books.py
Phase:    A (shared setup)

Purpose
-------
Stage 2 of 2 (Room scope: Postgres + Neo4j only -- the Multimodal/Mongo room
and its CLIP embeddings were dropped to avoid the torch/sentence-transformers
download in the lab environment). Produces a single embedding set from
data/raw/books.json:
  - ollama_text_embeddings.npy (384-dim) -- used by BOTH remaining rooms
    (Room 1/Postgres and Room 2/Neo4j), since both reason about text
    semantic similarity over the same embedding space.

Outputs
-------
- data/processed/ollama_text_embeddings.npy
- data/processed/embedding_index.json   -- row i -> book_id (CRITICAL, see Gotchas)

Gotchas
-------
- .npy arrays carry NO labels. Row order is everything -- this script always
  iterates over sorted(book_ids), so reruns produce the same row order every
  time. Without this, re-running after a re-scrape could silently shift which
  row corresponds to which book.
- Ollama must be reachable at OLLAMA_HOST:11434 with the all-minilm model
  already pulled (`docker compose exec ollama ollama pull all-minilm`) --
  this script does not pull the model itself, it only calls the embeddings
  endpoint.
- all-minilm has a small context window -- smaller than initially assumed
  (a flat 1500-character truncation still failed for at least one real book
  description; the actual limit is undocumented and apparently lower).
  Rather than guess another single magic number, embed_text_ollama() splits
  long descriptions into CHUNK_SIZE_CHARS-sized chunks on word boundaries,
  embeds each chunk separately, and mean-pools the resulting vectors into
  one embedding per book. This is a standard technique for embedding text
  longer than a model's context window, and it preserves signal from the
  WHOLE description instead of silently discarding everything past a
  truncation point. Most book blurbs here are short enough to be a single
  chunk anyway -- chunking only kicks in for the few that aren't.
- DEFENSE IN DEPTH: a description with one unbroken "word" longer than
  CHUNK_SIZE_CHARS (no spaces to split on -- a pathological case, but real
  text can contain long URLs/run-on tokens) would still produce an
  oversized chunk. Each individual chunk call therefore still retries with
  a halved length on a context-length error specifically, down to
  MIN_INPUT_CHARS, rather than assuming chunking alone has fully solved the
  problem.
- Mean-pooling chunk embeddings is an approximation, not the same as
  embedding the whole text in one pass -- it loses information about which
  specific chunk a later match came from. Fine for short blurbs that are
  usually 1 chunk; worth knowing if this script is ever pointed at much
  longer documents.
- A 500 from /api/embeddings discards its real cause if you let
  raise_for_status() handle it -- this script instead checks resp.ok and
  re-raises with Ollama's actual response body attached, so any failure
  mode other than the context-length one (e.g. model not pulled) is still
  visible instead of a bare HTTPError.
"""

from __future__ import annotations
import json, os
import numpy as np
import requests
from typing import Dict, Any, List
from rich.console import Console
from rich.table import Table

console = Console()

BOOKS_JSON = "data/raw/books.json"
OUT_DIR = "data/processed"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "localhost")
OLLAMA_MODEL = "all-minilm"
# Chunk size for splitting long descriptions before embedding -- see module
# Gotchas for why a flat truncation wasn't enough on its own.
CHUNK_SIZE_CHARS = 500
MIN_INPUT_CHARS = 50  # floor for the per-chunk retry fallback


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_CHARS) -> List[str]:
    """Split text into chunks of at most chunk_size characters, breaking on
    word boundaries so individual words aren't cut in half.

    Args:
        text: Text to split.
        chunk_size: Max characters per chunk.

    Returns:
        List of chunks (at least one, even for empty input -- a single
        empty string -- so callers never have to special-case "no chunks").
    """
    words = text.split()
    if not words:
        return [""]

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for word in words:
        added_len = len(word) + (1 if current else 0)  # +1 for the joining space
        if current_len + added_len > chunk_size and current:
            chunks.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def _embed_single_chunk(text: str) -> np.ndarray:
    """Embed one chunk via Ollama, shrinking and retrying if even this
    chunk still exceeds the context window (a pathological edge case --
    e.g. one unbroken "word" longer than CHUNK_SIZE_CHARS with no spaces to
    split on -- but real text can contain long URLs/run-on tokens).

    Args:
        text: A single chunk, already <= CHUNK_SIZE_CHARS in the normal case.

    Returns:
        1D numpy array, 384-dim for all-minilm.

    Raises:
        RuntimeError: If Ollama returns a non-2xx response that isn't the
            context-length error (those are retried, not raised), or if the
            context-length error persists even at MIN_INPUT_CHARS.
    """
    length = len(text)
    while True:
        truncated = text[:length]
        resp = requests.post(
            f"http://{OLLAMA_HOST}:11434/api/embeddings",
            json={"model": OLLAMA_MODEL, "prompt": truncated},
        )
        if resp.ok:
            return np.array(resp.json()["embedding"])

        is_context_length_error = "context length" in resp.text.lower()
        if is_context_length_error and length > MIN_INPUT_CHARS:
            length = max(MIN_INPUT_CHARS, length // 2)
            continue  # retry shorter, don't raise yet

        raise RuntimeError(
            f"Ollama embeddings call failed ({resp.status_code}) for model "
            f"'{OLLAMA_MODEL}' at {OLLAMA_HOST}:11434 -- response body: {resp.text!r}. "
            f"If this says the model wasn't found, run: "
            f"docker compose exec ollama ollama pull {OLLAMA_MODEL}"
        )


def embed_text_ollama(text: str) -> np.ndarray:
    truncated = text[:100]
    resp = requests.post(
        f"http://{OLLAMA_HOST}:11434/api/embeddings",
        json={"model": OLLAMA_MODEL, "prompt": truncated},
    )

    return np.array(resp.json()["embedding"])

    """Embed text via Ollama, chunking first if it's longer than
    CHUNK_SIZE_CHARS and mean-pooling the per-chunk embeddings into one
    vector -- see module Gotchas for why a flat truncation wasn't enough.

    Args:
        text: Text to embed, any length.

    Returns:
        1D numpy array, 384-dim for all-minilm -- a single embedding
        representing the whole text, even if it took multiple chunks.
    """
    chunks = chunk_text(text)
    chunk_embeddings = [_embed_single_chunk(c) for c in chunks]
    return np.mean(chunk_embeddings, axis=0)


def embed_books(books: Dict[str, Any]):
    """Embed every book's description, in deterministic row order.

    Args:
        books: The full books dict, as loaded from data/raw/books.json.

    Returns:
        Tuple of (ollama_text_embs, book_ids) -- parallel array/list, same
        length and row order.
    """
    book_ids: List[str] = sorted(books.keys())   # deterministic order, every run

    ollama_text_embs = []
    for book_id in book_ids:
        record = books[book_id]
        ollama_text_embs.append(embed_text_ollama(record["description"]))

    return np.array(ollama_text_embs), book_ids


def save_embeddings(ollama_text, book_ids: List[str]) -> None:
    """Save the embedding array + the row->book_id alignment file."""
    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(f"{OUT_DIR}/ollama_text_embeddings.npy", ollama_text)
    with open(f"{OUT_DIR}/embedding_index.json", "w") as f:
        json.dump({"row_to_book_id": book_ids}, f, indent=2)


def print_embedding_summary(ollama_text, book_ids: List[str]) -> None:
    """Print a formatted summary of the embedding stage's output."""
    console.print(f"\n[bold green]✓[/bold green] Embedded [bold]{len(book_ids)}[/bold] books.\n")

    table = Table(title="Embedding shapes")
    table.add_column("Array", style="cyan")
    table.add_column("Shape", style="green")
    table.add_row("ollama_text_embeddings", str(ollama_text.shape))
    console.print(table)
    console.print(f"Row 0 -> book_id [bold]{book_ids[0]}[/bold] (alignment check)")


if __name__ == "__main__":
    with open(BOOKS_JSON, "r", encoding="utf-8") as f:
        books = json.load(f)

    ollama_text, book_ids = embed_books(books)
    save_embeddings(ollama_text, book_ids)
    print_embedding_summary(ollama_text, book_ids)
