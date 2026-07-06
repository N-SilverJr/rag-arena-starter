"""
Script:   scrape_books.py
Phase:    A (shared setup)
Room:     shared

Purpose
-------
Stage 1 of 2. Scrapes books.toscrape.com (title, price, category,
description) and saves the result to data/raw/books.json. This is the
single source of truth every other stage and both rooms read from.
(Cover-image downloading was removed along with the Multimodal/CLIP room --
nothing in the remaining pipeline needs images.)

Gotchas
-------
- books.json is keyed by book_id rather than being a flat list. Re-running
  this script overwrites each book's entry by key instead of appending a
  duplicate. A flat list would double your dataset every re-scrape.
- requests' default response encoding can silently mis-decode special
  characters (same class of bug as the Week 3 "£" mojibake) -- this script
  forces response.encoding = 'utf-8' before parsing text fields.
"""

from __future__ import annotations

import requests
from bs4 import BeautifulSoup
import json
import os
import re
from typing import Dict, List, Any

from rich.console import Console
from rich.table import Table

console = Console()

BASE_URL = "https://books.toscrape.com/"
OUTPUT_JSON = "data/raw/books.json"

CATEGORIES: Dict[str, str] = {
    "Fantasy": "catalogue/category/books/fantasy_19/index.html",
    "Travel": "catalogue/category/books/travel_2/index.html",
}

BookRecord = Dict[str, Any]


def get_book_links(category_url: str) -> List[str]:
    """Fetch a category listing page and return the detail-page URL for every book on it.

    Args:
        category_url: Full URL of a category listing page.

    Returns:
        List of absolute URLs, one per book detail page on this listing page.
        Does NOT follow pagination.
    """
    resp = requests.get(category_url)
    resp.encoding = "utf-8"
    soup = BeautifulSoup(resp.text, "html.parser")
    return [requests.compat.urljoin(category_url, h3["href"]) for h3 in soup.select("h3 a")]


def extract_book_id(detail_url: str) -> str:
    """Extract the numeric book ID embedded in a detail-page URL.

    Args:
        detail_url: A book's detail-page URL.

    Returns:
        The numeric ID as a string (e.g. "868"), or the full URL as a
        fallback key if no ID pattern is found.
    """
    match = re.search(r"_(\d+)/index\.html", detail_url)
    return match.group(1) if match else detail_url


def scrape_book_detail(detail_url: str, category: str) -> BookRecord:
    """Fetch and parse a single book's detail page.

    Args:
        detail_url: Full URL of the book's detail page.
        category: Category name this book was discovered under.

    Returns:
        Dict with keys: title (str), price (float), category (str),
        description (str), detail_url (str).
    """
    resp = requests.get(detail_url)
    resp.encoding = "utf-8"
    soup = BeautifulSoup(resp.text, "html.parser")

    title = soup.select_one("div.product_main h1").get_text(strip=True)
    price = float(soup.select_one("p.price_color").get_text(strip=True).replace("£", "").strip())

    desc_tag = soup.select_one("#product_description")
    description = ""
    if desc_tag:
        desc_p = desc_tag.find_next_sibling("p")
        description = desc_p.get_text(strip=True) if desc_p else ""

    return {"title": title, "price": price, "category": category,
            "description": description, "detail_url": detail_url}


def scrape_all() -> Dict[str, BookRecord]:
    """Scrape every category in CATEGORIES and merge results into books.json.

    Loads any existing data/raw/books.json first and merges new results into
    it by book_id, so reruns update existing entries rather than duplicating.

    Returns:
        The full dict of all books, keyed by book_id, after merging.
    """
    books: Dict[str, BookRecord] = {}
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            books = json.load(f)

    for category, path in CATEGORIES.items():
        category_url = requests.compat.urljoin(BASE_URL, path)
        for detail_url in get_book_links(category_url):
            book_id = extract_book_id(detail_url)
            record = scrape_book_detail(detail_url, category)
            record["id"] = book_id
            books[book_id] = record

    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(books, f, indent=2, ensure_ascii=False)
    return books


def print_books_summary(books: Dict[str, BookRecord], sample_size: int = 5) -> None:
    """Print a formatted count + sample table of scraped books to the terminal.

    Args:
        books: The full books dict as returned by scrape_all().
        sample_size: How many sample rows to display (default 5).

    Returns:
        None -- display-only helper.
    """
    console.print(f"\n[bold green]✓[/bold green] Scraped [bold]{len(books)}[/bold] books total.\n")

    table = Table(title=f"Sample of {min(sample_size, len(books))} books", show_lines=False)
    table.add_column("ID", style="dim", width=6)
    table.add_column("Title", style="cyan", overflow="fold")
    table.add_column("Category", style="magenta")
    table.add_column("Price", style="green", justify="right")

    for book_id, record in list(books.items())[:sample_size]:
        table.add_row(book_id, record["title"][:40] + ("…" if len(record["title"]) > 40 else ""),
                      record["category"], f"£{record['price']:.2f}")

    console.print(table)


if __name__ == "__main__":
    scraped_books = scrape_all()
    print_books_summary(scraped_books)
