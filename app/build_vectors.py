"""Build the review and image vector stores from scraped product data.

Reads `web-scrapping/products_raw.jsonl` and populates two persistent Chroma
collections under `app/.chroma`:

  reviews  -- customer review text, backing the `product-qa` route
  images   -- CLIP embeddings of product photos, backing image search

Both are incremental. Re-run it while the scraper is still going and it only
processes records that are not already stored, so the stores grow with the
catalogue instead of needing a rebuild.

Usage:
    python build_vectors.py                # both stores, everything available
    python build_vectors.py --skip-images  # reviews only (no downloads)
    python build_vectors.py --limit 500    # cap records, useful for testing
"""

from __future__ import annotations

import argparse
import io
import json
import sqlite3
import urllib.request
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "web-scrapping" / "products_raw.jsonl"
CHROMA_DIR = HERE / ".chroma"

REVIEWS = "reviews"
IMAGES = "images"

# Flipkart serves the same asset at several sizes; the 312px variant is ~10x
# smaller than the 1500px original and CLIP downscales to 224 anyway.
THUMB = "/312/312/"
ORIGINAL = "/1500/1500/"

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"}


def db_products() -> set[str] | None:
    """Product links present in the catalogue database.

    The loader caps each category at 1000 to keep the ten domains balanced, so
    the raw scrape holds far more products than the catalogue does. Indexing
    everything would let visual search surface products the database cannot
    look up -- no price, no title, no card. Restricting the index to what the
    database actually holds keeps the two in step.
    """
    db = HERE / "db.sqlite"
    if not db.exists():
        return None
    try:
        conn = sqlite3.connect(db)
        links = {row[0] for row in conn.execute(
            "SELECT product_link FROM product WHERE product_link IS NOT NULL")}
        conn.close()
        return links or None
    except sqlite3.Error:
        return None


def load_records(limit: int | None) -> list[dict]:
    """Load scraped products, deduplicated by SKU and filtered to the catalogue.

    The scraper dedupes product *links*, but the same product is reachable from
    several search categories under different URL parameters, so it can be
    scraped more than once. Both stores key on SKU, so duplicates have to be
    collapsed here or the Chroma insert fails on duplicate IDs.
    """
    if not RAW.exists():
        raise SystemExit(f"No scraped data at {RAW} -- run the scraper first.")

    in_catalogue = db_products()

    by_sku: dict[str, dict] = {}
    duplicates = skipped = 0
    with RAW.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = rec.get("sku") or rec.get("product_link")
            if not key:
                continue
            if in_catalogue is not None and rec.get("product_link") not in in_catalogue:
                skipped += 1
                continue
            if key in by_sku:
                duplicates += 1
                continue
            by_sku[key] = rec

    if duplicates:
        print(f"  (collapsed {duplicates} duplicate SKUs)")
    if skipped:
        print(f"  (skipped {skipped} products not in the catalogue database)")
    out = list(by_sku.values())
    return out[:limit] if limit else out


def client() -> chromadb.ClientAPI:
    CHROMA_DIR.mkdir(exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def existing_ids(collection) -> set[str]:
    if collection.count() == 0:
        return set()
    return set(collection.get(include=[])["ids"])


# --------------------------------------------------------------------------
# Reviews -> text embeddings
# --------------------------------------------------------------------------
def build_reviews(records: list[dict], chroma) -> None:
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    col = chroma.get_or_create_collection(name=REVIEWS, embedding_function=ef)
    have = existing_ids(col)

    docs, metas, ids = [], [], []
    for rec in records:
        sku = rec.get("sku") or rec.get("product_link")
        for i, review in enumerate(rec.get("reviews") or []):
            rid = f"{sku}_r{i}"
            if rid in have or not review.get("body"):
                continue
            docs.append(review["body"])
            metas.append({
                "product": rec.get("title") or "",
                "brand": rec.get("brand") or "",
                "link": rec.get("product_link") or "",
                "rating": float(review.get("rating") or 0),
                "review_title": review.get("title") or "",
            })
            ids.append(rid)

    if not docs:
        print(f"reviews: nothing new (collection holds {col.count()})")
        return

    for start in range(0, len(docs), 500):
        stop = start + 500
        col.add(documents=docs[start:stop], metadatas=metas[start:stop], ids=ids[start:stop])
        print(f"  reviews {min(stop, len(docs))}/{len(docs)}", flush=True)
    print(f"reviews: +{len(docs)} (collection holds {col.count()})")


# --------------------------------------------------------------------------
# Images -> CLIP embeddings
# --------------------------------------------------------------------------
def build_images(records: list[dict], chroma) -> None:
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("clip-ViT-B-32")
    # No embedding_function: CLIP vectors are supplied directly, because the
    # query side embeds an uploaded image rather than text.
    col = chroma.get_or_create_collection(name=IMAGES)
    have = existing_ids(col)

    pending = []
    for rec in records:
        sku = rec.get("sku") or rec.get("product_link")
        urls = rec.get("images") or []
        if not urls or sku in have:
            continue
        pending.append((sku, urls[0].replace(ORIGINAL, THUMB), rec))

    if not pending:
        print(f"images: nothing new (collection holds {col.count()})")
        return

    batch_imgs, batch_meta, batch_ids = [], [], []
    added = failed = 0

    def flush():
        nonlocal added
        if not batch_imgs:
            return
        vectors = model.encode(batch_imgs, batch_size=32, show_progress_bar=False)
        col.add(embeddings=[v.tolist() for v in vectors],
                metadatas=batch_meta, ids=batch_ids)
        added += len(batch_ids)
        print(f"  images {added}/{len(pending)} (failed {failed})", flush=True)
        batch_imgs.clear(); batch_meta.clear(); batch_ids.clear()

    for sku, url, rec in pending:
        try:
            raw = urllib.request.urlopen(
                urllib.request.Request(url, headers=UA), timeout=20).read()
            batch_imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        except Exception:
            failed += 1
            continue
        batch_meta.append({
            "title": rec.get("title") or "",
            "brand": rec.get("brand") or "",
            "price": float(rec.get("price") or 0),
            "rating": float(rec.get("avg_rating") or 0),
            "link": rec.get("product_link") or "",
            "image": url,
        })
        batch_ids.append(sku)
        if len(batch_imgs) >= 64:
            flush()
    flush()
    print(f"images: +{added}, {failed} failed (collection holds {col.count()})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-images", action="store_true")
    parser.add_argument("--skip-reviews", action="store_true")
    args = parser.parse_args()

    records = load_records(args.limit)
    print(f"loaded {len(records)} scraped products from {RAW.name}")
    chroma = client()

    if not args.skip_reviews:
        build_reviews(records, chroma)
    if not args.skip_images:
        build_images(records, chroma)


if __name__ == "__main__":
    main()
