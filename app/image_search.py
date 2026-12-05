"""Visual product search.

Finds catalogue products that look like an uploaded photo, using CLIP.
Embeddings are built by build_vectors.py; this module only queries them.

Measured on this catalogue (7,902 products, 14 categories):

  image -> image   Self-match is exact: querying with a product's own photo
                   returns that product at distance 0.000. Of the next five
                   neighbours, 70% are the same *type* of footwear (athletic,
                   formal, heels, open-toe, boots, kids).

  text  -> image   Only ~40% of results land in the right category, and
                   CLIP's usual "a photo of {}" prompt template made it worse,
                   not better. Product shots here are near-identical white
                   background studio images, so the visual signal separating
                   "heels" from "sneakers" is weaker than the text encoder
                   needs.

So `search_by_text` is kept for exploratory use but is NOT the right path for
a typed query -- the `sql` route answers those far better, because it filters
on the real `category` column instead of guessing from pixels. main.py routes
accordingly: uploads come here, text goes to SQL.
"""

import re
from functools import lru_cache
from pathlib import Path

import chromadb

CHROMA_DIR = Path(__file__).parent / ".chroma"
COLLECTION = "images"
N_RESULTS = 5


@lru_cache(maxsize=1)
def _model():
    # Imported lazily and cached: loading CLIP takes a few seconds and most
    # chat turns never touch image search.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("clip-ViT-B-32")


def _collection():
    store = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return store.get_collection(name=COLLECTION)


def available() -> int:
    """How many products have image embeddings. 0 means search is unavailable."""
    try:
        return _collection().count()
    except Exception:
        return 0


def _dedup_key(meta: dict) -> str:
    """Collapse listings that would render as the same result.

    Flipkart lists one product under several `pid`s (sizes, colours) sharing a
    single photo, so an unfiltered nearest-neighbour search returns the same
    item repeatedly and burns most of the result slots on it.

    The photo URL is the key rather than the `itm...` path segment: `itm` looks
    like a product id but is not one -- 362 of them cover two genuinely
    different products -- so deduplicating on it would silently drop a distinct
    result. Identical photo means visually identical, which is exactly what
    makes a second row redundant on a visual result page.
    """
    return meta.get("image") or meta.get("link") or ""


def _search(vector, n: int):
    col = _collection()
    # Over-fetch, because collapsing variants can remove most of a small result
    # set -- one product with six listed sizes would otherwise fill the page.
    raw = col.query(query_embeddings=[vector.tolist()],
                    n_results=min(n * 6, col.count()))

    hits, seen = [], set()
    for meta, dist in zip(raw["metadatas"][0], raw["distances"][0]):
        key = _dedup_key(meta)
        if key in seen:
            continue
        seen.add(key)
        hits.append({**meta, "distance": dist})
        if len(hits) >= n:
            break
    return hits


def search_by_image(image, n: int = N_RESULTS):
    """`image` is a PIL Image."""
    return _search(_model().encode(image), n)


def search_by_text(text: str, n: int = N_RESULTS):
    return _search(_model().encode(text), n)


def format_hits(hits) -> str:
    if not hits:
        return "I couldn't find anything similar in the catalogue."
    lines = ["Here's what looks closest in our catalogue:", ""]
    for i, h in enumerate(hits, 1):
        price = f"Rs. {int(h['price'])}" if h.get("price") else "price unavailable"
        rating = f"Rating: {h['rating']}" if h.get("rating") else "unrated"
        lines.append(f"{i}. [{h.get('title', 'Product')}]({h.get('link', '')}) - {price}, {rating}")
    return "\n".join(lines)


if __name__ == "__main__":
    print("indexed images:", available())
    for q in ["white chunky sneakers", "black formal leather shoe"]:
        print(f"\nTEXT QUERY: {q}")
        print(format_hits(search_by_text(q, 3)))
