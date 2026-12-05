"""Load scraped JSONL products into the app's SQLite database.

The scraper's JSON-LD output carries fields the original CSV pipeline never
had -- colour, product category and stock availability -- so the `product`
table gains columns rather than discarding them. `sql.py`'s schema prompt is
kept in step with this table.

`discount` is retained for compatibility with the original catalogue but is
NULL for scraped rows: JSON-LD exposes the selling price only, with no list
price to derive a discount from.

Safe to re-run: the table is replaced, and duplicate SKUs are collapsed.

Usage:
    python jsonl_to_sqlite.py
    python jsonl_to_sqlite.py --min-ratings 5
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "products_raw.jsonl"
DB = HERE.parent / "app" / "db.sqlite"

# The scrape ran in stages, so raw records carry the search phrase that found
# them. Collapse those into the ten catalogue domains.
#
# All footwear folds into one bucket. It was collected as 14 separate searches
# and totals ~7900 products, so carrying it through unchanged would leave the
# catalogue ~47% shoes even after adding 1000 each of nine other domains --
# the same imbalance in a new shape.
CATEGORY_MAP = {
    "sports shoes for women": "footwear", "sports shoes for men": "footwear",
    "running shoes for men": "footwear", "casual shoes for men": "footwear",
    "casual shoes for women": "footwear", "sneakers for men": "footwear",
    "sneakers for women": "footwear", "formal shoes for men": "footwear",
    "sandals for women": "footwear", "sandals for men": "footwear",
    "kids shoes": "footwear", "boots for women": "footwear",
    "heels for women": "footwear", "flip flops": "footwear",
    "men's t-shirts": "t-shirts",
    "handbags for women": "bags", "backpacks": "bags",
    "smart watches": "watches",
    "bedsheets": "home", "wall clocks": "home",
    "cookware set": "kitchen",
    "women's kurta": "clothing", "men's jeans": "clothing",
    "women's dresses": "clothing",
}

# Cap per domain so no single category dominates. Products are ranked by review
# volume first, so the ones that survive the cut are the ones with enough
# ratings to be worth recommending.
PER_CATEGORY_CAP = 1000

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS product (
    product_link  TEXT,
    title         TEXT,
    brand         TEXT,
    price         INTEGER,
    discount      REAL,
    avg_rating    REAL,
    total_ratings INTEGER,
    color         TEXT,
    category      TEXT,
    in_stock      INTEGER,
    image         TEXT,
    sku           TEXT
);
"""

INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_product_brand ON product(LOWER(brand))",
    "CREATE INDEX IF NOT EXISTS idx_product_price ON product(price)",
    "CREATE INDEX IF NOT EXISTS idx_product_rating ON product(avg_rating)",
]


def to_row(rec: dict) -> tuple | None:
    title, price = rec.get("title"), rec.get("price")
    if not title or price in (None, ""):
        return None
    try:
        price = int(float(price))
    except (TypeError, ValueError):
        return None

    images = rec.get("images") or []
    availability = (rec.get("availability") or "").lower()

    raw_category = rec.get("search_category") or rec.get("product_category") or ""
    category = CATEGORY_MAP.get(raw_category, raw_category)

    return (
        rec.get("product_link"),
        title,
        rec.get("brand"),
        price,
        None,                                   # discount: not in JSON-LD
        float(rec["avg_rating"]) if rec.get("avg_rating") else None,
        int(rec["total_ratings"]) if rec.get("total_ratings") else None,
        rec.get("color"),
        category,
        1 if "instock" in availability.replace("/", "").replace("-", "") else 0,
        images[0] if images else None,
        rec.get("sku"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--db", type=Path, default=DB)
    parser.add_argument("--min-ratings", type=int, default=0,
                        help="drop products with fewer ratings than this")
    parser.add_argument("--cap", type=int, default=PER_CATEGORY_CAP,
                        help=f"max products per category (default {PER_CATEGORY_CAP}; "
                             "0 disables balancing)")
    args = parser.parse_args()

    if not args.raw.exists():
        raise SystemExit(f"No scraped data at {args.raw}")

    seen: set[str] = set()
    rows, skipped, duplicates = [], 0, 0

    with args.raw.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            key = rec.get("sku") or rec.get("product_link")
            if not key or key in seen:
                duplicates += 1
                continue

            if args.min_ratings and (rec.get("total_ratings") or 0) < args.min_ratings:
                skipped += 1
                continue

            row = to_row(rec)
            if row is None:
                skipped += 1
                continue

            seen.add(key)
            rows.append(row)

    if not rows:
        raise SystemExit("Nothing loadable found.")

    # Balance the domains. Rank by rating volume so the survivors are the
    # products with enough reviews to be worth surfacing.
    if args.cap:
        by_category: dict[str, list[tuple]] = {}
        for row in rows:
            by_category.setdefault(row[8], []).append(row)
        balanced, trimmed = [], 0
        for category, items in sorted(by_category.items()):
            items.sort(key=lambda r: (r[6] or 0, r[5] or 0), reverse=True)
            if len(items) > args.cap:
                trimmed += len(items) - args.cap
            balanced.extend(items[:args.cap])
        if trimmed:
            print(f"  capped at {args.cap}/category, trimming {trimmed} products")
        rows = balanced

    with sqlite3.connect(args.db) as conn:
        conn.execute("DROP TABLE IF EXISTS product")
        conn.execute(CREATE_TABLE)
        conn.executemany(
            f"INSERT INTO product VALUES ({','.join('?' * 12)})", rows)
        for statement in INDEXES:
            conn.execute(statement)
        total = conn.execute("SELECT COUNT(*) FROM product").fetchone()[0]

    print(f"loaded {total} products into {args.db}")
    print(f"  collapsed {duplicates} duplicate SKUs, skipped {skipped} unusable rows")


if __name__ == "__main__":
    main()
