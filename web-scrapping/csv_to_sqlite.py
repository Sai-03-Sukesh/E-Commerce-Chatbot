"""Load the scraped product catalogue into the app's SQLite database.

Rebuilds `app/db.sqlite` from a CSV. Safe to re-run: the product table is
replaced, not appended to.
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

# The 903-row catalogue that app/db.sqlite is built from. The scraper writes
# flipkart_product_data.csv, but that is whatever the last scrape run produced
# (currently a 10-row partial), so it is not the default here.
DEFAULT_CSV = REPO_ROOT / "app" / "resources" / "ecommerce_data_final.csv"
DEFAULT_DB = REPO_ROOT / "app" / "db.sqlite"

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS product (
    product_link TEXT,
    title TEXT,
    brand TEXT,
    price INTEGER,
    discount FLOAT,
    avg_rating FLOAT,
    total_ratings INTEGER
);
"""


def load(csv_path: Path, db_path: Path) -> int:
    df = pd.read_csv(csv_path)

    expected = {
        "product_link", "title", "brand", "price",
        "discount", "avg_rating", "total_ratings",
    }
    missing = expected - set(df.columns)
    if missing:
        raise SystemExit(f"{csv_path.name} is missing columns: {sorted(missing)}")

    with sqlite3.connect(db_path) as conn:
        conn.execute(CREATE_TABLE)
        # `replace`, not `append` -- appending made a second run silently
        # duplicate every row in the catalogue.
        df.to_sql("product", conn, if_exists="replace", index=False)
        count = conn.execute("SELECT COUNT(*) FROM product").fetchone()[0]

    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help=f"source CSV (default: {DEFAULT_CSV.name})")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB,
                        help=f"target database (default: {DEFAULT_DB.name})")
    args = parser.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"CSV not found: {args.csv}")

    rows = load(args.csv, args.db)
    print(f"Loaded {rows} products from {args.csv.name} into {args.db}")
