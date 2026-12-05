"""Extract the products an agent mentioned, so the UI can show their photos.

Every product row carries an image URL, but the agents answer in markdown text,
so those photos never reached the user -- a shopping assistant listing products
with no pictures. Rather than making each agent return structured data (three
prompt rewrites, three chances to drift), this reads the product links back out
of the finished answer and looks them up.

Works for any agent whose answer contains catalogue links: sql, recommend and
compare all qualify.
"""

import re
import sqlite3
from pathlib import Path

DB = Path(__file__).parent / "db.sqlite"

# `pid` is the listing identity: it is unique across all 8,765 catalogue rows.
#
# An earlier version keyed on the `itm...` path segment, which looked like a
# product id but is not one -- 362 of them map to two genuinely different
# products (a messenger bag and a hand-held bag share one). Matching on it with
# a LIKE fragment therefore attached the wrong photo, price and rating to a
# card, contradicting the text right above it.
_PID = re.compile(r"[?&]pid=([A-Za-z0-9]+)")

MAX_CARDS = 5


def extract_products(answer: str, limit: int = MAX_CARDS) -> list[dict]:
    """Products referenced in `answer`, in the order the agent listed them."""
    ids: list[str] = []
    for match in _PID.finditer(answer or ""):
        pid = match.group(1)
        if pid not in ids:
            ids.append(pid)
    if not ids:
        return []

    try:
        conn = sqlite3.connect(DB)
    except sqlite3.Error:
        return []

    found: dict[str, dict] = {}
    try:
        # One query rather than N. Still a LIKE because pid sits mid-URL, but
        # anchored on "pid=" so it cannot match a different listing.
        placeholders = " OR ".join("product_link LIKE ?" for _ in ids)
        rows = conn.execute(
            f"SELECT product_link, title, price, avg_rating, image FROM product "
            f"WHERE ({placeholders}) AND image IS NOT NULL",
            [f"%pid={i}%" for i in ids],
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()

    for link, title, price, rating, image in rows:
        match = _PID.search(link or "")
        key = match.group(1) if match else link
        if key not in found:
            found[key] = {
                "link": link, "title": title, "price": price,
                "rating": rating, "image": image,
            }

    ordered = [found[i] for i in ids if i in found]
    return ordered[:limit]


def from_rows(rows, answer: str = "", limit: int = MAX_CARDS) -> list[dict]:
    """Cards for the products an answer presented, described by real DB rows.

    Each half of this does the job it is actually reliable at. The rows decide
    *what* a card says -- title, price, rating, photo -- because they came
    straight from the query and cannot drift. The answer decides *which* rows
    become cards, because an agent commonly queries more rows than it chooses
    to show: without this filter a request for three laptops rendered five
    cards, two of them for products the text never mentioned.

    If the answer cites nothing recognisable, every row is shown rather than
    none -- a silent empty strip would be worse than a slightly loose one.
    """
    cited = {m.group(1) for m in _PID.finditer(answer or "")}

    cards, seen = [], set()
    for row in rows or []:
        image = row.get("image")
        if not image:
            continue
        link = row.get("product_link") or ""
        match = _PID.search(link)
        pid = match.group(1) if match else link
        if cited and pid not in cited:
            continue
        if pid in seen:            # same listing queried twice
            continue
        seen.add(pid)
        cards.append({
            "link": link, "title": row.get("title"),
            "price": row.get("price"), "rating": row.get("avg_rating"),
            "image": image,
        })
        if len(cards) >= limit:
            break
    return cards


def caption(product: dict) -> str:
    bits = []
    if product.get("price"):
        bits.append(f"Rs. {int(product['price'])}")
    if product.get("rating"):
        bits.append(f"{product['rating']}★")
    title = (product.get("title") or "")[:38]
    return f"{title}\n{' · '.join(bits)}" if bits else title


if __name__ == "__main__":
    sample = (
        "1. [Some Shoe](https://www.flipkart.com/x/p/itm7386dbf2a5352?pid=SHOGNAZZMCMR2H8Q) "
        "- Rs. 5249, Rating: 5.0"
    )
    for p in extract_products(sample):
        print(p["title"][:50], "|", p["image"][:60])
