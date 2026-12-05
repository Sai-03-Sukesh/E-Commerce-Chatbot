"""Product comparison agent.

Handles "X vs Y" queries. Unlike `sql`, which returns a list, this fetches a
representative product per side and contrasts them on price, rating, discount
and review volume.

Comparisons are grounded in catalogue rows only. If a side has no matching
products the agent says so instead of comparing against nothing -- an LLM asked
to compare Nike and a brand the store does not stock will happily invent the
missing half.
"""

import os
import re

from dotenv import load_dotenv
from groq import APIStatusError, Groq

import result_context
from sql import extract_sql, run_query

load_dotenv()

client = Groq()
MODEL = os.environ['GROQ_MODEL']

PER_SIDE = 3

SPLIT_PROMPT = """The user wants to compare two things in a footwear catalogue.

Identify the two sides being compared and return them as JSON:
{"a": "<first side>", "b": "<second side>"}

Sides are usually brands (Nike, Puma, Campus) but may be product types
("running shoes" vs "walking shoes"). Use the shortest phrase that identifies
each side. If you cannot identify two distinct sides, return {"a": null, "b": null}.

Return only the JSON."""

COMPARE_PROMPT = """You compare footwear options for a shopper, using only the catalogue data given.

You receive two sides, each with a few real products. Write a comparison that:
- opens with a one-line verdict naming which side suits which kind of buyer
- then gives a short markdown table comparing typical price, best rating and
  review volume across the two sides. Never include a discount column: that
  field is NULL in this catalogue and reporting it prints "None".
- then names one standout product per side as a markdown link:
  [Title](link) - Rs. price, Rating: X.X

Never invent products, prices or ratings. If one side has no products, say so
plainly and describe only the side that does. Use markdown only, never raw HTML.
Keep the whole reply under 200 words."""


def _fetch_side(term: str):
    """Best-rated products matching a brand or product-type term."""
    like = term.replace("'", "''")
    query = (
        "SELECT * FROM product "
        "WHERE in_stock = 1 AND ("
        f"  LOWER(brand) LIKE '%{like.lower()}%'"
        f"  OR LOWER(title) LIKE '%{like.lower()}%'"
        f"  OR LOWER(category) LIKE '%{like.lower()}%')"
        # Rating alone promotes a 5.0 backed by two reviewers, which makes for a
        # misleading comparison against a brand with thousands of ratings.
        "  AND total_ratings >= 20 "
        "ORDER BY avg_rating DESC, total_ratings DESC "
        f"LIMIT {PER_SIDE}"
    )
    return run_query(query)


# "X vs Y" covers most comparison phrasings and needs no model call. Doing it
# in regex first is faster, free, and avoids a failure mode seen with
# gpt-oss: reasoning tokens consumed a small max_completion_tokens budget and
# the visible content came back as an empty string, so "campus vs sparx"
# silently failed to split.
_VS = re.compile(
    r"^\s*(?:compare\s+)?(.+?)\s+(?:vs\.?|versus|or)\s+(.+?)\s*"
    r"(?:which(?:\s+\w+)*|\?|$)",
    re.IGNORECASE,
)


def _split_sides(query: str):
    match = _VS.match(query)
    if match:
        a, b = match.group(1).strip(" ,?"), match.group(2).strip(" ,?")
        if a and b:
            return a, b

    raw = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SPLIT_PROMPT},
            {"role": "user", "content": query},
        ],
        temperature=0.0,
        max_completion_tokens=800,
    ).choices[0].message.content or ""

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None, None
    import json
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, None
    return data.get("a"), data.get("b")


def compare_chain(query: str) -> str:
    side_a, side_b = _split_sides(query)
    if not side_a or not side_b:
        return ("I couldn't tell what to compare. Try naming both, "
                "for example \"Nike vs Puma\".")

    rows_a = _fetch_side(side_a)
    rows_b = _fetch_side(side_b)

    empty_a = rows_a is None or rows_a.empty
    empty_b = rows_b is None or rows_b.empty
    if empty_a and empty_b:
        return f"I don't stock anything matching \"{side_a}\" or \"{side_b}\"."

    payload = {
        side_a: [] if empty_a else rows_a.to_dict(orient="records"),
        side_b: [] if empty_b else rows_b.to_dict(orient="records"),
    }
    # Top pick from each side, in the order the comparison presents them.
    cards = []
    for frame, empty in ((rows_a, empty_a), (rows_b, empty_b)):
        if not empty:
            cards.extend(frame.head(2).to_dict(orient="records"))
    result_context.set_rows(cards)

    try:
        return client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": COMPARE_PROMPT},
                {"role": "user", "content": f"QUESTION: {query}\n\nCATALOGUE: {payload}"},
            ],
            temperature=0.3,
        ).choices[0].message.content
    except APIStatusError as err:
        if err.status_code == 413:
            return "That comparison pulled in too much data. Try comparing two specific brands."
        raise


if __name__ == "__main__":
    for q in ["Nike vs Puma which is better", "compare Campus and Sparx"]:
        print(f"\nQ: {q}\nA: {compare_chain(q)}\n{'-'*60}")
