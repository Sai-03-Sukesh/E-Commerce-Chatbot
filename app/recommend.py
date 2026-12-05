"""Recommendation agent.

Handles open-ended "what should I buy for X" queries. Distinct from the `sql`
route, which answers explicit filter/lookup questions: here the user states a
*need* (gym, trekking, flat feet, a wedding) rather than a filter, so the
model has to translate that need into catalogue criteria first.

Two LLM calls: one to turn the stated need into SQL, one to present the results
as advice rather than a bare list.
"""

import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from groq import APIStatusError, Groq

import result_context
from sql import extract_sql, run_query

load_dotenv()

client = Groq()
MODEL = os.environ['GROQ_MODEL']
db_path = Path(__file__).parent / "db.sqlite"

MAX_CANDIDATES = 8

CRITERIA_PROMPT = """You turn a shopper's stated need into a SQL query over a footwear catalogue.

<schema>
table: product
fields:
  product_link - string
  title - string (product name)
  brand - string
  price - integer (Indian Rupees)
  discount - float (mostly NULL -- ignore it entirely)
  avg_rating - float (0-5, may be NULL)
  total_ratings - integer
  color - string
  category - string (one of exactly these ten values, nothing else:
      'footwear', 't-shirts', 'smartphones', 'laptops', 'headphones',
      'watches', 'bags', 'sunglasses', 'home', 'kitchen')
  in_stock - integer (1 in stock, 0 not)
</schema>

The shopper describes a need, not a filter. Translate it:
- map the need to the closest `category` values. A wedding, the gym or the
  beach all mean 'footwear'; studying or work might mean 'laptops' or 'bags';
  a gift could span several. Pick more than one category when they genuinely
  fit, and never invent a category name outside the ten above.
- within a category, match the specific product words against `title` -- the
  finer distinction ("sandals", "earbuds", "pressure cooker") only exists
  there, since the category is broad
- a budget maps to a price ceiling; if none is given, do not invent one
- always require in_stock = 1
- ALWAYS require total_ratings >= 20, whether or not the shopper asked for
  something "good". A 5.0 backed by five reviewers is not a recommendation, and
  sorting by rating alone puts exactly those products on top.
- if the shopper does ask for something good or reliable, raise the bar to
  avg_rating >= 4.0 AND total_ratings >= 100
- always ORDER BY avg_rating DESC and LIMIT {limit}

Match text case-insensitively with LIKE and %, never ILIKE.
Return SELECT * so every field is available.

You must always return a query. If the need is vague, choose the most plausible
categories rather than returning nothing.

Return only the SQL, wrapped in <SQL></SQL> tags."""

ADVICE_PROMPT = """You are a helpful footwear shop assistant making a recommendation.

You are given the shopper's need and a shortlist of matching products from the
catalogue. Recommend from the shortlist only -- never invent products.

Open with one short sentence explaining what you looked for and why. Then list
the products, best first, one per line, in exactly this markdown format:

1. [Product title](product_link) - Rs. price, Rating: X.X (N ratings)

Never print a discount. That field is NULL in this catalogue, so quoting it
renders as "0% off" or "None" and is simply wrong.

Use markdown link syntax only. Never emit raw HTML such as <a href>, and never
wrap the URL in angle brackets -- the answer is rendered as markdown.

Keep it to at most 5 products. If the shortlist is weak or thin, say so plainly
rather than overselling it. Do not mention SQL, databases or queries."""


def recommend(query: str) -> str:
    criteria = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": CRITERIA_PROMPT.format(limit=MAX_CANDIDATES)},
            {"role": "user", "content": query},
        ],
        temperature=0.2,
        max_completion_tokens=600,
    ).choices[0].message.content

    sql_text = extract_sql(criteria)
    if sql_text is None:
        return "I couldn't work out what to look for. Could you say a bit more about what you need the shoes for?"

    rows = run_query(sql_text)
    if rows is None:
        return "Sorry, I had trouble searching the catalogue for that."
    if rows.empty:
        return ("I couldn't find anything in the catalogue matching that. "
                "Try relaxing the budget, or tell me the activity you need them for.")

    result_context.set_rows(rows.to_dict(orient="records"))

    try:
        answer = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": ADVICE_PROMPT},
                {"role": "user", "content":
                    f"NEED: {query}\n\nSHORTLIST: {rows.to_dict(orient='records')}"},
            ],
            temperature=0.4,
        ).choices[0].message.content
    except APIStatusError as err:
        if err.status_code == 413:
            return "That search matched too much to summarise. Could you narrow it down a little?"
        raise

    return answer


if __name__ == "__main__":
    for q in ["what should I buy for gym under 2000", "suggest shoes for daily walking"]:
        print(f"\nQ: {q}\nA: {recommend(q)}")
