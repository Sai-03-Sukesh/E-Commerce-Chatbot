"""Generate the store policy FAQ dataset.

Policy FAQs cannot be scraped -- they describe this store's own policies, so
they have to be authored. This expands the original 10 hand-written entries to
roughly 150 by generating question/answer pairs across the policy areas a real
Indian e-commerce store actually covers.

Deliberately not 1000 entries. A real store has on the order of 150 distinct
policy questions; padding beyond that produces reworded duplicates, and near
identical vectors compete in retrieval so the top-2 hits end up saying the same
thing. Volume belongs in the product Q&A store (build_product_qa.py), which
scales per-product.

Existing entries are preserved verbatim and deduplicated against.

Usage:
    python generate_faqs.py --per-topic 10
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from groq import APIStatusError, Groq

HERE = Path(__file__).resolve().parent
FAQ_CSV = HERE.parent / "app" / "resources" / "faq_data.csv"

load_dotenv(HERE.parent / "app" / ".env")
client = Groq()
MODEL = os.environ["GROQ_MODEL"]

TOPICS = [
    "returns and the return window",
    "refunds, refund timelines and refund methods",
    "order cancellation and modifying a placed order",
    "exchanges and size replacement",
    "delivery timelines, shipping charges and tracking",
    "cash on delivery and payment methods",
    "card, UPI, netbanking and wallet payments",
    "EMI, pay later and no-cost EMI",
    "discounts, coupons, promo codes and bank offers",
    "damaged, defective or wrong items received",
    "product warranty and manufacturer guarantee",
    "account creation, login and profile management",
    "GST invoices and billing documents",
    "sizing guidance, fit and size charts for footwear",
    "customer support contact channels and working hours",
]

PROMPT = """You write the FAQ section for an Indian online footwear and fashion store.

Generate exactly {n} question and answer pairs about: {topic}

Rules:
- Questions must be phrased the way a real customer types them, and should vary
  in phrasing and length. Do not number them.
- Answers must be specific and self-contained: state concrete windows, timelines
  and conditions (for example "within 30 days of delivery", "5 to 7 business
  days"). Never say "please refer to our policy" or "contact support" as the
  whole answer.
- Answers must be 1 to 3 sentences.
- Use Indian context: prices in rupees, UPI, COD, GST invoices.
- Stay internally consistent with these established facts:
    * returns accepted within 30 days of delivery
    * refunds processed in 5 to 7 business days
    * damaged items must be reported within 48 hours
    * accepted payments: credit/debit cards, netbanking, UPI, cash on delivery
    * there is an HDFC credit card discount offer
    * international shipping IS offered, to select countries

These facts come from the existing hand-written FAQ rows, which are
authoritative. Never contradict them.

Return ONLY a JSON array, no prose or markdown fence:
[{{"question": "...", "answer": "..."}}]
"""


def generate_topic(topic: str, n: int) -> list[dict]:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT.format(topic=topic, n=n)}],
        temperature=0.7,
    )
    text = resp.choices[0].message.content.strip()
    # Models sometimes wrap JSON in a markdown fence despite instructions.
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        rows = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [
        {"question": r["question"].strip(), "answer": r["answer"].strip()}
        for r in rows
        if isinstance(r, dict) and r.get("question") and r.get("answer")
    ]


def normalise(q: str) -> str:
    """Loose key for dedup -- catches punctuation and casing variants."""
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-topic", type=int, default=10)
    parser.add_argument("--out", type=Path, default=FAQ_CSV)
    args = parser.parse_args()

    existing = pd.read_csv(FAQ_CSV) if FAQ_CSV.exists() else pd.DataFrame(
        columns=["question", "answer"])
    rows = existing.to_dict("records")
    seen = {normalise(r["question"]) for r in rows}
    print(f"starting from {len(rows)} existing FAQs")

    for topic in TOPICS:
        try:
            generated = generate_topic(topic, args.per_topic)
        except APIStatusError as err:
            print(f"  [{topic[:40]}] API error {err.status_code}, skipping")
            time.sleep(20)
            continue

        added = 0
        for row in generated:
            key = normalise(row["question"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
            added += 1
        print(f"  [{topic[:44]:44}] +{added:2} (total {len(rows)})")
        time.sleep(12)   # stay under the free-tier tokens-per-minute limit

    df = pd.DataFrame(rows)[["question", "answer"]]
    df.to_csv(args.out, index=False)
    print(f"\nwrote {len(df)} FAQs to {args.out}")


if __name__ == "__main__":
    main()
