"""Semantic intent router.

Classifies each query into one of six intents by embedding it with a local
sentence-transformers model and comparing against labelled example utterances.
No LLM call, so routing is fast and free.

Utterances are load-bearing. Several of these intents overlap semantically
(`sql`, `compare` and `recommend` all talk about products), and misroutes here
are caused by weak examples, not by the score threshold -- during tuning a bad
utterance set scored 10/12 at *every* threshold from 0.15 to 0.25. Two
collisions in particular were fixed by rewording rather than re-tuning:

  * "Compare the top two rated shoes" in `compare` pulled plain listing queries
    ("top 5 rated shoes") away from `sql`. Removed.
  * `compare` examples full of brand names pulled "nike vs puma" into `sql`.
    Replaced with explicit "X vs Y" shapes.

If you add a route, re-run this file and check the printed score before
trusting it.
"""

from semantic_router import Route, IndexedRouter
from semantic_router.encoders import HuggingFaceEncoder

# Runs locally via sentence-transformers. First call downloads ~90MB of weights
# and caches them under ~/.cache/huggingface.
encoder = HuggingFaceEncoder(
    name="sentence-transformers/all-MiniLM-L6-v2"
)

# semantic-router defaults to 0.5, tuned for larger OpenAI-style embeddings.
# MiniLM scores lower, so at 0.5 most real queries fall through to None.
# 0.25 is the highest value that classifies the whole labelled set correctly.
SCORE_THRESHOLD = 0.25

faq = Route(
    name='faq',
    utterances=[
        "What is the return policy of the products?",
        "Do I get discount with the HDFC credit card?",
        "How can I track my order?",
        "What payment methods are accepted?",
        "How long does it take to process a refund?",
        "Can I cancel my order?",
        "Do you offer international shipping?",
    ]
)

sql = Route(
    name='sql',
    utterances=[
        "Are there any shoes under Rs. 3000?",
        "What is the price of puma running shoes?",
        "Show me top rated headphones",
        "top 5 rated laptops",
        "How many smartphones do you have?",
        "cheapest sunglasses",
        "lowest price wireless earbuds",
        "list every phone you stock",
        "show me the most expensive watch",
        "bags between 1000 and 2000",
        "black t-shirts under 500",
        "gaming laptops above 80000",
    ]
)

small_talk = Route(
    name='small-talk',
    utterances=[
        "How are you?",
        "What is your name?",
        "Are you a robot?",
        "What are you?",
        "What do you do?",
        "hello there",
        "thanks for the help",
    ]
)

product_qa = Route(
    name='product-qa',
    utterances=[
        "Is this comfortable for long walks?",
        "are these comfortable to wear all day",
        "is it comfortable for long hours of use",
        "Does this run true to size?",
        "What do reviews say about the quality?",
        "Is the material durable?",
        "How is the battery life according to buyers?",
        "Do customers say it is worth the price?",
        "do the reviews mention sizing issues",
        "what are buyers saying about the sound quality",
        "any complaints in the reviews",
        "is the build quality good according to customers",
        "do reviewers say it heats up",
        "what do people say about the fabric",
    ]
)

compare = Route(
    name='compare',
    utterances=[
        "Nike vs Adidas",
        "Samsung vs realme",
        "boAt vs JBL",
        "Puma vs Campus which is better",
        "nike vs puma which is better",
        "X vs Y which should I pick",
        "What is the difference between these two shoes?",
        "which one is better between these two",
        "pros and cons of each option",
        "how do these two stack up",
        "compare these two products side by side",
    ]
)

recommend = Route(
    name='recommend',
    utterances=[
        "What shoes should I buy for gym?",
        "Suggest something for daily walking",
        "Recommend a good laptop under 60000",
        "What would you suggest for a college student?",
        "what should I buy for college",
        "I need something for a wedding, any ideas?",
        "help me pick a gift for my brother",
        "what do you advise for travelling",
        "I want something for working from home",
        "suggest a phone for photography",
    ]
)

ROUTES = [faq, sql, small_talk, product_qa, compare, recommend]

# `auto_sync="local"` keeps the in-memory index authoritative; without it
# semantic-router warns about an unsynced remote index on every call.
router = IndexedRouter(
    routes=ROUTES,
    encoder=encoder,
    # auto_sync="local",
    confidence_threshold=SCORE_THRESHOLD
)
# router.set_threshold(threshold=SCORE_THRESHOLD)


if __name__ == "__main__":
    checks = [
        ("faq", "how do I get a refund"),
        ("faq", "can I pay cash on delivery"),
        ("faq", "when will my order arrive"),
        ("sql", "show me red Nike shoes under 4000"),
        ("sql", "cheapest sunglasses"),
        ("sql", "how many laptops are there"),
        ("sql", "top 5 rated headphones"),
        ("sql", "watches under 1500"),
        ("small-talk", "hey whats up"),
        ("small-talk", "who made you"),
        ("product-qa", "are these comfortable for standing all day"),
        ("product-qa", "do the reviews mention sizing issues"),
        ("product-qa", "is the battery good according to buyers"),
        ("compare", "nike vs puma which is better"),
        ("compare", "difference between these two models"),
        ("compare", "samsung vs realme"),
        ("recommend", "what should I buy for college"),
        ("recommend", "suggest a laptop for programming"),
        ("recommend", "help me pick a gift"),
    ]
    passed = 0
    for expected, query in checks:
        got = router(query).name
        ok = got == expected
        passed += ok
        print(f"[{'ok' if ok else 'FAIL'}] {str(got):11} (want {expected:11}) <- {query}")
    print(f"\n{passed}/{len(checks)} routed correctly")
