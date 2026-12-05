"""Product Q&A agent, grounded in customer reviews.

Answers subjective questions about products -- comfort, fit, durability, grip --
from what buyers actually wrote, rather than from the catalogue's structured
fields.

Deliberately separate from the `faq` route. Policy questions ("what is the
refund window") must be answered from the authoritative hand-written FAQ set;
if reviews shared that store, a stranger's opinion could end up answering a
refund question. Two stores, two routes, no crossover.
"""

import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from groq import APIStatusError, Groq

load_dotenv()

CHROMA_DIR = Path(__file__).parent / ".chroma"
COLLECTION = "reviews"
N_RESULTS = 8

client = Groq()
MODEL = os.environ['GROQ_MODEL']

_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

ANSWER_PROMPT = """You answer shopper questions about footwear using real customer reviews.

You are given review excerpts. Base your answer only on them.

- Summarise what buyers actually report. Quote or paraphrase specifics.
- Where reviews disagree, say so -- "most buyers found X, though some mentioned Y"
  is more useful than a false consensus.
- Mention roughly how many reviews support the point when it matters.
- If the reviews do not address the question, say plainly that buyers haven't
  covered it, and do not guess.
- Never invent reviews, products or ratings.

Keep it under 120 words, conversational, markdown only."""


def _collection():
    store = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return store.get_collection(name=COLLECTION, embedding_function=_ef)


def get_relevant_reviews(query: str, n: int = N_RESULTS):
    try:
        col = _collection()
    except Exception:
        return None
    if col.count() == 0:
        return None
    return col.query(query_texts=[query], n_results=min(n, col.count()))


def product_qa_chain(query: str) -> str:
    result = get_relevant_reviews(query)
    if result is None:
        return ("I don't have customer reviews loaded yet. Run "
                "`python app/build_vectors.py` once the scraper has collected data.")

    docs = result["documents"][0]
    metas = result["metadatas"][0]
    if not docs:
        return "I couldn't find any customer reviews touching on that."

    excerpts = "\n".join(
        f"- ({m.get('rating')}/5 on {m.get('product', 'unknown')[:60]}) {d}"
        for d, m in zip(docs, metas)
    )

    try:
        return client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": ANSWER_PROMPT},
                {"role": "user", "content": f"QUESTION: {query}\n\nREVIEWS:\n{excerpts}"},
            ],
            temperature=0.3,
        ).choices[0].message.content
    except APIStatusError as err:
        if err.status_code == 413:
            return "There were too many reviews to read at once. Try asking something more specific."
        raise


if __name__ == "__main__":
    for q in ["are these comfortable for long walks",
              "do buyers mention sizing problems",
              "is the quality good for the price"]:
        print(f"\nQ: {q}\nA: {product_qa_chain(q)}")
