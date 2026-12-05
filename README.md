# 🛍️ E-commerce Chatbot

A multi-agent retrieval chatbot for an e-commerce storefront. It classifies what
the shopper is asking, then answers from the right source — a **vector store**
for policy questions, a **live SQL database** for product search, **customer
reviews** for subjective product questions, or **CLIP image embeddings** for
visual search.

Built on [Groq](https://groq.com) for inference, with ChromaDB, semantic-router
and Streamlit. The chat model is configurable — verified against
`openai/gpt-oss-120b`.

**Catalogue:** 8,765 products · 1,875 brands · **10 balanced domains** · 20,505
customer reviews · 8,765 indexed product images.

| Domain | Products | Price range |
|---|---|---|
| footwear | 1,000 | ₹146 – 4,199 |
| headphones | 926 | ₹170 – 28,900 |
| sunglasses | 893 | ₹101 – 4,761 |
| watches | 883 | ₹134 – 89,900 |
| bags | 868 | ₹96 – 7,999 |
| kitchen | 856 | ₹113 – 6,982 |
| home | 850 | ₹113 – 3,028 |
| t-shirts | 850 | ₹90 – 1,999 |
| smartphones | 824 | ₹4,199 – 219,999 |
| laptops | 815 | ₹14,500 – 499,990 |

<!-- Catalogue search — answers cite real products, with photos pulled from the same
rows the query returned:

![catalogue search](app/resources/product-ss.png)

Recommendation — a stated need translated into catalogue criteria:

![recommendation](app/resources/recommend-ss.png)

Visual search — upload a photo, get the closest-looking products. This upload
of a pair of sunglasses returned five sunglasses across five different brands
from ₹175 to ₹2,199, with the exact product as the top match, out of a
ten-category index:

![visual search](app/resources/visual-search-ss.png) -->

---

## How it works

Every message is classified by a **semantic router** before anything else
happens. Routing embeds the query locally with `all-MiniLM-L6-v2` and compares
it against labelled example utterances — no LLM call, so classification is
instant and free.

![architecture diagram](app/resources/architecture-diagram.png)

| Intent | Example | How it's answered |
|---|---|---|
| **`faq`** | *"How long do I have to return something?"* | Retrieves from ~160 store-policy Q&As in ChromaDB, answers grounded in the retrieved context |
| **`sql`** | *"Show me 3 laptops under 50000"* | LLM writes SQL from the schema → executed against SQLite → results rewritten as prose |
| **`product-qa`** | *"Is the battery good according to buyers?"* | Retrieves real customer reviews, summarises the consensus and flags disagreement |
| **`compare`** | *"Samsung vs realme"* | Fetches top products per side, contrasts price / rating / review volume in a table |
| **`recommend`** | *"What should I buy for college?"* | Translates a stated *need* into catalogue criteria, then presents a shortlist as advice — and can span domains, answering with a laptop *and* earbuds |
| **`small-talk`** | *"Hey there"* | Answered directly by the LLM, no retrieval |
| *unmatched* | — | Fallback listing what the bot can actually do |

Plus **visual search**: upload a shoe photo in the sidebar and CLIP finds the
closest-looking catalogue products across all 7,902 indexed images.

Measured quality:

| | Result |
|---|---|
| Self-match (query with a product's own photo) | exact, distance **0.000** |
| Next 5 neighbours, same footwear *type* | **70%** |
| Text → image via CLIP | **~40%** — weak |

CLIP shares one embedding space for images and text, so text queries are
*possible* — but on this catalogue they are not good. Product shots are
near-identical white-background studio images, so the visual signal separating
"heels" from "sneakers" is weaker than the text encoder needs, and the standard
`"a photo of {}"` prompt template made accuracy **worse** (10/30 vs 12/30).
Typed queries therefore go to the `sql` route, which filters on the real
`category` column instead of guessing from pixels.

Results are deduplicated by product ID: Flipkart lists one shoe under several
variant `pid`s with identical photos, so an unfiltered nearest-neighbour search
returned the same product 2–3 times in a 5-result page.

### Why FAQ and product-QA are separate stores

Policy answers must come from the authoritative hand-written FAQ set. Reviews
are opinions — if they shared a vector store, a stranger's review could end up
answering *"what is the refund window?"*. Two stores, two routes, no crossover.

### Routing thresholds, and why utterances matter more

`semantic-router` defaults to a `score_threshold` of **0.5**, tuned for large
OpenAI-style embeddings. MiniLM scores lower, so at 0.5 most genuine queries
fall through to nothing.

| Threshold | Correct (3-route set) |
|---|---|
| 0.50 (library default) | 3 / 9 |
| 0.40 | 7 / 9 |
| **0.25 (used here)** | **9 / 9** |

But once six overlapping routes exist, the threshold stops being the lever.
An early six-route utterance set scored **10/12 at every threshold from 0.15 to
0.25** — the misroutes were caused by bad examples, not bad tuning:

- `"Compare the top two rated shoes"` in `compare` pulled plain listing queries
  (*"top 5 rated shoes"*) away from `sql`. Removed.
- `compare` examples full of brand names pulled *"nike vs puma"* into `sql`.
  Replaced with explicit `X vs Y` shapes.

After rewording, **19/19**. The same lesson repeated when the catalogue grew
from footwear to ten domains: every utterance was still about shoes, so *"what
should I buy for college"* misrouted to `sql`. Rewriting them across domains
surfaced two fresh collisions — a brand-heavy `sql` example (`"list all Samsung
phones"`) stole *"samsung vs realme"* from `compare`, and dropping the word
"shoe" from a `product-qa` example left it too weak to hold *"are these
comfortable for standing all day"*. Both fixed by rewording. Back to 19/19.

Verify any time:

```bash
python app/router.py
```

---

## Project structure

```
.
├── app/
│   ├── main.py            # Streamlit UI, intent dispatch, image upload
│   ├── router.py          # 6-intent semantic classification
│   ├── faq.py             # Store-policy RAG
│   ├── sql.py             # NL → SQL → NL
│   ├── product_qa.py      # Review-grounded product answers
│   ├── compare.py         # Side-by-side brand comparison
│   ├── recommend.py       # Need → catalogue criteria → advice
│   ├── image_search.py    # CLIP visual search
│   ├── build_vectors.py   # Builds review + image stores from scraped data
│   ├── db.sqlite          # Product database
│   └── resources/
│       └── faq_data.csv   # ~160 store-policy Q&As
├── web-scrapping/
│   ├── scrape_flipkart.py # Resumable JSON-LD catalogue scraper
│   ├── generate_faqs.py   # Expands the policy FAQ set
│   └── csv_to_sqlite.py   # Loads a catalogue CSV into db.sqlite
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt          # add --user if you hit a permissions error
cp app/.env.example app/.env             # then add your Groq key
streamlit run app/main.py
```

`app/.env`:

```text
GROQ_API_KEY=<get one free at https://console.groq.com/keys>
GROQ_MODEL=openai/gpt-oss-120b
```

Groq retires models regularly, so check what your account can reach:

```bash
python -c "from groq import Groq; print([m.id for m in Groq().models.list().data])"
```

First launch downloads MiniLM (~90 MB); visual search additionally downloads
CLIP (~600 MB) on first use. Both cache under `~/.cache/huggingface`.

### Verifying each piece

```bash
python app/router.py        # routing self-test, prints 19/19
python app/faq.py           # policy retrieval + answer
python app/sql.py           # NL → SQL → answer
python app/product_qa.py    # review-grounded answers
python app/compare.py       # brand comparison
python app/recommend.py     # recommendations
python app/image_search.py  # CLIP text→product search
```

---

## Rebuilding the data

### Product catalogue

```bash
python web-scrapping/scrape_flipkart.py all --target 1000   # per category
python web-scrapping/jsonl_to_sqlite.py                     # balanced load
python app/build_vectors.py                                 # reviews + images
```

`--target` is **per category**, not global. A single global budget lets the
first category consume most of it and leaves later ones thin. Each category is
also a *list* of search queries rather than one: a single Flipkart search taps
out near 350–450 unique products (past ~12 pages it adds only 7–10 per page),
so five phrasings are deduplicated into one bucket to clear 1,000.

The scraper reads each page's `application/ld+json` block rather than CSS
classes. It is **resumable** — products are appended to JSONL as they're
scraped and already-seen URLs are skipped, so interrupting it loses nothing.
Roughly **900–1000 products/hour**; 10k takes about 10 hours.

`build_vectors.py` is incremental too — run it while the scraper is still going
and it processes only what's new.

To load scraped JSONL into the database:

```bash
python web-scrapping/jsonl_to_sqlite.py          # idempotent, replaces the table
```

Or, for the legacy CSV format:

```bash
python web-scrapping/csv_to_sqlite.py --csv path/to/your.csv
```

**Throttling is expected.** Flipkart starts timing out every request after
roughly 900–1,000 products. The scraper treats sustained *consecutive* failures
as the signal, cools down (60s → 3m → 7m → 15m) and rebuilds the browser
session; `run_scrape.sh` restarts the process if it dies outright. The full
run attempted **9,042 links, succeeded on 8,998 (99.5%), and survived 12
throttle blocks** unattended. Cooldown lines in `scrape.log` are healthy, not
stalls.

`jsonl_to_sqlite.py` caps each category at 1,000 (`--cap 0` disables), ranking
by review volume so the survivors are the products worth recommending. Without
the cap the catalogue would be ~47% footwear even after adding nine other
domains, since footwear was collected as fourteen separate searches. Expect
~13% duplicate SKUs across queries — the loader collapses them.

### Policy FAQs

```bash
python web-scrapping/generate_faqs.py --per-topic 10
```

Policy FAQs can't be scraped — they describe this store's own policies — so they
are generated across 15 policy areas and deduplicated against what exists.
Existing entries are preserved verbatim and treated as authoritative.

Capped at ~160 deliberately. A real store has on the order of 150 distinct
policy questions; padding to 1,000 produces reworded duplicates, and
near-identical vectors compete in retrieval so the top hits all say the same
thing. Volume belongs in the review store, which scales per-product.

---

<!-- ## Troubleshooting

**`Failed building wheel for llama-cpp-python`**
You installed `semantic-router[local]`. That extra needs a C++ toolchain and has
no Windows wheel. Install plain `semantic-router`, as `requirements.txt` does.

**`ImportError: cannot import name 'RouteLayer'`**
`semantic-router` 0.1.0 renamed it to `SemanticRouter` and added a required
`auto_sync` argument. Older tutorials still use the old name.

**`404 - model ... does not exist or you do not have access to it`**
Your key is valid (a bad key gives 401) but the model was retired.
`llama-3.3-70b-versatile` is the usual culprit. List what you can reach with the
command above.

**FAQ answers "I don't know" for questions that are clearly covered**
Retrieval isn't returning the right entry. `N_RESULTS` in `faq.py` widens the
window — it had to grow from 2 to 6 when the FAQ set went from 10 to 160
entries, because more entries means more near-neighbours competing.

**Most queries hit the fallback**
Score threshold too high for your encoder. Run `python app/router.py`; if a
route is consistently missed, fix its *utterances* before touching
`SCORE_THRESHOLD`.

**Visual search says it isn't set up**
Run `python app/build_vectors.py` to index product images.

**`UnicodeEncodeError: 'charmap' codec ...`**
Only when running modules directly in a Windows terminal. Set `PYTHONUTF8=1`.
Streamlit is unaffected.

--- -->

## Verified environment

Confirmed working 2026-08-21, Python 3.12:

| Package | Version |
|---|---|
| streamlit | 1.62.0 |
| pandas | 3.0.5 |
| groq | 1.6.0 |
| semantic-router | 0.1.16 |
| chromadb | 1.5.9 |
| sentence-transformers | 6.0.0 |
| selenium | 4.22.0 |

Chat model: `openai/gpt-oss-120b` via Groq. All six intents, the fallback, and
visual search confirmed answering end-to-end.
