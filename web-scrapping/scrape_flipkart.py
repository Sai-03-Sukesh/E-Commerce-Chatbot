"""Flipkart catalogue scraper.

Collects products across several search categories and writes them to JSONL.

Why this replaces the notebook scraper
--------------------------------------
The original parsed hashed CSS class names (`Nx9bqj`, `XQDdHH`, `Z8JjpR`, ...).
Flipkart rotates those on every redesign, and as of 2026-08-21 not one of them
still matches -- the old scraper loads pages fine and extracts nothing.

This reads the `application/ld+json` block instead. That is schema.org Product
markup, which Flipkart maintains for search engines, so it survives redesigns.
It also carries more than the old scraper collected: image URLs and embedded
customer reviews.

Design notes
------------
- **Resumable.** Every product is appended to JSONL as it is scraped, and
  already-scraped URLs are skipped on restart. Killing the job loses nothing.
- **Rate limited.** The original had zero delays; at 10k pages that earns a
  captcha or an IP block. Requests are spaced with jitter and back off on
  failure.
- **Two phases.** `links` collects product URLs from search pages, `products`
  visits each one. Run them separately or use `all`.

Usage
-----
    python scrape_flipkart.py all --target 10000
    python scrape_flipkart.py links --target 10000
    python scrape_flipkart.py products
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.chrome.options import Options

HERE = Path(__file__).resolve().parent
LINKS_FILE = HERE / "product_links.jsonl"
PRODUCTS_FILE = HERE / "products_raw.jsonl"

# Flipkart caps a single search at roughly 1000 results, so breadth has to come
# from multiple queries rather than deeper pagination.
#
# Spread these across genuinely different product domains, not just variants of
# one. An earlier version listed 14 footwear queries, which read like breadth
# but was a single visual and semantic domain -- every product a shoe. That
# made CLIP text search weak (all images ~0.65 similar to each other, leaving
# almost no signal to separate "heels" from "sneakers"), and made the bot a
# shoe assistant rather than an e-commerce one.
# Ten distinct product domains, ~1000 products each.
#
# Footwear is deliberately absent: the catalogue already holds 7,902 scraped
# footwear products, which is the tenth domain. Scraping more would only
# reinforce the homogeneity these categories exist to fix.
# Each category is a list of search queries, not one.
#
# A single Flipkart search yields far fewer unique products than its result
# count suggests -- observed live, pages past ~12 add 7-10 new links each and
# a query taps out near 350-450. Reaching 1000 per category therefore needs
# several phrasings of the same intent, deduplicated into one bucket.
CATEGORIES = {
    "t-shirts":    ["men's t-shirts", "women's t-shirts", "printed t-shirts",
                    "oversized t-shirts", "polo t-shirts"],
    "smartphones": ["smartphones", "mobile phones", "android phones",
                    "5g mobile phones", "budget smartphones"],
    "laptops":     ["laptops", "gaming laptops", "thin and light laptops",
                    "business laptops", "chromebook"],
    "headphones":  ["headphones", "wireless earbuds", "bluetooth headphones",
                    "gaming headset", "neckband earphones"],
    "watches":     ["smart watches", "analog watches for men",
                    "watches for women", "fitness band", "digital watches"],
    "bags":        ["handbags for women", "backpacks", "laptop bags",
                    "travel luggage", "sling bags"],
    "sunglasses":  ["sunglasses", "sunglasses for men", "sunglasses for women",
                    "eyeglasses frames", "aviator sunglasses"],
    "home":        ["bedsheets", "curtains", "wall clocks", "cushion covers",
                    "door mats"],
    "kitchen":     ["cookware set", "pressure cooker", "dinner set",
                    "water bottles", "kitchen storage containers"],
}

PER_CATEGORY_TARGET = 1000

# Observed ~25-30 usable links per page, so reaching PER_CATEGORY_TARGET needs
# roughly 40 pages. Collection stops early once a category hits its target.
PAGES_PER_CATEGORY = 40
MIN_DELAY, MAX_DELAY = 1.5, 3.0  # seconds between product pages

# The JSON-LD block is server-rendered, not built by JS -- measured present at
# 0.0s settle with an eager load strategy. A long render wait was costing ~3s
# per page for nothing (494/hr vs ~810/hr).
PAGE_SETTLE = 0.4
SEARCH_SETTLE = 2.0              # search listings DO need JS to paint results
MAX_RETRIES = 3
PAGE_LOAD_TIMEOUT = 25           # a stuck page should fail fast, not hang

# Flipkart throttles after sustained traffic. Observed live: ~900 products
# scraped with zero failures, then every subsequent request timed out. When
# that happens, retrying immediately is useless -- the only thing that helps is
# stopping for a while and starting a fresh browser session. These control how
# hard to back off, tracked on CONSECUTIVE failures (an earlier version counted
# cumulative failures modulo 20, which never fired).
COOLDOWNS = [60, 180, 420, 900]  # seconds, escalating
FAILURES_BEFORE_COOLDOWN = 5

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36")


def make_driver() -> webdriver.Chrome:
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--blink-settings=imagesEnabled=false")  # we only need URLs
    opts.add_argument(f"user-agent={UA}")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    # "eager" returns once the DOM is parsed instead of waiting on every
    # subresource; the JSON-LD we need is already in that DOM.
    opts.page_load_strategy = "eager"
    driver = webdriver.Chrome(options=opts)
    driver.set_page_load_timeout(PAGE_LOAD_TIMEOUT)
    return driver


def polite_sleep() -> None:
    time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))


def load_seen(path: Path, key: str) -> set[str]:
    """URLs already written, so a restart skips them."""
    seen: set[str] = set()
    if not path.exists():
        return seen
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                seen.add(json.loads(line)[key])
            except Exception:
                continue
    return seen


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def fetch(driver: webdriver.Chrome, url: str, settle: float = PAGE_SETTLE) -> str | None:
    """Load a URL, retrying with backoff. Returns page HTML or None."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            driver.get(url)
            time.sleep(settle)
            html = driver.page_source
            if len(html) < 20_000:       # block/captcha pages are tiny
                raise WebDriverException("suspiciously small page")
            return html
        except Exception as err:
            wait = 2 ** attempt + random.uniform(0, 2)
            print(f"    retry {attempt}/{MAX_RETRIES} in {wait:.1f}s ({type(err).__name__})",
                  flush=True)
            time.sleep(wait)
    return None


# --------------------------------------------------------------------------
# Phase 1 -- collect product links from search pages
# --------------------------------------------------------------------------
def _links_per_category() -> dict[str, int]:
    """How many links each category already has, so a restart resumes per-category."""
    counts: dict[str, int] = {}
    if not LINKS_FILE.exists():
        return counts
    with LINKS_FILE.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            counts[rec.get("category", "")] = counts.get(rec.get("category", ""), 0) + 1
    return counts


def collect_links(per_category: int) -> None:
    """Collect up to `per_category` links for each category.

    Targets are per-category rather than global so every domain ends up equally
    represented; a single global budget lets the first category consume most of
    it and leaves later ones thin.
    """
    seen = load_seen(LINKS_FILE, "url")
    have = _links_per_category()
    print(f"links: {len(seen)} collected so far, target {per_category} per category",
          flush=True)

    driver = make_driver()
    try:
        for category, queries in CATEGORIES.items():
            got = have.get(category, 0)
            if got >= per_category:
                print(f"\n[{category}] already has {got}, skipping", flush=True)
                continue

            print(f"\n[{category}] have {got}, want {per_category}", flush=True)

            for query_text in queries:
                if got >= per_category:
                    break
                query = query_text.replace(" ", "+").replace("'", "%27")
                print(f"  query: {query_text!r}", flush=True)
                stale_pages = 0

                for page in range(1, PAGES_PER_CATEGORY + 1):
                    if got >= per_category:
                        break
                    url = f"https://www.flipkart.com/search?q={query}&page={page}"
                    html = fetch(driver, url, settle=SEARCH_SETTLE)
                    if html is None:
                        print(f"    page {page}: failed, skipping", flush=True)
                        continue

                    soup = BeautifulSoup(html, "lxml")
                    found = 0
                    for a in soup.find_all("a", href=True):
                        href = a["href"]
                        if "/p/itm" not in href:
                            continue
                        full = ("https://www.flipkart.com" + href
                                if href.startswith("/") else href)
                        full = full.split("&lid=")[0]      # trim volatile params
                        if full in seen:
                            continue
                        seen.add(full)
                        append_jsonl(LINKS_FILE,
                                     {"url": full, "category": category,
                                      "query": query_text})
                        found += 1
                        got += 1

                    # Past this query's result cap, further pages just repeat.
                    stale_pages = stale_pages + 1 if found == 0 else 0
                    if stale_pages >= 2:
                        print(f"    exhausted at page {page} ({got}/{per_category})",
                              flush=True)
                        break

                    if page % 5 == 0 or found:
                        print(f"    page {page:2}: +{found:3} ({got}/{per_category})",
                              flush=True)
                    polite_sleep()
    finally:
        driver.quit()
    print(f"\nlinks: finished with {len(seen)} total", flush=True)


# --------------------------------------------------------------------------
# Phase 2 -- visit each product and pull its JSON-LD
# --------------------------------------------------------------------------
def parse_product(html: str, url: str, category: str) -> dict | None:
    soup = BeautifulSoup(html, "lxml")
    block = soup.find("script", type="application/ld+json")
    if not block or not block.string:
        return None
    try:
        raw = json.loads(block.string)
    except json.JSONDecodeError:
        return None

    items = raw if isinstance(raw, list) else [raw]
    product = next((x for x in items if x.get("@type") == "Product"), None)
    if not product:
        return None

    offers = product.get("offers") or {}
    if isinstance(offers, list):
        offers = offers[0] if offers else {}
    rating = product.get("aggregateRating") or {}
    brand = product.get("brand") or {}
    images = product.get("image") or []
    if isinstance(images, str):
        images = [images]

    reviews = []
    for r in (product.get("review") or []):
        body = r.get("reviewBody") or r.get("description")
        if not body:
            continue
        reviews.append({
            "title": r.get("name"),
            "rating": (r.get("reviewRating") or {}).get("ratingValue"),
            "body": body,
        })

    return {
        "product_link": url,
        "title": product.get("name"),
        "brand": brand.get("name") if isinstance(brand, dict) else brand,
        "price": offers.get("price"),
        "currency": offers.get("priceCurrency"),
        "availability": offers.get("availability"),
        "avg_rating": rating.get("ratingValue"),
        "total_ratings": rating.get("ratingCount") or rating.get("reviewCount"),
        "review_count": rating.get("reviewCount"),
        "sku": product.get("sku"),
        "color": product.get("color"),
        "product_category": product.get("category"),
        "search_category": category,
        "description": product.get("description"),
        "images": images,
        "reviews": reviews,
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }


def collect_products(limit: int | None) -> None:
    if not LINKS_FILE.exists():
        sys.exit("No product_links.jsonl -- run the 'links' phase first.")

    links = []
    with LINKS_FILE.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                links.append(json.loads(line))
            except Exception:
                continue

    done = load_seen(PRODUCTS_FILE, "product_link")
    todo = [l for l in links if l["url"] not in done]
    if limit:
        todo = todo[:limit]

    print(f"products: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return

    driver = make_driver()
    ok = failed = 0
    consecutive = 0      # consecutive failures -- the throttling signal
    cooldown_level = 0
    started = time.time()

    try:
        for i, link in enumerate(todo, 1):
            html = fetch(driver, link["url"])
            record = parse_product(html, link["url"], link["category"]) if html else None

            if record and record.get("title"):
                append_jsonl(PRODUCTS_FILE, record)
                ok += 1
                consecutive = 0
                cooldown_level = 0      # recovered -- reset the escalation
            else:
                failed += 1
                consecutive += 1

            if i % 25 == 0 or i == len(todo):
                rate = i / max(time.time() - started, 1) * 3600
                remaining = (len(todo) - i) / max(rate, 1)
                print(f"  {i}/{len(todo)}  ok={ok} failed={failed}  "
                      f"~{rate:.0f}/hr  eta {remaining:.1f}h", flush=True)

            # Sustained consecutive failures mean we are being throttled.
            # Retrying harder does not help; stop for a while and come back on
            # a fresh browser session. Escalate if it happens again.
            if consecutive >= FAILURES_BEFORE_COOLDOWN:
                wait = COOLDOWNS[min(cooldown_level, len(COOLDOWNS) - 1)]
                print(f"    throttled ({consecutive} consecutive failures) -- "
                      f"cooling down {wait}s and restarting browser", flush=True)
                try:
                    driver.quit()
                except Exception:
                    pass
                time.sleep(wait)
                driver = make_driver()
                consecutive = 0
                cooldown_level += 1
                continue

            polite_sleep()
    finally:
        try:
            driver.quit()
        except Exception:
            pass
    print(f"\nproducts: {ok} scraped, {failed} failed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=["links", "products", "all"])
    parser.add_argument("--target", type=int, default=10_000,
                        help="how many product links to collect (default 10000)")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap products scraped this run (useful for testing)")
    args = parser.parse_args()

    if args.phase in ("links", "all"):
        collect_links(args.target)
    if args.phase in ("products", "all"):
        collect_products(args.limit)


if __name__ == "__main__":
    main()
