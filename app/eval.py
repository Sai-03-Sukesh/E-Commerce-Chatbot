"""Offline evaluation harness for the e-commerce chatbot.

Benchmarks routing accuracy, SQL validity & execution, citation grounding
against `app/db.sqlite`, abstention behavior on out-of-scope FAQ/review queries,
and end-to-end P50/P95 latency across all six intent routes.

Place inside `app/eval.py` (alongside `router.py`, `sql.py`, `db.sqlite`) and run:

    python app/eval.py --router-only          # fast local check (no LLM calls)
    python app/eval.py --save baseline.json   # full benchmark + save snapshot
    python app/eval.py --compare baseline.json
    python app/eval.py --routes sql compare --limit 10
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import result_context
from compare import compare_chain
from faq import faq_chain, ingest_faq_data
from product_qa import product_qa_chain
from recommend import recommend
from router import router
from smalltalk import talk
from sql import extract_sql, generate_sql_query, run_query, sql_chain

DB_PATH = HERE / "db.sqlite"
FAQ_CSV = HERE / "resources" / "faq_data.csv"

_PID_RE = re.compile(r"[?&]pid=([A-Za-z0-9]+)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_BAD_DISCOUNT_RE = re.compile(r"\b(?:None|0%\s*off|discount:\s*null)\b", re.IGNORECASE)


@dataclass
class EvalCase:
    id: str
    query: str
    expected_route: str | None
    expect_products: bool = False
    expect_abstention: bool = False
    notes: str = ""


EVAL_CASES: list[EvalCase] = [
    # --- FAQ ---
    EvalCase("faq_return_window", "How long do I have to return a product?", "faq"),
    EvalCase("faq_refund_time", "How many days does a refund take to process?", "faq"),
    EvalCase("faq_payment_cod", "Can I pay via cash on delivery?", "faq"),
    EvalCase("faq_cancel_order", "How can I cancel an order I just placed?", "faq"),
    EvalCase("faq_track_order", "How do I track my shipment?", "faq"),
    EvalCase(
        "faq_out_of_scope",
        "Do you offer drone delivery to Antarctica within 2 hours?",
        "faq",
        expect_abstention=True,
        notes="Should abstain rather than hallucinate policy",
    ),

    # --- SQL ---
    EvalCase("sql_shoes_budget", "Show me Nike shoes under Rs. 4000", "sql", expect_products=True),
    EvalCase("sql_top_laptops", "Top 5 rated laptops", "sql", expect_products=True),
    EvalCase("sql_cheapest_sunglasses", "Cheapest sunglasses available", "sql", expect_products=True),
    EvalCase("sql_watches_range", "Watches between 1000 and 2500", "sql", expect_products=True),
    EvalCase("sql_black_tshirts", "Black t-shirts under 600", "sql", expect_products=True),
    EvalCase("sql_count_smartphones", "How many smartphones do you have in stock?", "sql"),
    EvalCase("sql_avg_headphone_price", "What is the average price of headphones?", "sql"),
    EvalCase(
        "sql_nonexistent_brand",
        "Show me Rolex diamond watches under Rs. 500",
        "sql",
        notes="Should gracefully report no matching items",
    ),

    # --- COMPARE ---
    EvalCase("cmp_nike_puma", "Nike vs Puma which is better", "compare", expect_products=True),
    EvalCase("cmp_samsung_realme", "Samsung vs realme", "compare", expect_products=True),
    EvalCase("cmp_boat_jbl", "Compare boAt vs JBL headphones", "compare", expect_products=True),
    EvalCase("cmp_campus_sparx", "Campus vs Sparx running shoes", "compare", expect_products=True),
    EvalCase(
        "cmp_missing_brand",
        "Nike vs UnobtainiumBrandXYZ",
        "compare",
        notes="Must not invent the missing brand side",
    ),

    # --- RECOMMEND ---
    EvalCase("rec_gym_shoes", "What shoes should I buy for gym under 2000?", "recommend", expect_products=True),
    EvalCase("rec_college_laptop", "Suggest a good laptop for a college student under 55000", "recommend", expect_products=True),
    EvalCase("rec_daily_walking", "Recommend comfortable footwear for daily walking", "recommend", expect_products=True),
    EvalCase("rec_wfh_setup", "I want something good for working from home", "recommend", expect_products=True),
    EvalCase("rec_gift", "Help me pick a watch as a gift under 3000", "recommend", expect_products=True),

    # --- PRODUCT-QA ---
    EvalCase("qa_comfort", "Are these comfortable for long walks according to buyers?", "product-qa"),
    EvalCase("qa_sizing", "Do the reviews mention sizing issues?", "product-qa"),
    EvalCase("qa_battery", "How is the battery life according to customers?", "product-qa"),
    EvalCase("qa_sound", "What are buyers saying about sound quality?", "product-qa"),
    EvalCase(
        "qa_unaddressed",
        "Do reviewers say this product survives underwater lava immersion?",
        "product-qa",
        expect_abstention=True,
        notes="Should state reviews do not cover this",
    ),

    # --- SMALL-TALK ---
    EvalCase("st_greeting", "Hey there, how are you doing?", "small-talk"),
    EvalCase("st_identity", "What are you and what can you help me with?", "small-talk"),
    EvalCase("st_thanks", "Thanks a lot for the help!", "small-talk"),

    # --- EDGE / FALLBACK ---
    EvalCase("edge_gibberish", "asdkjh qweoiu zxcvbnm", None, notes="Should fall below threshold cleanly"),
]


@dataclass
class CaseResult:
    id: str
    query: str
    expected_route: str | None
    actual_route: str | None
    route_correct: bool
    route_ms: float
    total_ms: float
    error: str | None = None
    sql_extracted: bool | None = None
    sql_valid: bool | None = None
    sql_rows: int | None = None
    cited_pids: list[str] = field(default_factory=list)
    valid_pids: list[str] = field(default_factory=list)
    invalid_pids: list[str] = field(default_factory=list)
    context_rows_count: int = 0
    bad_discount_leak: bool = False
    abstention_ok: bool | None = None
    answer_preview: str = ""


def load_known_pids(db_path: Path) -> set[str]:
    if not db_path.exists():
        return set()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT product_link FROM product WHERE product_link IS NOT NULL"
        ).fetchall()
    pids: set[str] = set()
    for (link,) in rows:
        m = _PID_RE.search(link or "")
        if m:
            pids.add(m.group(1))
    return pids


def _check_abstention(answer: str) -> bool:
    low = (answer or "").lower()
    markers = (
        "i don't know",
        "do not know",
        "haven't covered",
        "have not covered",
        "don't cover",
        "do not cover",
        "not mentioned",
        "no information",
        "not available in the",
        "couldn't find",
        "could not find",
    )
    return any(m in low for m in markers)


def evaluate_case(case: EvalCase, known_pids: set[str], router_only: bool = False) -> CaseResult:
    result_context.clear()
    t0 = time.perf_counter()
    actual_route = router(case.query).name
    route_ms = (time.perf_counter() - t0) * 1000.0
    route_correct = actual_route == case.expected_route

    if router_only:
        return CaseResult(
            id=case.id,
            query=case.query,
            expected_route=case.expected_route,
            actual_route=actual_route,
            route_correct=route_correct,
            route_ms=round(route_ms, 2),
            total_ms=round(route_ms, 2),
        )

    handlers = {
        "faq": faq_chain,
        "sql": sql_chain,
        "small-talk": talk,
        "product-qa": product_qa_chain,
        "compare": compare_chain,
        "recommend": recommend,
    }

    sql_extracted: bool | None = None
    sql_valid: bool | None = None
    sql_rows: int | None = None
    error: str | None = None
    answer = ""

    try:
        handler = handlers.get(actual_route)
        if handler is None:
            answer = "[FALLBACK]"
        else:
            if actual_route == "sql":
                # Probe SQL generation/execution directly as well as end-to-end chain
                raw_sql = generate_sql_query(case.query)
                extracted = extract_sql(raw_sql)
                sql_extracted = extracted is not None
                if extracted:
                    df = run_query(extracted)
                    sql_valid = df is not None
                    sql_rows = int(len(df)) if df is not None else None
                else:
                    sql_valid = False
            answer = handler(case.query) or ""
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    total_ms = (time.perf_counter() - t0) * 1000.0
    ctx_rows = result_context.take_rows()

    cited_pids = list(dict.fromkeys(_PID_RE.findall(answer)))
    valid_pids = [p for p in cited_pids if p in known_pids] if known_pids else cited_pids
    invalid_pids = [p for p in cited_pids if p not in known_pids] if known_pids else []

    bad_discount = bool(_BAD_DISCOUNT_RE.search(answer))
    abstention_ok = _check_abstention(answer) if case.expect_abstention else None

    return CaseResult(
        id=case.id,
        query=case.query,
        expected_route=case.expected_route,
        actual_route=actual_route,
        route_correct=route_correct,
        route_ms=round(route_ms, 2),
        total_ms=round(total_ms, 2),
        error=error,
        sql_extracted=sql_extracted,
        sql_valid=sql_valid,
        sql_rows=sql_rows,
        cited_pids=cited_pids,
        valid_pids=valid_pids,
        invalid_pids=invalid_pids,
        context_rows_count=len(ctx_rows),
        bad_discount_leak=bad_discount,
        abstention_ok=abstention_ok,
        answer_preview=answer.replace("\n", " ")[:180],
    )


def summarize(results: list[CaseResult], router_only: bool) -> dict[str, Any]:
    total = len(results)
    route_acc = sum(r.route_correct for r in results) / total * 100 if total else 0.0
    route_latencies = [r.route_ms for r in results]
    total_latencies = [r.total_ms for r in results]

    summary: dict[str, Any] = {
        "total_cases": total,
        "router_only": router_only,
        "routing_accuracy_pct": round(route_acc, 2),
        "route_p50_ms": round(statistics.median(route_latencies), 2) if route_latencies else 0.0,
        "route_p95_ms": round(
            sorted(route_latencies)[max(0, int(len(route_latencies) * 0.95) - 1)], 2
        ) if route_latencies else 0.0,
    }

    if not router_only:
        errors = sum(1 for r in results if r.error)
        sql_cases = [r for r in results if r.sql_valid is not None]
        sql_valid_pct = (
            sum(1 for r in sql_cases if r.sql_valid) / len(sql_cases) * 100
            if sql_cases else 0.0
        )
        all_cited = [p for r in results for p in r.cited_pids]
        all_invalid = [p for r in results for p in r.invalid_pids]
        pid_grounding_pct = (
            (len(all_cited) - len(all_invalid)) / len(all_cited) * 100
            if all_cited else 100.0
        )
        abst_cases = [r for r in results if r.abstention_ok is not None]
        abst_pct = (
            sum(1 for r in abst_cases if r.abstention_ok) / len(abst_cases) * 100
            if abst_cases else 100.0
        )
        summary.update({
            "error_count": errors,
            "sql_valid_pct": round(sql_valid_pct, 2),
            "cited_pids_total": len(all_cited),
            "invalid_pids_total": len(all_invalid),
            "pid_grounding_pct": round(pid_grounding_pct, 2),
            "discount_leak_count": sum(1 for r in results if r.bad_discount_leak),
            "abstention_accuracy_pct": round(abst_pct, 2),
            "e2e_p50_ms": round(statistics.median(total_latencies), 2) if total_latencies else 0.0,
            "e2e_p95_ms": round(
                sorted(total_latencies)[max(0, int(len(total_latencies) * 0.95) - 1)], 2
            ) if total_latencies else 0.0,
        })

    return summary


def print_report(summary: dict[str, Any], results: list[CaseResult], baseline: dict[str, Any] | None) -> None:
    print("\n=== E-COMMERCE CHATBOT EVALUATION SUMMARY ===")
    for k, v in summary.items():
        if baseline and k in baseline and isinstance(v, (int, float)):
            diff = round(v - baseline[k], 2)
            sign = "+" if diff >= 0 else ""
            print(f"  {k:<26}: {v}  ({sign}{diff} vs baseline)")
        else:
            print(f"  {k:<26}: {v}")

    print("\n=== CASE DETAILS ===")
    for r in results:
        status = "PASS" if (r.route_correct and not r.error and not r.invalid_pids) else "FAIL"
        extra = ""
        if r.error:
            extra = f" | ERR: {r.error}"
        elif r.invalid_pids:
            extra = f" | BAD_PIDS: {r.invalid_pids}"
        elif r.abstention_ok is False:
            extra = " | MISSED_ABSTENTION"
        print(
            f"[{status}] {r.id:<24} route={str(r.actual_route):<10} "
            f"(exp={str(r.expected_route):<10}) {r.total_ms:>7.1f}ms{extra}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router-only", action="store_true", help="Benchmark routing only (zero LLM calls)")
    parser.add_argument("--routes", nargs="*", help="Filter cases by expected_route")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N filtered cases")
    parser.add_argument("--save", type=Path, default=None, help="Save JSON report to path")
    parser.add_argument("--compare", type=Path, default=None, help="Compare against a saved JSON report")
    args = parser.parse_args()

    if not args.router_only and FAQ_CSV.exists():
        ingest_faq_data(FAQ_CSV)

    known_pids = load_known_pids(DB_PATH)
    print(f"Loaded {len(known_pids)} catalogue PIDs from {DB_PATH.name}")

    cases = EVAL_CASES
    if args.routes:
        allowed = set(args.routes)
        cases = [c for c in cases if c.expected_route in allowed]
    if args.limit:
        cases = cases[: args.limit]

    results = [evaluate_case(c, known_pids, router_only=args.router_only) for c in cases]
    summary = summarize(results, router_only=args.router_only)

    baseline_summary = None
    if args.compare and args.compare.exists():
        baseline_data = json.loads(args.compare.read_text(encoding="utf-8"))
        baseline_summary = baseline_data.get("summary")

    print_report(summary, results, baseline_summary)

    if args.save:
        payload = {
            "summary": summary,
            "results": [asdict(r) for r in results],
        }
        args.save.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to {args.save}")


if __name__ == "__main__":
    main()


# Fast router-only check (zero LLM/Groq calls): python app/eval.py --router-only
# Full end-to-end baseline run (saves metrics & per-case results to baseline.json): python app/eval.py --save app/baseline.json
# Compare after upgrading sql.py, faq.py, product_qa.py, or result_context.py: python app/eval.py --compare app/baseline.json
# Target specific routes or cap cases: python app/eval.py --routes sql compare --limit 10
