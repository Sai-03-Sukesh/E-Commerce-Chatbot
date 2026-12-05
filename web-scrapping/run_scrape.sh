#!/usr/bin/env bash
# Supervisor for the catalogue scrape.
#
# scrape_flipkart.py handles throttling internally (cooldown + fresh browser),
# but a hard crash -- chromedriver dying, the machine sleeping, an OOM -- kills
# the process outright. The scrape is resumable, so the fix is simply to start
# it again. This loops until the target is met.
#
# Usage:  bash run_scrape.sh [target]

set -u
cd "$(dirname "$0")"

TARGET="${1:-10000}"
ATTEMPT=0

while :; do
    DONE=$(wc -l < products_raw.jsonl 2>/dev/null || echo 0)
    if [ "$DONE" -ge "$TARGET" ]; then
        echo "[supervisor] target reached: $DONE products"
        break
    fi

    ATTEMPT=$((ATTEMPT + 1))
    echo "[supervisor] attempt $ATTEMPT, $DONE/$TARGET products so far -- starting scraper"
    PYTHONUTF8=1 python scrape_flipkart.py products >> scrape.log 2>&1
    STATUS=$?
    echo "[supervisor] scraper exited with status $STATUS"

    AFTER=$(wc -l < products_raw.jsonl 2>/dev/null || echo 0)
    if [ "$AFTER" -ge "$TARGET" ]; then
        echo "[supervisor] target reached: $AFTER products"
        break
    fi

    # No progress at all usually means a hard block rather than a crash.
    # Wait longer before trying again.
    if [ "$AFTER" -le "$DONE" ]; then
        echo "[supervisor] no progress this attempt -- waiting 15 min"
        sleep 900
    else
        echo "[supervisor] gained $((AFTER - DONE)) products -- restarting in 60s"
        sleep 60
    fi
done
