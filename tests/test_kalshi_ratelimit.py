"""
tests/test_kalshi_ratelimit.py  —  the Kalshi panel must not burst past the rate limit
=====================================================================================
The bug: resolving ticker names asked Kalshi for one market at a time. A single page
load fired up to sixty sequential requests against a read limit of roughly ten a
second, so the panel answered "too many requests" as soon as the account had any
history — and a 429 was raised as a hard failure, with no retry, so the section
errored instead of succeeding a moment later.

Three guards here:
  1. many tickers resolve in a FEW batched calls, not one call each
  2. a repeat lookup costs ZERO requests (cached)
  3. a 429 is retried with backoff rather than raised

No network: ml.kalshi._get is replaced with a counter.

    python tests/test_kalshi_ratelimit.py
"""

import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import kalshi  # noqa: E402

# Captured BEFORE any stubbing, so section 4 exercises the real retry loop.
ORIGINAL_GET = kalshi._get

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}   {detail}")


TICKERS = [f"KXNFLGAME-26NOV22AAA{i:02d}-X" for i in range(60)]


def fake_get(calls):
    """Stand-in for _get that records every request and answers ?tickers= batches."""
    def _f(path, auth=True, timeout=30):
        calls.append(path)
        asked = path.split("tickers=")[-1].split("&")[0] if "tickers=" in path else ""
        return {"markets": [{"ticker": t, "yes_sub_title": f"Team {t[-4:]}"}
                            for t in asked.split(",") if t]}
    return _f


# ──────────────────────────────────────────────────────────────────────────────
print("\n1. sixty tickers resolve in a handful of requests")
kalshi._MKT_CACHE.clear()
calls = []
kalshi._get = fake_get(calls)
got = kalshi.markets_by_ticker(TICKERS)
check("every ticker is resolved", len(got) == 60, str(len(got)))
check("in far fewer calls than tickers", len(calls) <= 5, f"{len(calls)} calls")
check("which is ceil(60/batch)", len(calls) == -(-60 // kalshi.TICKER_BATCH),
      f"{len(calls)} vs batch {kalshi.TICKER_BATCH}")
# The old code made one request per ticker. That is the regression to catch.
check("NOT one request per ticker", len(calls) < 60, f"{len(calls)}")

print("\n2. a repeat load costs nothing")
before = len(calls)
again = kalshi.markets_by_ticker(TICKERS)
check("served entirely from cache", len(calls) == before, f"{len(calls) - before} new calls")
check("and returns the same markets", len(again) == 60, str(len(again)))
# A single lookup on the REPORTING path is cached; kalshi.market() is not
# (section 6) - that one feeds the order path and must stay fresh.
check("a single reporting lookup uses the cache",
      kalshi.markets_by_ticker([TICKERS[0]]).get(TICKERS[0], {}).get("ticker")
      == TICKERS[0] and len(calls) == before)

print("\n3. an unknown ticker is not re-asked every load")
kalshi._MKT_CACHE.clear()
calls.clear()
kalshi._get = lambda path, auth=True, timeout=30: (calls.append(path), {"markets": []})[1]
kalshi.markets_by_ticker(["KXNFLGAME-NOPE-X"])
first = len(calls)
kalshi.markets_by_ticker(["KXNFLGAME-NOPE-X"])
check("the miss is remembered", len(calls) == first, f"{len(calls) - first} repeat calls")

print("\n4. a 429 is retried, not raised")
kalshi._MKT_CACHE.clear()
# Exercise the REAL _get's retry loop by faking urlopen underneath it.
kalshi._get = ORIGINAL_GET
attempts = {"n": 0}


class _Resp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return b'{"markets":[{"ticker":"T"}]}'


def fake_urlopen(req, timeout=30):
    attempts["n"] += 1
    if attempts["n"] <= 2:
        raise urllib.error.HTTPError("u", 429, "Too Many Requests",
                                     {"Retry-After": "0"}, None)
    return _Resp()


kalshi.urllib.request.urlopen = fake_urlopen
kalshi.time.sleep = lambda s: None          # do not actually wait in a test
out = kalshi._get("/markets?tickers=T", auth=False)
check("it retried past the 429s", attempts["n"] == 3, f"{attempts['n']} attempts")
check("and returned the data", (out.get("markets") or [{}])[0].get("ticker") == "T", str(out))
check("429 is on the retry list", 429 in kalshi.RETRY_ON)
check("retries are bounded", kalshi.MAX_RETRIES <= 6, str(kalshi.MAX_RETRIES))

print("\n5. a persistent 429 still gives up")
attempts["n"] = 0


def always_429(req, timeout=30):
    attempts["n"] += 1
    raise urllib.error.HTTPError("u", 429, "Too Many Requests", {"Retry-After": "0"}, None)


kalshi.urllib.request.urlopen = always_429
try:
    kalshi._get("/markets?tickers=T", auth=False)
    check("it raises rather than looping forever", False, "no error raised")
except kalshi.KalshiError as e:
    check("it raises rather than looping forever", True)
    check("after MAX_RETRIES + 1 attempts", attempts["n"] == kalshi.MAX_RETRIES + 1,
          f"{attempts['n']}")
    check("and the status is carried", getattr(e, "status", None) == 429, str(e))

print("")
print("6. the ORDER path still reads fresh")
# The caching must never reach kalshi_order.verify_market. It re-reads the
# market precisely because the book moves between building a ticket and
# confirming it; serving that from a 15-minute cache would validate a real
# order against a stale price - the failure the drift guard exists to catch.
kalshi._MKT_CACHE.clear()
hits = []
kalshi._get = lambda path, auth=True, timeout=30: (
    hits.append(path), {"market": {"ticker": "T", "yes_ask_dollars": "0.40"}})[1]
kalshi.market("T")
kalshi.market("T")
kalshi.market("T")
check("every call goes to the API", len(hits) == 3, f"{len(hits)} requests")
check("it uses the single-market endpoint",
      all(h.startswith("/markets/T") for h in hits), str(hits[:2]))
check("and never the batched one",
      not any("tickers=" in h for h in hits), str(hits[:2]))
check("the cache stayed empty", not kalshi._MKT_CACHE, str(kalshi._MKT_CACHE))

print(f"\n{'=' * 54}")
print(f"  {PASS} passed, {FAIL} failed")
print(f"{'=' * 54}\n")
sys.exit(1 if FAIL else 0)
