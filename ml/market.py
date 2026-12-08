"""
ml/market.py  —  reading the market: team ratings from the closing lines already posted
==========================================================================================
Input:  data/raw/schedules.parquet  (nflverse `spread_line`, home perspective, POSITIVE = home
        favoured; the closing line of every game already played).
Output: ratings(season, week)   → each team's MARKET rating as of that week: what the books'
                                  lines of the earlier weeks say the team is worth, in points,
                                  recency-weighted so it follows how the market is re-rating
                                  teams. Never reads the week's own lines.
        game_market(...)        → the margin term: MARKET_W of the gap between the market's
                                  number for the two teams and our own team-strength number.
        table(season, week)     → ratings + ranks for display.

WIRED INTO THE MARGIN AS A FIRST-HALF TERM (2026-12-02): dashboard/server._predict_scheduled calls
`game_market` for every scheduled game and carries the points whole as the component "market",
split evenly across the two scores so the total is untouched. `weight(week)` is the rule the
evidence supports: MARKET_W through week 9, 0 from week 10 — so it was silent from the day it
was wired (week 13 of 2026) and first moves a live number in week 2 of 2027. Visible wherever it
acts: gold row + note in the Matchup breakdown, gold row on the slate card ("changed the pick" /
"made it a play"), marker in the top-five strip, with/without tile on Model record
(ml/calibrate.ledger_stats()["market"]). If that tile does not favour it over a real sample,
set MARKET_W to 0.0 (the component then reads 0 everywhere).

Why it exists (owner, 2026-12-02, after Cowboys at Seahawks and Panthers at Vikings came out as
toss-ups against lines of 6.5: "read the lines and how market is adjusting and adapt to it? That
should be your approach towards efficiency"). The season replay had the model on the same side
of the line for the same teams week after week — Vikings 3.4 ± 0.4 points BELOW the line in all
ten games, Cowboys 2.1 ± 0.4 above in all eleven, Panthers 2.3 ± 1.1 above.

How:  rating_t solves   line_g ≈ r_home − r_away + H   over the season's played games, each
      weighted 0.5^(weeks ago / HALF_LIFE), ridge RIDGE toward PRIOR_RHO × the team's closing
      rating of last season (its last PRIOR_WEEKS weeks), so the season starts from last year's
      market view and the new lines take over within a month.
      market number for a game  = r_home − r_away + H   (0 home edge on a neutral field)
      our number                = roster talent + the results units + home field
      term                      = clip(weight(week) × (market number − our number), ±MARKET_CAP)
      This week's injuries, missing starters and travel / rest / weather would stay ON TOP at
      full size: they are news the earlier lines cannot contain.

Measured (python -m ml.market --test --replica … --replay …; scratchpad wk13/market_ratings.py,
mkt_blocks.py, width_adapt.py):
  - the rating alone, 2011-25 (3,664 games): misses by 10.34 where the week's own closing line
    misses by 10.04 (+0.31 ± 0.05; weeks 10-18 +0.46). The week's line knows more than the
    earlier ones. A second opinion, never a replacement.
  - the week's MOVE (line − what the earlier lines implied) is priced right: result − line on
    the move −0.017 ± 0.065; fading moves of 4+ points 372-330, of 1+ 1372-1295. No pick in it.
  - blended into our number on the 2021-25 engine replica, by part of the season:
        weeks 2-9   (601 games)  0.25: −0.077 ± 0.031, better in 5 of 5 seasons; 0.50: −0.119 ± 0.061
        weeks 10-13 (290)        0.25: −0.001 ± 0.036
        weeks 14-18 (388)        0.25: +0.037 ± 0.024, worse in 4 of 5
    Early the earlier lines beat our results-based number (10.19 vs 10.28); from week 10 ours
    beats them (10.06 vs 10.23). The record against the line does not move (first run, 1,359
    games: 675-651 with the 0.25 blend and without it).
  - 2026 full-model replay, 0.25 on team strength: weeks 2-9 −0.097 ± 0.074, weeks 10-12
    +0.167 ± 0.110 — the same shape with roster talent in the model.
  - half-life 3 / 6 / all weeks alike; 3 follows a re-rating fastest.
  - tested the same day, nothing: a calibration factor that follows the market's recent WIDTH
    instead of the season's (−0.001 ± 0.007 to −0.009 ± 0.016 on 2021-25).

So the rule the evidence supports is a FIRST-HALF term: MARKET_W 0.25 through week 9, nothing
from week 10 (the two-part shape `ml/current.k_games` already has). It would NOT have helped the
week-13 games that prompted it — late in the season pulling toward where the market had the
teams makes the number worse.

Two things to know while it runs:
  - it reads our strength number AFTER the calibration factor, so it hands back its share of any
    re-scaling: in weeks 2-9 a wider calibration (the owner's override) or a different talent
    weight moves the board only (1 − MARKET_W) as far. ml/calibrate re-prices its candidate
    dials with that damping (`_market_share`); the calibration itself is measured on the raw
    margin and is not touched by the term, so the override needs no re-basing for it.
  - a card frozen in the ledger shows the market piece that was FROZEN with it, never today's
    re-prediction (dashboard/server._overlay_locked).
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw"

MARKET_W = 0.25        # share of the (market − ours) team-strength gap, weeks 2 to MARKET_LAST_WEEK;
#                        2021-25 replica weeks 2-9: −0.077 ± 0.031 (5 of 5 seasons), 0.50 −0.119 ± 0.061
MARKET_LAST_WEEK = 9   # from week 10 the term is 0: −0.001 ± 0.036 (weeks 10-13), +0.037 ± 0.024 (14-18)
MARKET_CAP = 2.0       # most one game may move, points: a guard against one odd rating, not a fit
HALF_LIFE = 3.0        # weeks: a line three weeks old counts half (3 / 6 / all weeks measured alike)
RIDGE = 1.0            # the prior counts as one game per team, so the season's lines lead by week 3-4
PRIOR_RHO = 0.6        # share of last season's closing market rating carried into the new season
PRIOR_WEEKS = 8        # last season's closing view = its last eight weeks of lines
HOME0 = 1.8            # the market's home edge to start from; the season's lines move it
MIN_GAMES = 16         # played games with a line this season before the term reads at all (week 2 on)

# pieces of the margin that are TEAM STRENGTH + venue (what a rating can speak to); the rest —
# injuries, missing starters, scheme, travel / rest / weather — is this week's news
STRENGTH_KEYS = ("roster", "defres", "base", "pass", "sack", "success", "dvoa", "rush", "st", "coaching", "hfa")
_RELOCATED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

_SCHED = None          # cleared by dashboard/server.clear_caches after a refresh
_CACHE = {}


def clear():
    global _SCHED, _CACHE
    _SCHED, _CACHE = None, {}


def _lines() -> pd.DataFrame:
    """Regular-season games with a line: season, week, home, away, line, played, neutral."""
    global _SCHED
    if _SCHED is None:
        s = pd.read_parquet(RAW / "schedules.parquet")
        gt = s["game_type"].fillna("REG").astype(str).str.upper() if "game_type" in s.columns else "REG"
        s = s[(gt == "REG") & s["spread_line"].notna() & s["home_team"].notna() & s["away_team"].notna()]
        loc = s["location"].astype(str) if "location" in s.columns else pd.Series("Home", index=s.index)
        _SCHED = pd.DataFrame({
            "season": s["season"].astype(int), "week": s["week"].astype(int),
            "home": s["home_team"].replace(_RELOCATED), "away": s["away_team"].replace(_RELOCATED),
            "line": s["spread_line"].astype(float), "played": s["home_score"].notna(),
            "result": (s["home_score"] - s["away_score"]).astype(float),
            "neutral": (loc == "Neutral").astype(float)}).reset_index(drop=True)
    return _SCHED


def _solve(g: pd.DataFrame, wts: np.ndarray, prior: dict, lam: float):
    """Weighted ridge: min Σ w·(line − (r_home − r_away + H·at_home))² + lam·Σ(r − prior)².
    Returns ({team: rating}, H)."""
    teams = sorted(set(g["home"]) | set(g["away"]) | set(prior))
    ix = {t: i for i, t in enumerate(teams)}
    n, k = len(g), len(teams)
    X = np.zeros((n, k + 1))
    X[np.arange(n), g["home"].map(ix).values] = 1.0
    X[np.arange(n), g["away"].map(ix).values] = -1.0
    X[:, -1] = 1.0 - g["neutral"].values
    p = np.array([prior.get(t, 0.0) for t in teams] + [0.0])
    y = g["line"].values - HOME0 * X[:, -1] - X @ p             # what the prior does not explain
    A = X.T @ (wts[:, None] * X) + lam * np.eye(k + 1)
    A[-1, -1] += 4.0                                            # the home edge moves slowly off HOME0
    d = np.linalg.solve(A, X.T @ (wts * y))
    return {t: float(p[i] + d[i]) for t, i in ix.items()}, float(HOME0 + d[-1])


def _closing(season: int) -> dict:
    """A season's closing market view: its last PRIOR_WEEKS weeks of lines, lightly shrunk."""
    key = ("closing", season)
    if key not in _CACHE:
        s = _lines()
        g = s[(s["season"] == season) & s["played"]]
        if not len(g):
            _CACHE[key] = {}
        else:
            g = g[g["week"] > g["week"].max() - PRIOR_WEEKS]
            _CACHE[key] = _solve(g, np.ones(len(g)), {}, 0.5)[0]
    return _CACHE[key]


def ratings(season, week) -> dict | None:
    """{r: {team: points}, home: H, n: games used, through_week} from the closing lines of the
    season's games PLAYED before `week`; None before MIN_GAMES of them exist. As-of by
    construction: a game of `week` or later is never read, whatever the file holds."""
    try:
        season, week = int(season), int(week)
    except (TypeError, ValueError):
        return None
    key = (season, week)
    if key not in _CACHE:
        out = None
        try:
            s = _lines()
            g = s[(s["season"] == season) & (s["week"] < week) & s["played"]]
            if len(g) >= MIN_GAMES:
                prior = {t: PRIOR_RHO * v for t, v in _closing(season - 1).items()}
                last = int(g["week"].max())
                wts = 0.5 ** ((last - g["week"].values) / HALF_LIFE)
                r, h = _solve(g, wts, prior, RIDGE)
                out = {"r": r, "home": h, "n": int(len(g)), "through_week": last}
        except Exception:
            out = None
        _CACHE[key] = out
    return _CACHE[key]


def weight(week) -> float:
    """The share of the gap the term takes in a given week: MARKET_W in the first half, 0 after."""
    try:
        return float(MARKET_W) if int(week) <= MARKET_LAST_WEEK else 0.0
    except (TypeError, ValueError):
        return 0.0


def game_market(home: str, away: str, season, week, components: dict, w: float | None = None) -> dict:
    """The market term for one game, from the prediction's own pieces (home-positive, summing to
    the margin). Always returns the dict; pts is 0.0 when the term does not apply. `w` overrides
    the week rule (the test uses it to price a weight on every week)."""
    none = {"pts": 0.0, "applies": False}
    w = weight(week) if w is None else float(w)
    if not w or not components:
        return none
    m = ratings(season, week)
    if not m or home not in m["r"] or away not in m["r"]:
        return none
    hfa = float(components.get("hfa", 0.0) or 0.0)
    implied = m["r"][home] - m["r"][away] + (m["home"] if abs(hfa) > 1e-9 else 0.0)   # no home edge on a neutral field
    ours = float(sum(float(components.get(k, 0.0) or 0.0) for k in STRENGTH_KEYS))
    raw = w * (implied - ours)
    pts = float(np.clip(raw, -MARKET_CAP, MARKET_CAP))
    return {"pts": round(pts, 2), "applies": True, "capped": bool(abs(raw) > MARKET_CAP),
            "implied": round(implied, 1), "ours": round(ours, 1),
            "home_rating": round(m["r"][home], 1), "away_rating": round(m["r"][away], 1),
            "home_edge": round(m["home"], 1) if abs(hfa) > 1e-9 else 0.0,
            "through_week": m["through_week"], "weight": w, "cap": MARKET_CAP}


def table(season, week) -> list:
    """[{team, rating, rank}] best first, for display; [] when there is no rating yet."""
    m = ratings(season, week)
    if not m:
        return []
    r = sorted(m["r"].items(), key=lambda kv: -kv[1])
    cur = set(_lines().query("season == @season")[["home", "away"]].values.ravel()) if season else set()
    r = [kv for kv in r if not cur or kv[0] in cur]
    return [{"team": t, "rating": round(v, 1), "rank": i + 1} for i, (t, v) in enumerate(r)]


# ── the standing test ───────────────────────────────────────────────
def _asof_frame(first: int, last: int) -> pd.DataFrame:
    s = _lines()
    s = s[s["season"].between(first, last) & s["played"]].copy()
    imp = []
    for g in s.itertuples():
        m = ratings(g.season, g.week)
        imp.append(np.nan if not m or g.home not in m["r"] or g.away not in m["r"]
                   else m["r"][g.home] - m["r"][g.away] + m["home"] * (1 - g.neutral))
    s["implied"] = imp
    return s.dropna(subset=["implied"])


def _test(first: int, last: int, replica: str | None, replay: str | None):
    se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))
    d = _asof_frame(first, last)
    e = (d["implied"] - d["result"]).abs() - (d["line"] - d["result"]).abs()
    print(f"{first}-{last}, {len(d)} games with a rating (half-life {HALF_LIFE}, ridge {RIDGE}, prior {PRIOR_RHO})")
    print(f"1. rating alone misses by {(d['implied'] - d['result']).abs().mean():.3f}; the week's line by "
          f"{(d['line'] - d['result']).abs().mean():.3f}  ({e.mean():+.3f} ± {se(e):.3f})  | "
          + " ".join(f"wk{a}-{b} {e[d['week'].between(a, b)].mean():+.3f}" for a, b in ((2, 4), (5, 9), (10, 18))))
    mv, y = (d["line"] - d["implied"]).values, (d["result"] - d["line"]).values
    b = np.polyfit(mv, y, 1); r = y - np.polyval(b, mv)
    print(f"2. the week's move (sd {mv.std():.2f}): result − line on it {b[0]:+.3f} ± {np.sqrt(r.var(ddof=2) / ((mv - mv.mean()) ** 2).sum()):.3f}  | "
          + " ".join(f"fading {th}+: {int((np.sign(-mv * y)[np.abs(mv) >= th] > 0).sum())}-{int((np.sign(-mv * y)[np.abs(mv) >= th] < 0).sum())}" for th in (1.0, 2.5, 4.0)))
    if replica and Path(replica).exists():          # columns: game_id, season, week, margin, line, pred
        p = pd.read_parquet(replica)
        p["away"] = p["game_id"].str.split("_").str[2].replace(_RELOCATED); p["home"] = p["game_id"].str.split("_").str[3].replace(_RELOCATED)
        p = p.merge(d[["season", "week", "home", "away", "implied"]], on=["season", "week", "home", "away"])
        p = p[p["season"].between(first, last) & p["margin"].notna() & p["line"].notna()]
        e0 = (p["pred"] - p["margin"]).abs()
        print(f"3. blended into the engine replica, {len(p)} games (replica alone {e0.mean():.3f}, line {(p['line'] - p['margin']).abs().mean():.3f}):")
        for w in (0.25, 0.5, 0.75, 1.0):
            m = p["pred"] + w * (p["implied"] - p["pred"]); ch = (m - p["margin"]).abs() - e0
            by = [ch[p["season"] == yr].mean() for yr in sorted(p["season"].unique())]
            ed, cv = m - p["line"], p["margin"] - p["line"]
            print(f"   weight {w:.2f}: {ch.mean():+.3f} ± {se(ch):.3f} | better in {sum(v < 0 for v in by)} of {len(by)} seasons | "
                  + " ".join(f"wk{a}-{b_} {ch[p['week'].between(a, b_)].mean():+.3f} ± {se(ch[p['week'].between(a, b_)]):.3f}" for a, b_ in ((2, 9), (10, 13), (14, 18)))
                  + f" | vs the line {int((np.sign(ed * cv) > 0).sum())}-{int((np.sign(ed * cv) < 0).sum())}")
    if replay and Path(replay).exists():            # replay_season.py output: one row per game with c_* pieces
        q = pd.read_parquet(replay)
        q = q[q["actual"].notna() & q["spread_line"].notna()].copy()
        season = int(str(q["game_id"].iloc[0]).split("_")[0]) if "game_id" in q.columns else last
        comp = [c for c in q.columns if c.startswith("c_") and c != "c_market"]
        base = q[comp].sum(axis=1)                                  # the margin without the term
        e0 = (base - q["actual"]).abs()
        flat = np.array([game_market(g.home, g.away, season, g.week, {c[2:]: getattr(g, c) for c in comp}, w=MARKET_W)["pts"] for g in q.itertuples()])
        chf = (base + flat - q["actual"]).abs() - e0
        print(f"4. {season} replay, {len(q)} games, {MARKET_W} on every week: " + " | ".join(
            f"wk{a}-{b_} {chf[q['week'].between(a, b_)].mean():+.3f} ± {se(chf[q['week'].between(a, b_)]):.3f}" for a, b_ in ((2, MARKET_LAST_WEEK), (MARKET_LAST_WEEK + 1, 18)) if q["week"].between(a, b_).sum() > 2))
        q["mk"] = [game_market(g.home, g.away, season, g.week, {c[2:]: getattr(g, c) for c in comp})["pts"] for g in q.itertuples()]
        ch = (base + q["mk"] - q["actual"]).abs() - e0
        ed0, ed1, cv = base - q["spread_line"], base + q["mk"] - q["spread_line"], q["actual"] - q["spread_line"]
        print(f"   the rule (weeks 2-{MARKET_LAST_WEEK} only): {ch.mean():+.3f} ± {se(ch):.3f} | moves {q['mk'].abs().mean():.2f} avg, "
              f"{q['mk'].abs().max():.2f} max, capped {int((q['mk'].abs() >= MARKET_CAP - 1e-9).sum())} | vs the line "
              f"{int((np.sign(ed1 * cv) > 0).sum())}-{int((np.sign(ed1 * cv) < 0).sum())} with, {int((np.sign(ed0 * cv) > 0).sum())}-{int((np.sign(ed0 * cv) < 0).sum())} without | "
              f"flips {int((np.sign(ed1) != np.sign(ed0)).sum())} | distance to the line {ed1.abs().mean():.2f} with, {ed0.abs().mean():.2f} without")


if __name__ == "__main__":
    import argparse
    import sys
    try:                                               # the report prints − and ±; a piped Windows
        sys.stdout.reconfigure(encoding="utf-8")       # console (cp1252) cannot encode them
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Market ratings from the closing lines already posted")
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--week", type=int, default=None, help="ratings as of this week (lines of earlier weeks only)")
    ap.add_argument("--test", action="store_true", help="the standing test: rating vs line vs result, the weekly move, blends")
    ap.add_argument("--seasons", type=int, nargs=2, default=[2011, 2025])
    ap.add_argument("--replica", default=None, help="parquet of engine-replica predictions (game_id, season, week, margin, line, pred)")
    ap.add_argument("--replay", default=None, help="replay_<season>.parquet from replay_season.py")
    a = ap.parse_args()
    if a.test:
        _test(a.seasons[0], a.seasons[1], a.replica, a.replay)
    else:
        s = _lines()
        season = a.season or int(s["season"].max())
        week = a.week or int(s[(s["season"] == season) & s["played"]]["week"].max()) + 1
        m = ratings(season, week)
        print(f"market ratings, {season} as of week {week}: " + (f"{m['n']} games through week {m['through_week']}, home edge {m['home']:.2f}" if m else "not enough lines yet"))
        for row in table(season, week):
            print(f"  {row['rank']:>2}. {row['team']:<4} {row['rating']:+.1f}")
