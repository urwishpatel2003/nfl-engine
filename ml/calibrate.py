"""
ml/calibrate.py  —  weekly self-measurement of the model's blend dials (report only)
=================================================================================
"Can the model re-tune its blends off this season?" Mechanically yes; honestly, only with a
rule that knows how noisy one season is. This job re-measures the blend dials every week on
the FULL walk-forward history (2021 → the current season to date), compares every candidate
with the setting in use, and reports a verdict. It never changes a dial: the adoption rule
below says what it WOULD do, and the owner decides (ml/current's docstring: "re-run the
measurement before moving it again; do not set a fixed split").

Dials measured here (the ones a walk-forward over past seasons can price):
  K_GAMES_LATE  the same K for the games of week 10 on (ml/current.k_games), measured on those
           weeks only; K_GAMES is measured on weeks 1-9 only since the rule became two-part.
  K_GAMES  how many games of evidence last season is worth — w = g/(g+K) is the rule every
           in-season view uses (power rankings, unit EPA, League Stats, matchup units).
           Harness: the one that set it (ml/current docstring): blend season-to-date point
           differential with the prior season's, predict the next game's margin, MAE.
  HFA      the flat home-field points in that same harness (the engine's per-team
           team_hfa averages ml.squad.HFA; this is the league constant the blend harness assumes).
The engine-level dials (QB-out penalty scale, PFF dial, roster-talent prior) cannot be
replayed over 2021-25 — no PFF history, no injury replay — so they stay on the manual 2026
replay harness (scratchpad wf_qb.py, see memory) and are not in this job.

Dials measured on the FROZEN LEDGER (since 2026-11-05 every pre-kickoff row carries the
prediction's pieces — dashboard `components` + the calibration factor — so the two biggest
in-game dials can be re-priced on the record of what was actually on the board):
  TALENT_W    ml/matchup_engine raw_margin = 0.55·roster-talent + 0.45·unit-matchup.
  CAL_MARGIN  the market calibration that shrinks everything but home field (final = hfa +
              cal·(raw − hfa)), 0.80 as fitted.
These have ONE block (this season's frozen rows, from LEDGER_MIN_N graded games on), so the
rule is stricter: beat the current setting by more than one standard error in
STREAK_LEDGER consecutive weekly runs. Also reported from the ledger, as statistics not
dials: the home lean (mean actual − predicted margin of every frozen row) and, for weeks
graded against a pinned contest sheet, the LINE MOVE — the live book at the Saturday lock
vs the Wednesday contest number — with the cover rate of following the move.

Adoption rule (REPORTED, NOT APPLIED): a candidate "would be adopted" when, on BOTH blocks
(2021-25 and the current season to date), its MAE beats the current setting's by more than
the standard error of the paired per-game difference, in two consecutive weekly runs. One
block is not enough (a season is ~135 games: ±0.3 pts of MAE noise, and K=4-6 differ by
0.01 over five seasons), and one run is not enough (a single week can flip a marginal call).

Output: data/processed/calibration.parquet — one row per (run, dial, candidate), appended
each run; refresh-managed on the volume (the server's log is the one the page shows).
/api/calibration serves the latest run + the verdict streaks; the Model record page draws it.

CLI: python -m ml.calibrate           (prints the table; also what the refresh calls)
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = PROC / "calibration.parquet"

HIST_FROM = 2021            # first season of the historical block (prior season 2020 exists)
K_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 15]
HFA_GRID = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0]
from ml.squad import HFA as HFA_CURRENT     # the engine's league constant (team_hfa = this + a shrunken
                                            # per-team deviation); 2.0 → 1.5 by the owner on 2026-11-10
STREAK_TO_ADOPT = 2         # consecutive weekly runs the rule must clear before it would adopt

# ── ledger dials (one block: this season's frozen record) ─────────────
TALENT_W_CURRENT = 0.55     # ml/matchup_engine: raw_margin = 0.55·roster + 0.45·units
TALENT_GRID = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
CAL_GRID = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1]     # current = the override in ml/matchup_engine when set, else the rows' median
LEDGER_MIN_N = 40           # graded frozen rows with components before the ledger dials report
STREAK_LEDGER = 3           # one block only → a longer streak before "would adopt"
_UNIT_KEYS = ("base", "pass", "sack", "success", "dvoa", "rush", "st", "coaching")   # "sack", "success" since 2026-11-11
_TALENT_KEYS = ("roster", "defres")   # the roster-talent half; "defres" (its defence part following results) since 2026-12-08
_REST_KEYS = ("injuries", "lineup", "scheme", "context", "trend", "market")   # carried whole; "trend" since 2026-11-10
#                           (ml/trend.py), "market" since 2026-12-02 (ml/market.py, live in weeks 2-9 only)


def _market_share(comps: pd.Series, week: pd.Series) -> pd.Series:
    """Per frozen row, the share of any CHANGE in the strength pieces that the market term gives
    back. The term is weight x (market number - our strength number), so re-pricing roster talent
    or the units by d moves it by -weight x d: a candidate dial is damped by that share in the
    weeks the term is live. 0 for rows written before it was wired (no "market" piece), for
    week 10 on (weight 0) and for a row frozen at the cap (it stays at the cap)."""
    from ml.market import weight as _mw, MARKET_CAP
    return pd.Series([(_mw(w) if "market" in c and abs(float(c.get("market") or 0.0)) < MARKET_CAP - 0.005 else 0.0)
                      for c, w in zip(comps, week)], index=comps.index, dtype=float)


def _ledger_games() -> pd.DataFrame:
    """Frozen-before-kickoff ledger rows that carry the prediction's pieces, joined to the final
    score, with the UNCALIBRATED talent and unit margins recovered: the stored components are
    cal·0.55·(roster − hfa) and cal·0.45·(units), so R = roster/(cal·0.55), U = units/(cal·0.45)."""
    from ml.ledger import load
    empty = pd.DataFrame(columns=["game_id", "season", "week", "actual", "pred", "hfa", "R", "U", "rest", "cal"])
    try:
        l = load()
    except Exception:
        return empty
    if not len(l) or "components" not in l.columns:
        return empty
    l = l[l["components"].notna() & pd.to_numeric(l["cal"], errors="coerce").notna()].copy()
    if not len(l):
        return empty
    s = pd.read_parquet(RAW / "schedules.parquet", columns=["game_id", "home_score", "away_score"]).dropna()
    l = l.merge(s, on="game_id")
    if not len(l):
        return empty
    comps = l["components"].map(lambda x: json.loads(x) if isinstance(x, str) else {})
    get = lambda k: comps.map(lambda c: float(c.get(k, 0.0) or 0.0))
    cal = pd.to_numeric(l["cal"], errors="coerce").replace(0, np.nan)
    out = pd.DataFrame({"game_id": l["game_id"], "season": l["season"].astype(int), "week": l["week"].astype(int),
                        "actual": (l["home_score"] - l["away_score"]).astype(float),
                        "pred": pd.to_numeric(l["pred_margin"], errors="coerce"),
                        "hfa": get("hfa"), "cal": cal,
                        "R": sum(get(k) for k in _TALENT_KEYS) / (cal * TALENT_W_CURRENT),
                        "U": sum(get(k) for k in _UNIT_KEYS) / (cal * (1 - TALENT_W_CURRENT)),
                        "rest": sum(get(k) for k in _REST_KEYS),
                        "mshare": _market_share(comps, l["week"])})
    return out.dropna(subset=["R", "U", "actual"])


def ledger_predictions(l: pd.DataFrame, ws: list, cals: list, cal_cur: float) -> pd.DataFrame:
    """Candidate margins rebuilt from the pieces: W{w} re-weights talent vs units at the current
    calibration; C{c} re-calibrates at the current talent weight. W0.55 == C{cal_cur} == the board."""
    d = l.copy()
    cur = d["cal"] * (TALENT_W_CURRENT * d["R"] + (1 - TALENT_W_CURRENT) * d["U"])     # the strength part as frozen
    keep = 1.0 - (d["mshare"] if "mshare" in d.columns else 0.0)    # the market term hands back its share of a change
    for w in ws:
        d[f"W{w}"] = d["hfa"] + cur + keep * (d["cal"] * (w * d["R"] + (1 - w) * d["U"]) - cur) + d["rest"]
    for c in cals:
        d[f"C{c}"] = d["hfa"] + cur + keep * (c * (TALENT_W_CURRENT * d["R"] + (1 - TALENT_W_CURRENT) * d["U"]) - cur) + d["rest"]
    return d


def _with_without(w: pd.DataFrame) -> dict:
    """The same graded games with a piece (`pred`) and without it (`without`): error, record
    against the line they were graded on, and the picks the piece flipped."""
    line = pd.to_numeric(w["vegas_spread"], errors="coerce")
    res, sw, so = np.sign(w["actual"] - line), np.sign(w["pred"] - line), np.sign(w["without"] - line)
    okw, oko = (res != 0) & (sw != 0) & line.notna(), (res != 0) & (so != 0) & line.notna()
    flip = okw & oko & (sw != so)
    dd = (w["pred"] - w["actual"]).abs() - (w["without"] - w["actual"]).abs()
    return {"n": int(len(w)),
            "mae_with": round(float((w["pred"] - w["actual"]).abs().mean()), 2),
            "mae_without": round(float((w["without"] - w["actual"]).abs().mean()), 2),
            "diff": round(float(dd.mean()), 3),
            "se": round(float(dd.std(ddof=1) / np.sqrt(len(dd))), 3) if len(dd) > 1 else None,
            "ats_with_w": int((okw & (sw == res)).sum()), "ats_with_n": int(okw.sum()),
            "ats_without_w": int((oko & (so == res)).sum()), "ats_without_n": int(oko.sum()),
            "flips_n": int(flip.sum()), "flips_w": int((flip & (sw == res)).sum())}


def ledger_stats() -> dict:
    """Statistics (not dials) off the frozen ledger: how many rows carry pieces, the home lean,
    and the line move on contest-graded weeks (live book at lock − pinned contest number, home
    perspective: > 0 = the market moved toward the home side after the sheet was set)."""
    from ml.ledger import load
    out = {"n_components": 0, "min_n": LEDGER_MIN_N}
    try:
        l = load()
    except Exception:
        return out
    if not len(l):
        return out
    s = pd.read_parquet(RAW / "schedules.parquet", columns=["game_id", "home_score", "away_score"]).dropna()
    g = l.merge(s, on="game_id")
    g["actual"] = g["home_score"] - g["away_score"]
    g["pred"] = pd.to_numeric(g["pred_margin"], errors="coerce")
    if "components" in g.columns:
        out["n_components"] = int(g["components"].notna().sum())
    f = g.dropna(subset=["pred"])
    if len(f) > 1:
        res = f["actual"] - f["pred"]
        out["home_lean"] = {"n": int(len(f)), "mean": round(float(res.mean()), 2),
                            "se": round(float(res.std(ddof=1) / np.sqrt(len(f))), 2)}
    # The PFF trend term (ml/trend.py, wired on the owner's call 2026-11-10 on two weeks of
    # evidence): every row stores what it added, so the same board is graded with and without
    # it — error, record against the line it was graded on, and the picks it flipped.
    if "components" in g.columns:
        comps = g["components"].map(lambda x: json.loads(x) if isinstance(x, str) else {})
        tp = comps.map(lambda c: float(c.get("trend", 0.0) or 0.0))
        w = g[(tp != 0) & g["pred"].notna()].copy()
        if len(w):
            w["without"] = w["pred"] - tp[w.index]
            out["trend"] = _with_without(w)
        # weeks whose rows were lost (ml.ledger.baseline): the tile as it read then + the games since
        from ml.ledger import baseline as _baseline
        _b = _baseline(int(g["season"].max())) if len(g) else None
        if _b and _b.get("trend"):
            w2 = g[(tp != 0) & g["pred"].notna() & (g["week"] > int(_b["through_week"]))].copy()
            new = None
            if len(w2):
                w2["without"] = w2["pred"] - tp[w2.index]
                new = _with_without(w2)
            out["trend"] = _pool(_b["trend"], new)
        # The DVOA term (ml/matchup_engine.W_DVOA, 2026-11-24): the stored component is what it added
        dvp = comps.map(lambda c: float(c.get("dvoa", 0.0) or 0.0))
        wd = g[(dvp != 0) & g["pred"].notna()].copy()
        if len(wd):
            wd["without"] = wd["pred"] - dvp[wd.index]
            out["dvoa"] = _with_without(wd)
        # The market term (ml/market.py, wired 2026-12-02, live in weeks 2-9 only): the stored
        # component is what it added, so the same board is graded with and without it
        mkp = comps.map(lambda c: float(c.get("market", 0.0) or 0.0))
        wm = g[(mkp != 0) & g["pred"].notna()].copy()
        if len(wm):
            wm["without"] = wm["pred"] - mkp[wm.index]
            out["market"] = _with_without(wm)
        # Defence follows results (ml/matchup_engine.DEF_FOLLOW, owner's call 2026-12-08): the stored
        # component is what it added (after the calibration factor); in weeks 2-9 the market term
        # hands part of it back
        dfp = comps.map(lambda c: float(c.get("defres", 0.0) or 0.0))
        wf = g[(dfp != 0) & g["pred"].notna()].copy()
        if len(wf):
            wf["without"] = wf["pred"] - (1.0 - _market_share(comps[wf.index], wf["week"])) * dfp[wf.index]
            out["defres"] = _with_without(wf)
        # The calibration override (ml/matchup_engine.CAL_MARGIN_OVERRIDE, owner's call 2026-11-23):
        # rows written under it carry the measured factor too, so the same board is re-priced at
        # the measured factor — only roster talent and the units scale, the rest is carried whole.
        cm = pd.to_numeric(g.get("cal_measured"), errors="coerce") if "cal_measured" in g.columns else pd.Series(np.nan, index=g.index)
        cu = pd.to_numeric(g["cal"], errors="coerce")
        scaled = comps.map(lambda c: sum(float(c.get(k, 0.0) or 0.0) for k in _TALENT_KEYS + _UNIT_KEYS))
        ov = g[cm.notna() & cu.notna() & ((cu - cm).abs() > 0.005) & g["pred"].notna()].copy()
        if len(ov):
            keep = 1.0 - _market_share(comps[ov.index], ov["week"])   # weeks 2-9: the market term gives part of it back
            ov["without"] = ov["pred"] - keep * scaled[ov.index] * (1 - cm[ov.index] / cu[ov.index])
            out["cal"] = dict(_with_without(ov), used=round(float(cu[ov.index].median()), 2),
                              measured=round(float(cm[ov.index].median()), 2))
    if "market_spread" in g.columns:
        m = g[g["market_spread"].notna() & g["vegas_spread"].notna() &
              ~g["line_source"].isin(["live", "nflverse"])].copy()
        if len(m):
            m["move"] = pd.to_numeric(m["market_spread"], errors="coerce") - pd.to_numeric(m["vegas_spread"], errors="coerce")
            m = m[m["move"].abs() >= 0.5]                           # a real move, not a half-point of noise
            cover_home = m["actual"] - m["vegas_spread"]           # > 0 the home side covers the contest number
            push = cover_home == 0
            follow_home = m["move"] > 0
            follow_win = ((follow_home & (cover_home > 0)) | (~follow_home & (cover_home < 0))) & ~push
            ours_home = m["ats_pick"] == m["home"]
            agree = ours_home == follow_home
            ours_win = ((ours_home & (cover_home > 0)) | (~ours_home & (cover_home < 0))) & ~push
            out["line_move"] = {"n": int((~push).sum()), "follow_w": int(follow_win.sum()),
                                "follow_l": int(((~push) & ~follow_win).sum()),
                                "agree_n": int((agree & ~push).sum()), "agree_w": int((agree & ours_win).sum()),
                                "against_n": int((~agree & ~push).sum()), "against_w": int((~agree & ours_win).sum()),
                                "mean_abs_move": round(float(m["move"].abs().mean()), 2)}
    try:                                                # line move: the lost weeks as they read then + the games since
        from ml.ledger import baseline as _baseline
        _b = _baseline(int(g["season"].max())) if len(g) else None
        if _b and _b.get("line_move") and "market_spread" in g.columns:
            lm = dict(_b["line_move"])
            m2 = g[g["market_spread"].notna() & g["vegas_spread"].notna() & ~g["line_source"].isin(["live", "nflverse"])
                   & (g["week"] > int(_b["through_week"]))].copy()
            if len(m2):
                m2["move"] = pd.to_numeric(m2["market_spread"], errors="coerce") - pd.to_numeric(m2["vegas_spread"], errors="coerce")
                m2 = m2[m2["move"].abs() >= 0.5]
                ch = m2["actual"] - m2["vegas_spread"]; push = ch == 0; fh = m2["move"] > 0
                fw = ((fh & (ch > 0)) | (~fh & (ch < 0))) & ~push
                oh = m2["ats_pick"] == m2["home"]; ag = oh == fh
                ow = ((oh & (ch > 0)) | (~oh & (ch < 0))) & ~push
                n0 = lm["n"]
                lm["mean_abs_move"] = round((lm["mean_abs_move"] * n0 + float(m2["move"].abs().sum())) / max(1, n0 + len(m2)), 2)
                lm["n"] += int((~push).sum()); lm["follow_w"] += int(fw.sum()); lm["follow_l"] += int(((~push) & ~fw).sum())
                lm["agree_n"] += int((ag & ~push).sum()); lm["agree_w"] += int((ag & ow).sum())
                lm["against_n"] += int((~ag & ~push).sum()); lm["against_w"] += int((~ag & ow).sum())
            out["line_move"] = lm
    except Exception:
        pass
    return out


def _pool(b: dict, new: dict | None) -> dict:
    """A with/without tile carried over from before the ledger loss (`b`, as it read then) plus
    the games graded since (`new`): counts add, errors are game-weighted, the standard error
    is pooled from the two variances."""
    if not new:
        return dict(b)
    n0, n1 = int(b["n"]), int(new["n"]); n = n0 + n1
    wm = lambda k: round((b[k] * n0 + new[k] * n1) / n, 2)
    var = ((b.get("se") or 0.0) ** 2 * n0 * n0 + (new.get("se") or 0.0) ** 2 * n1 * n1) / (n * n)
    out = {"n": n, "mae_with": wm("mae_with"), "mae_without": wm("mae_without"),
           "diff": round((b["diff"] * n0 + new["diff"] * n1) / n, 3), "se": round(float(np.sqrt(var)), 3)}
    for k in ("ats_with_w", "ats_with_n", "ats_without_w", "ats_without_n", "flips_n", "flips_w"):
        out[k] = int(b[k]) + int(new[k])
    return out


def _games() -> pd.DataFrame:
    s = pd.read_parquet(RAW / "schedules.parquet")
    s = s[(s["game_type"].str.upper() == "REG") & s["home_score"].notna() & (s["season"] >= HIST_FROM - 1)].copy()
    s["margin"] = s["home_score"] - s["away_score"]
    return s.sort_values(["season", "week", "gameday"])


def _season_pd(s: pd.DataFrame, season: int) -> pd.Series:
    g = s[s["season"] == season]
    h = pd.DataFrame({"t": g["home_team"], "pd_": g["margin"]})
    a = pd.DataFrame({"t": g["away_team"], "pd_": -g["margin"]})
    return pd.concat([h, a]).groupby("t")["pd_"].mean()


def predictions(s: pd.DataFrame, ks: list, hfas: list) -> pd.DataFrame:
    """One row per game 2021+: actual margin, Vegas line, and the harness prediction for
    every (K, HFA) candidate — prior weeks of the season only, prior season as the prior."""
    rows = []
    for season in sorted(x for x in s["season"].unique() if x >= HIST_FROM):
        prior = _season_pd(s, season - 1)
        g = s[s["season"] == season]
        for wk in sorted(g["week"].unique()):
            past = g[g["week"] < wk]
            cur = pd.concat([pd.DataFrame({"t": past["home_team"], "pd_": past["margin"]}),
                             pd.DataFrame({"t": past["away_team"], "pd_": -past["margin"]})])
            gp = cur.groupby("t")["pd_"].agg(["mean", "count"]) if len(cur) else pd.DataFrame(columns=["mean", "count"])
            for _, game in g[g["week"] == wk].iterrows():
                rec = {"season": int(season), "week": int(wk), "actual": float(game["margin"]),
                       "vegas": float(game["spread_line"]) if pd.notna(game["spread_line"]) else np.nan}
                def bl(t, K):
                    gm, n = (gp.loc[t, "mean"], gp.loc[t, "count"]) if t in gp.index else (0.0, 0)
                    w = n / (n + K)
                    return w * gm + (1 - w) * prior.get(t, 0.0)
                for K in ks:
                    base = bl(game["home_team"], K) - bl(game["away_team"], K)
                    for h in hfas:
                        rec[f"K{K}|H{h}"] = base + h
                rows.append(rec)
    return pd.DataFrame(rows)


def _compare(d: pd.DataFrame, cand: str, base: str, mask: pd.Series) -> dict:
    """MAE of the candidate on `mask`, and the paired per-game |err| difference vs the base
    (negative = candidate better) with its standard error."""
    x = d[mask]
    if not len(x):
        return {"mae": np.nan, "diff": np.nan, "se": np.nan, "n": 0}
    ec = (x[cand] - x["actual"]).abs()
    eb = (x[base] - x["actual"]).abs()
    dd = ec - eb
    return {"mae": float(ec.mean()), "diff": float(dd.mean()),
            "se": float(dd.std(ddof=1) / np.sqrt(len(dd))) if len(dd) > 1 else np.nan, "n": int(len(dd))}


def run(log=print, write: bool = True) -> pd.DataFrame:
    """Measure both dials, append this run to the log, print the table, return this run's rows."""
    from ml.current import K_GAMES, K_GAMES_LATE, LATE_FROM_WEEK
    s = _games()
    cur_season = int(s["season"].max())
    through = int(s.loc[s["season"] == cur_season, "week"].max())
    d = predictions(s, K_GRID, HFA_GRID)
    # The rule in use is two-part since 2026-11-10 (ml/current.k_games): K_GAMES for the games of
    # weeks 1-9, K_GAMES_LATE from week 10. Each K is measured on ITS OWN weeks against its own
    # setting, and home field against the rule as it actually runs.
    late = d["week"] >= LATE_FROM_WEEK
    everything = pd.Series(True, index=d.index)
    for hh in HFA_GRID:
        d[f"RULE|H{hh}"] = np.where(late, d[f"K{K_GAMES_LATE}|H{hh}"], d[f"K{K_GAMES}|H{hh}"])
    hist = d["season"] < cur_season
    cur = d["season"] == cur_season
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    vegas = {"hist": float((d.loc[hist, "vegas"] - d.loc[hist, "actual"]).abs().mean()),
             "cur": float((d.loc[cur, "vegas"] - d.loc[cur, "actual"]).abs().mean()) if cur.any() else np.nan}
    rows = []
    kc = [(f"K{K}|H{HFA_CURRENT}", K) for K in K_GRID]
    dials = [("K_GAMES", K_GAMES, kc, f"K{K_GAMES}|H{HFA_CURRENT}", ~late),
             ("K_GAMES_LATE", K_GAMES_LATE, kc, f"K{K_GAMES_LATE}|H{HFA_CURRENT}", late),
             ("HFA", HFA_CURRENT, [(f"RULE|H{h}", h) for h in HFA_GRID], f"RULE|H{HFA_CURRENT}", everything)]
    for dial, current, cands, base, wk_mask in dials:
        for col, value in cands:
            h = _compare(d, col, base, hist & wk_mask)
            c = _compare(d, col, base, cur & wk_mask)
            clears = (bool(h["diff"] < -h["se"]) and bool(c["diff"] < -c["se"])) if (h["n"] and c["n"]) else False
            rows.append({"run_at": run_at, "season": cur_season, "through_week": through, "dial": dial,
                         "candidate": float(value), "current": float(current), "is_current": float(value) == float(current),
                         "mae_hist": h["mae"], "diff_hist": h["diff"], "se_hist": h["se"], "n_hist": h["n"],
                         "mae_cur": c["mae"], "diff_cur": c["diff"], "se_cur": c["se"], "n_cur": c["n"],
                         "vegas_hist": vegas["hist"], "vegas_cur": vegas["cur"], "clears": clears, "season_only": False})
    # ── the frozen-ledger dials: one block, stricter streak ──────────
    lg = _ledger_games()
    lg = lg[lg["season"] == cur_season] if len(lg) else lg
    ledger_dials = []
    if len(lg) >= LEDGER_MIN_N:
        from ml.matchup_engine import CAL_MARGIN_OVERRIDE
        # the setting in use: the owner's override when one is set (rows written before it are
        # re-priced at it like at any other candidate), else the factor the rows ran at
        cal_cur = round(float(CAL_MARGIN_OVERRIDE if CAL_MARGIN_OVERRIDE is not None else lg["cal"].median()), 2)
        ld = ledger_predictions(lg, TALENT_GRID, sorted(set(CAL_GRID) | {cal_cur}), cal_cur)
        all_ = pd.Series(True, index=ld.index)
        ledger_dials = [("TALENT_W", TALENT_W_CURRENT, [(f"W{w}", w) for w in TALENT_GRID], f"W{TALENT_W_CURRENT}"),
                        ("CAL_MARGIN", cal_cur, [(f"C{c}", c) for c in sorted(set(CAL_GRID) | {cal_cur})], f"C{cal_cur}")]
        vl = float((ld["pred"] - ld["actual"]).abs().mean())   # the board as graded, for scale
        for dial, current, cands, base in ledger_dials:
            for col, value in cands:
                c = _compare(ld, col, base, all_)
                rows.append({"run_at": run_at, "season": cur_season, "through_week": through, "dial": dial,
                             "candidate": float(value), "current": float(current), "is_current": float(value) == float(current),
                             "mae_hist": np.nan, "diff_hist": np.nan, "se_hist": np.nan, "n_hist": 0,
                             "mae_cur": c["mae"], "diff_cur": c["diff"], "se_cur": c["se"], "n_cur": c["n"],
                             "vegas_hist": np.nan, "vegas_cur": vl, "clears": bool(c["diff"] < -c["se"]) if c["n"] else False,
                             "season_only": True})
    out = pd.DataFrame(rows)
    if write:
        old = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame()
        if len(old):                                       # one run per (season, through_week): a re-run replaces it
            old = old[~((old["season"] == cur_season) & (old["through_week"] == through))]
        pd.concat([old, out], ignore_index=True).to_parquet(OUT, index=False)
    # ── report ───────────────────────────────────────────────────────
    log(f"calibration {cur_season} through week {through}: {int(hist.sum())} games 2021-{cur_season - 1}, "
        f"{int(cur.sum())} this season · Vegas MAE {vegas['hist']:.2f} / {vegas['cur']:.2f}")
    for dial, current, *_ in dials:
        sub = out[out["dial"] == dial]
        log(f"  {dial} (current {current:g}):  candidate   MAE 2021-{cur_season - 1}   MAE {cur_season}   Δ hist ± se     Δ {cur_season} ± se")
        for r in sub.itertuples():
            mark = " <-- clears both blocks" if r.clears else ("   (current)" if r.is_current else "")
            log(f"    {r.candidate:>9g}   {r.mae_hist:7.3f}   {r.mae_cur:7.3f}   {r.diff_hist:+.3f} ± {r.se_hist:.3f}   "
                f"{r.diff_cur:+.3f} ± {r.se_cur:.3f}{mark}")
    if ledger_dials:
        log(f"  frozen ledger {cur_season}: {len(lg)} graded rows with pieces · board MAE {vl:.2f}")
        for dial, current, _, _ in ledger_dials:
            sub = out[out["dial"] == dial]
            log(f"  {dial} (current {current:g}, ledger only):  candidate   MAE {cur_season}   Δ ± se")
            for r in sub.itertuples():
                mark = " <-- clears (season block)" if r.clears else ("   (current)" if r.is_current else "")
                log(f"    {r.candidate:>9g}   {r.mae_cur:7.3f}   {r.diff_cur:+.3f} ± {r.se_cur:.3f}{mark}")
    else:
        log(f"  frozen ledger dials: collecting — {len(lg)} of {LEDGER_MIN_N} graded rows with pieces")
    for v in verdicts(out if not write else None):
        log(f"  verdict {v['dial']}: {v['text']}")
    return out


def verdicts(latest: pd.DataFrame | None = None) -> list:
    """Per dial: best candidate on the current season, whether it clears the noise rule on both
    blocks, and the streak of consecutive runs it has cleared — 'would adopt' at STREAK_TO_ADOPT."""
    hist = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame()
    if latest is not None:
        hist = pd.concat([hist, latest], ignore_index=True)
    if hist.empty:
        return []
    out = []
    if "season_only" not in hist.columns:                 # logs written before the ledger dials existed
        hist["season_only"] = False
    hist["season_only"] = hist["season_only"].fillna(False).astype(bool)
    runs = sorted(hist["run_at"].unique())
    last = hist[hist["run_at"] == runs[-1]]
    for dial in last["dial"].unique():
        sub = last[last["dial"] == dial]
        curr = sub[sub["is_current"]].iloc[0]
        season_only = bool(curr["season_only"])
        need = STREAK_LEDGER if season_only else STREAK_TO_ADOPT
        blocks = "the season block" if season_only else "both blocks"
        best = sub.sort_values("mae_cur").iloc[0]
        cleared = sub[sub["clears"]]
        pick = cleared.sort_values("mae_cur").iloc[0] if len(cleared) else None
        streak = 0
        if pick is not None:                               # consecutive runs (newest first) that cleared this candidate
            for r in reversed(runs):
                row = hist[(hist["run_at"] == r) & (hist["dial"] == dial) & (hist["candidate"] == pick["candidate"])]
                # a run made under a DIFFERENT setting compared against another base: it cannot
                # count toward the streak of a candidate measured against today's setting
                if len(row) and bool(row["clears"].iloc[0]) and float(row["current"].iloc[0]) == float(curr["current"]):
                    streak += 1
                else:
                    break
        would_adopt = pick is not None and streak >= need
        if pick is None and not int(curr["n_cur"] or 0):
            text = (f"keep {curr['current']:g} — none of its games played yet this season "
                    f"(2021-{int(curr['season']) - 1}: best {sub.sort_values('mae_hist').iloc[0]['candidate']:g})")
        elif pick is None:
            text = (f"keep {curr['current']:g} — no candidate beats it beyond noise on {blocks} "
                    f"(best this season {best['candidate']:g}, Δ {best['diff_cur']:+.2f} ± {best['se_cur']:.2f})")
        elif would_adopt and season_only:
            text = (f"WOULD ADOPT {pick['candidate']:g} (cleared {streak} runs running on the frozen ledger: "
                    f"Δ {int(pick['season'])} {pick['diff_cur']:+.2f} ± {pick['se_cur']:.2f}, n={int(pick['n_cur'])}) — not applied")
        elif would_adopt:
            text = (f"WOULD ADOPT {pick['candidate']:g} (cleared {streak} runs running: Δ 2021-{int(pick['season']) - 1} "
                    f"{pick['diff_hist']:+.2f} ± {pick['se_hist']:.2f}, Δ {int(pick['season'])} {pick['diff_cur']:+.2f} ± {pick['se_cur']:.2f}) — not applied")
        else:
            text = (f"watch {pick['candidate']:g} — clears {blocks} this run ({streak} of {need} needed)")
        out.append({"dial": dial, "current": float(curr["current"]), "best_cur": float(best["candidate"]),
                    "candidate": float(pick["candidate"]) if pick is not None else None, "streak": int(streak),
                    "need": int(need), "season_only": season_only,
                    "would_adopt": bool(would_adopt), "text": text, "run_at": runs[-1],
                    "season": int(curr["season"]), "through_week": int(curr["through_week"])})
    return out


if __name__ == "__main__":
    run()
