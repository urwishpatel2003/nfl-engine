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
  K_GAMES  how many games of evidence last season is worth — w = g/(g+K) is the rule every
           in-season view uses (power rankings, unit EPA, League Stats, matchup units).
           Harness: the one that set it (ml/current docstring): blend season-to-date point
           differential with the prior season's, predict the next game's margin, MAE.
  HFA      the flat home-field points in that same harness (the engine's per-team
           team_hfa averages ~2; this is the league constant the blend harness assumes).
The engine-level dials (QB-out penalty scale, PFF dial, roster-talent prior) cannot be
replayed over 2021-25 — no PFF history, no injury replay — so they stay on the manual 2026
replay harness (scratchpad wf_qb.py, see memory) and are not in this job.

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
HFA_CURRENT = 2.0           # league-average of ml/squad.team_hfa (the harness's flat constant)
STREAK_TO_ADOPT = 2         # consecutive weekly runs the rule must clear before it would adopt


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
    from ml.current import K_GAMES
    s = _games()
    cur_season = int(s["season"].max())
    through = int(s.loc[s["season"] == cur_season, "week"].max())
    d = predictions(s, K_GRID, HFA_GRID)
    hist = d["season"] < cur_season
    cur = d["season"] == cur_season
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    vegas = {"hist": float((d.loc[hist, "vegas"] - d.loc[hist, "actual"]).abs().mean()),
             "cur": float((d.loc[cur, "vegas"] - d.loc[cur, "actual"]).abs().mean()) if cur.any() else np.nan}
    rows = []
    dials = [("K_GAMES", K_GAMES, [(f"K{K}|H{HFA_CURRENT}", K) for K in K_GRID]),
             ("HFA", HFA_CURRENT, [(f"K{K_GAMES}|H{h}", h) for h in HFA_GRID])]
    for dial, current, cands in dials:
        base = f"K{K_GAMES}|H{HFA_CURRENT}"
        for col, value in cands:
            h = _compare(d, col, base, hist)
            c = _compare(d, col, base, cur)
            clears = (bool(h["diff"] < -h["se"]) and bool(c["diff"] < -c["se"])) if (h["n"] and c["n"]) else False
            rows.append({"run_at": run_at, "season": cur_season, "through_week": through, "dial": dial,
                         "candidate": float(value), "current": float(current), "is_current": float(value) == float(current),
                         "mae_hist": h["mae"], "diff_hist": h["diff"], "se_hist": h["se"], "n_hist": h["n"],
                         "mae_cur": c["mae"], "diff_cur": c["diff"], "se_cur": c["se"], "n_cur": c["n"],
                         "vegas_hist": vegas["hist"], "vegas_cur": vegas["cur"], "clears": clears})
    out = pd.DataFrame(rows)
    if write:
        old = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame()
        if len(old):                                       # one run per (season, through_week): a re-run replaces it
            old = old[~((old["season"] == cur_season) & (old["through_week"] == through))]
        pd.concat([old, out], ignore_index=True).to_parquet(OUT, index=False)
    # ── report ───────────────────────────────────────────────────────
    log(f"calibration {cur_season} through week {through}: {int(hist.sum())} games 2021-{cur_season - 1}, "
        f"{int(cur.sum())} this season · Vegas MAE {vegas['hist']:.2f} / {vegas['cur']:.2f}")
    for dial, current, _ in dials:
        sub = out[out["dial"] == dial]
        log(f"  {dial} (current {current:g}):  candidate   MAE 2021-{cur_season - 1}   MAE {cur_season}   Δ hist ± se     Δ {cur_season} ± se")
        for r in sub.itertuples():
            mark = " <-- clears both blocks" if r.clears else ("   (current)" if r.is_current else "")
            log(f"    {r.candidate:>9g}   {r.mae_hist:7.3f}   {r.mae_cur:7.3f}   {r.diff_hist:+.3f} ± {r.se_hist:.3f}   "
                f"{r.diff_cur:+.3f} ± {r.se_cur:.3f}{mark}")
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
    runs = sorted(hist["run_at"].unique())
    last = hist[hist["run_at"] == runs[-1]]
    for dial in last["dial"].unique():
        sub = last[last["dial"] == dial]
        curr = sub[sub["is_current"]].iloc[0]
        best = sub.sort_values("mae_cur").iloc[0]
        cleared = sub[sub["clears"]]
        pick = cleared.sort_values("mae_cur").iloc[0] if len(cleared) else None
        streak = 0
        if pick is not None:                               # consecutive runs (newest first) that cleared this candidate
            for r in reversed(runs):
                row = hist[(hist["run_at"] == r) & (hist["dial"] == dial) & (hist["candidate"] == pick["candidate"])]
                if len(row) and bool(row["clears"].iloc[0]):
                    streak += 1
                else:
                    break
        would_adopt = pick is not None and streak >= STREAK_TO_ADOPT
        if pick is None:
            text = (f"keep {curr['current']:g} — no candidate beats it beyond noise on both blocks "
                    f"(best this season {best['candidate']:g}, Δ {best['diff_cur']:+.2f} ± {best['se_cur']:.2f})")
        elif would_adopt:
            text = (f"WOULD ADOPT {pick['candidate']:g} (cleared {streak} runs running: Δ 2021-{int(pick['season']) - 1} "
                    f"{pick['diff_hist']:+.2f} ± {pick['se_hist']:.2f}, Δ {int(pick['season'])} {pick['diff_cur']:+.2f} ± {pick['se_cur']:.2f}) — not applied")
        else:
            text = (f"watch {pick['candidate']:g} — clears both blocks this run ({streak} of {STREAK_TO_ADOPT} needed)")
        out.append({"dial": dial, "current": float(curr["current"]), "best_cur": float(best["candidate"]),
                    "candidate": float(pick["candidate"]) if pick is not None else None, "streak": int(streak),
                    "would_adopt": bool(would_adopt), "text": text, "run_at": runs[-1],
                    "season": int(curr["season"]), "through_week": int(curr["through_week"])})
    return out


if __name__ == "__main__":
    run()
