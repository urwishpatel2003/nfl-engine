"""
ml/dvoa.py  —  FTN's DVOA: a display table and one small term of the unit phase
================================================================================
Input:  data/processed/ftn_dvoa.parquet  (fetch_ftn_dvoa.py, from the owner's FTN subscription;
        licensed like the PFF tables — git-ignored, ships inside the deploy). One row per team:
        total / weighted / offense / defense / special-teams DVOA in percent with ranks, games
        played, and last season's final numbers as the prior.
Output: table()       the frame for the pages (League Stats columns, the Matchup card)
        profile(team) one team's numbers + ranks for the Matchup card
        z_dvoa(teams) the model input: WEIGHTED total DVOA, blended with last season's final
                      weighted DVOA by g/(g+K) (ml.current.k_games — the same blend every unit
                      gets), z-scored over the 32 teams. None when the table is absent or from
                      another season, and the term is then 0 everywhere.

WHY IT IS IN THE MODEL (ml/matchup_engine.W_DVOA, 2026-11-24, owner: "chase the 0.02"). DVOA
measures what our own opponent-adjusted units measure (their margins correlate 0.92), so the
gain is small — but it is the one outside rating that helped in EVERY season when priced:
  feature-screen frame, 2021-25, 1,359 games, added to the engine's results inputs:
      weighted DVOA −0.025 ± 0.024 MAE, better in 5 of 5 seasons (total −0.021, 4 of 5)
  engine replica (the units' results half at the engine's own weights), same games:
      W 0.5 −0.013 ± 0.006 · W 1.0 −0.021 ± 0.011 · W 2.0 −0.028 ± 0.018 · W 3.0 −0.030 ± 0.023,
      5 of 5 seasons up to W 3; free-fit coefficient t +2.9; 2026 weeks 1-11 (fitted on 2021-25
      only) −0.029 ± 0.031 at W 1.0
  and it moves the unit margin TOWARD the closing line (−0.061 ± 0.010 at W 1.0).
What it is NOT: an edge on the spread. Over 2003-25 (5,967 games) following DVOA against the
closing line is 50.8%, and special-teams / defence DVOA added alone made things worse.
All of it measured on DVOA exactly as published after each week (FTN's "as of week X" archive,
2002-2025, data/raw/ftn_dvoa_asof.csv; scratchpad dvoa/dvoa_test.py and dvoa_price.py).

A weekly pull keeps it current (fetch_ftn_dvoa.py, with the PFF pull). A stale table still
carries a season-to-date rating, so the term keeps running on it; the pages show the week the
numbers run through.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PATH = ROOT / "data" / "processed" / "ftn_dvoa.parquet"

_CACHE = None             # cleared by dashboard/server.clear_caches after a refresh / deploy


def table() -> pd.DataFrame | None:
    """The DVOA table indexed by team, or None when no pull has reached this machine."""
    global _CACHE
    if _CACHE is None:
        try:
            _CACHE = pd.read_parquet(PATH).set_index("team") if PATH.exists() else False
        except Exception:
            _CACHE = False
    return None if _CACHE is False else _CACHE


def profile(team: str) -> dict | None:
    """One team's DVOA numbers for the Matchup card (percent; defense is better when negative)."""
    t = table()
    if t is None or team not in t.index:
        return None
    r = t.loc[team]
    f = lambda c: None if c not in r.index or pd.isna(r[c]) else float(r[c])
    k = lambda c: None if c not in r.index or pd.isna(r[c]) else int(r[c])
    return {"season": int(r["season"]), "through_week": k("through_week"), "w_l": str(r.get("w_l") or ""),
            "total": {"v": f("total"), "rank": k("total_rank")}, "weighted": {"v": f("wtotal"), "rank": k("wtotal_rank")},
            "off": {"v": f("off"), "rank": k("off_rank")}, "def": {"v": f("def"), "rank": k("def_rank")},
            "st": {"v": f("st"), "rank": k("st_rank")}, "past_sched": f("past_sched"), "future_sched": f("future_sched")}


def z_dvoa(teams) -> pd.Series | None:
    """Blended weighted DVOA as a z-score over `teams` (higher = better team). None when the
    table is missing or belongs to another season than the one in progress."""
    t = table()
    if t is None or "wtotal" not in t.columns:
        return None
    try:
        from ml.current import state, k_games
        st = state()
        if int(t["season"].iloc[0]) != int(st["season"]):
            return None
        K = float(k_games())
    except Exception:
        return None
    cur = pd.to_numeric(t["wtotal"], errors="coerce").reindex(teams)
    pri = pd.to_numeric(t.get("prior_wtotal"), errors="coerce").reindex(teams) if "prior_wtotal" in t.columns else pd.Series(np.nan, index=teams)
    g = pd.to_numeric(t["games"], errors="coerce").reindex(teams).fillna(0.0)
    w = g / (g + K)
    pri = pri.fillna(cur)                                  # no prior on file: the current number stands
    cur = cur.fillna(pri)
    b = w * cur + (1 - w) * pri
    if b.notna().sum() < 20:
        return None
    b = b.fillna(b.mean())
    sd = float(b.std())
    return (b - b.mean()) / sd if sd > 1e-9 else b * 0.0
