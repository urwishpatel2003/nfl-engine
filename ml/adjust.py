"""
ml/adjust.py  —  opponent-adjusted team unit ratings from play-by-play
======================================================================
Raw EPA/play flatters teams that faced soft schedules. This adjusts each team's
offensive and defensive pass/rush EPA for the quality of opponents faced, using an
alternating-least-squares fit (the same idea as an SRS / ridge rating):

    epa(play) ≈ league_avg + off_rating[posteam] + def_rating[defteam]

Fit off/def ratings by alternating conditional means until convergence, re-centering
each to mean 0 every pass. The result is the team's opponent-adjusted contribution to
EPA/play — offense: higher = better; defense: lower (more negative) = better (suppresses
EPA), matching the "EPA allowed" convention used by the matchup engine.

Feeds matchup_engine.team_units() so the 2025-performance component of every prediction
is schedule-adjusted rather than raw.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).parent.parent / "data" / "raw"

_ADJ_CACHE = {}

# Ridge prior on each rating, in PLAYS: a team's rating is its residual mean over (n + λ)
# plays, i.e. shrunk toward 0 as if λ league-average plays had been observed. Two jobs:
#   1. IDENTIFIABILITY early in a season. After week 1 every team has faced exactly one
#      opponent, so off[t] and def[opp] enter the same game and cannot be told apart. The
#      unregularised alternating fit put the whole deviation on the offense and left every
#      defense at exactly 0.0 (all 32 logos stacked on the EPA map's centre). With a
#      symmetric ridge the fixed point splits an unidentifiable deviation evenly — "we
#      cannot tell who caused it, so credit both halves" — which is the honest answer.
#   2. Mild shrinkage of a full season (~600 pass plays → ~6%), so extremes are tempered.
LAMBDA_PLAYS = 40


def adjusted_unit_epa(season: int, iters: int = 15) -> dict:
    """{team: {off_pass, off_rush, def_pass, def_rush, off_all, def_all, off_sack, def_sack, off_psucc, def_psucc}} opponent-adjusted
    EPA/play (ridge-regularised alternating least squares, see LAMBDA_PLAYS). `*_all` is the
    same fit over every pass AND run play — the team's overall EPA/play, which weights the
    phases by how often the team actually ran each (the mean of the two splits would not),
    for the combined offense-vs-defense view of the Unit EPA Map."""
    if season in _ADJ_CACHE:
        return _ADJ_CACHE[season]
    p = RAW / f"pbp_{season}.parquet"
    if not p.exists():
        return {}
    d = pd.read_parquet(p)
    d = d[(d["week"] <= 18) & d["epa"].notna() & d["posteam"].notna() & d["defteam"].notna()]

    out = {}
    pass_plays = d[d["play_type"] == "pass"]
    kinds = [("pass", pass_plays), ("rush", d[d["play_type"] == "run"]),
             ("all", d[d["play_type"].isin(["pass", "run"])])]
    if "sack" in d.columns:
        # "sack": the EPA a pass play loses to a sack (0 on every other pass play), so the
        # fitted rating is points per pass play given up to sacks — off_sack + = an offence
        # that avoids them, def_sack − = a defence that gets them (ml/matchup_engine W_SACK)
        kinds.append(("sack", pass_plays.assign(epa=np.where(pass_plays["sack"].fillna(0) == 1, pass_plays["epa"], 0.0))))
    if "success" in d.columns:
        # "psucc": pass SUCCESS RATE (1 when the play kept the offence on schedule, 0 when not),
        # fitted exactly like EPA — off_psucc + = an offence that stays on schedule through the
        # air (ml/matchup_engine W_PASS_SUCCESS)
        ps = pass_plays[pass_plays["success"].notna()]
        kinds.append(("psucc", ps.assign(epa=ps["success"].astype(float))))
    for kind, sub in kinds:
        if sub.empty:
            continue
        lg = float(sub["epa"].mean())
        off_g = {t: g for t, g in sub.groupby("posteam")}
        def_g = {t: g for t, g in sub.groupby("defteam")}
        teams = sorted(set(off_g) | set(def_g))
        o = {t: 0.0 for t in teams}
        de = {t: 0.0 for t in teams}
        for _ in range(max(iters, 30)):                      # ridge converges a little slower
            for t, g in off_g.items():                       # offense given current defenses
                o[t] = float((g["epa"] - lg - g["defteam"].map(de)).sum() / (len(g) + LAMBDA_PLAYS))
            mo = float(np.mean(list(o.values())))
            for t in o:
                o[t] -= mo
            for t, g in def_g.items():                       # defense given current offenses
                de[t] = float((g["epa"] - lg - g["posteam"].map(o)).sum() / (len(g) + LAMBDA_PLAYS))
            md = float(np.mean(list(de.values())))
            for t in de:
                de[t] -= md
        for t in teams:
            rec = out.setdefault(t, {})
            rec[f"off_{kind}"] = round(o.get(t, 0.0), 4)     # + = good offense
            rec[f"def_{kind}"] = round(de.get(t, 0.0), 4)    # − = good defense (suppresses EPA)
    _ADJ_CACHE[season] = out
    return out


if __name__ == "__main__":
    import sys
    yr = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
    adj = adjusted_unit_epa(yr)
    df = pd.DataFrame(adj).T
    df["net_off"] = df["off_pass"] + df["off_rush"]
    df["net_def"] = df["def_pass"] + df["def_rush"]
    print(f"\nOpponent-adjusted units {yr} — best offenses (net off EPA):")
    print(df.sort_values("net_off", ascending=False).head(6)[["off_pass", "off_rush", "net_off"]].round(3).to_string())
    print(f"\nBest defenses (net def EPA allowed, lower=better):")
    print(df.sort_values("net_def").head(6)[["def_pass", "def_rush", "net_def"]].round(3).to_string())
