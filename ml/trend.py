"""
ml/trend.py  —  the PFF week-to-week trend as a term of the margin
====================================================================
Input:  data/processed/pff_trend_teams.parquet  (pff_trend.py, built at the weekly PFF pull
        from the dated snapshots; ships with the deploy). The row used is each team's OVERALL
        grade `trend`: the stretch since the previous pull recovered from two season-to-date
        grades, minus the season grade before it (grade points, unclipped — a ranking device,
        see pff_trend.py).
Output: game_trend(home, away, season, week) → points added to the HOME margin for that game.

        pts = clip(TREND_PTS × (home trend − away trend), ±TREND_CAP)

Applied in dashboard/server._predict_scheduled (the one path every page uses for a scheduled
game) as its own component, "trend", carried whole like injuries / scheme / context, so the
matchup breakdown, the slate card and the frozen ledger all show exactly what it did.

WIRED ON THE OWNER'S CALL (2026-11-10: "i want to wire it in ... make the wired in numbers stand
out"), NOT on established evidence. What existed that day: `python pff_trend.py --test` on the
25 games of weeks 8-9 — next week's actual-minus-closing-line on the trend difference, slope
+0.142 ± 0.092 pts per grade point (t +1.5), 17-8 backing the better trend. The results-based
version of the idea (last three games vs the season) added nothing over 2021-25 (t +0.9).

So the two constants are deliberately conservative judgment calls, not fits:
  TREND_PTS 0.07  half the measured slope — an estimate 1.5 standard errors from zero on two
                  weeks is shrunk, not taken at face value. At 0.142 Vikings at Packers in
                  week 10 (trend gap 51) would have moved 7 points on one week of grades.
  TREND_CAP 2.0   the most one game may move. It was 1.5 from the wiring (week 10: mean |gap| 18
                  grade points → 1.3 pts before the cap, binding on 4 of 14 games) until
                  2026-11-24, when the OWNER raised it to 2.0 ("increase it to 2") after reading
                  the Model record tile (16-11 with the term, 15-12 without, error −0.113 ± 0.207
                  on 27 games). Not a measurement: the same day's tests said the opposite way —
                  slope +0.058 ± 0.072 on 46 games (below TREND_PTS), the step is mostly that
                  game's margin-vs-line (r 0.69), which over 4,285 games of 2006-25 predicts
                  nothing (48.5%), and the part the score does not explain is 24-22. He was told;
                  the tile decides. Week 12: six games were at the old cap, five move further.
Guards:
  - only the week RIGHT AFTER the snapshot (week == through_week + 1): a trend is one stretch
    old; if a pull is skipped the term switches itself off instead of running on stale grades
  - a team with no game in the newest stretch (bye) has no trend → 0 for that team

The standing check lives on the Model record page (ml/calibrate.ledger_stats → "trend"): every
frozen ledger row stores the component, so the board is re-graded WITH and WITHOUT it each week
— error, record against the line, and the record of the picks it flipped. Re-run
`python pff_trend.py --test` at every pull as well. If the with/without numbers do not favour
it over a real sample, set TREND_PTS to 0.0 (the component then reads 0 everywhere).
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
PATH = ROOT / "data" / "processed" / "pff_trend_teams.parquet"

# OFF since 2026-11-30 (owner: "turn it off"), by the standing rule above. After week 12 the Model
# record tile read 19-20 with the term against 22-17 without over 41 graded games, the picks it
# flipped 2-5, and the error was worse with it (8.77 vs 8.67, +0.093 ± 0.19). Week 12 alone: 3-9
# with, 7-5 without — it flipped four picks (KC, DEN, NYG, CLE) and all four lost; the cap raise
# to 2.0 changed no side. It was 0.07 from 2026-11-10. The same day's earlier tests had already
# said why: the step is mostly that game's margin against the spread (r 0.69), which predicts
# nothing over 20 seasons. Do not switch it back on without new evidence AND the owner's word.
TREND_PTS = 0.0           # margin points per grade point of (home trend − away trend); 0 = the term is off
TREND_CAP = 2.0           # most one game may move, points (1.5 until 2026-11-24 — see docstring)
TREND_CAT = "grades_overall"

_CACHE = None             # cleared by dashboard/server.clear_caches after a refresh / upload


def team_trends() -> dict | None:
    """{season, through_week, prev_week, by_team: {team: trend or None}} from the trend table,
    None when the table is absent (a server that never received a pull)."""
    global _CACHE
    if _CACHE is None:
        out = {}
        try:
            if PATH.exists():
                t = pd.read_parquet(PATH)
                t = t[t["cat"] == TREND_CAT]
                if len(t):
                    out = {"season": int(t["season_yr"].iloc[0]), "through_week": int(t["through_week"].iloc[0]),
                           "prev_week": int(t["prev_week"].iloc[0]),
                           "by_team": {r.team: (None if pd.isna(r.trend) else float(r.trend)) for r in t.itertuples()}}
        except Exception:
            out = {}
        _CACHE = out
    return _CACHE or None


def game_trend(home: str, away: str, season, week) -> dict:
    """The trend term for one scheduled game. Always returns the dict; pts is 0.0 when the term
    does not apply (no table, another season, not the week after the snapshot, both on a bye)."""
    none = {"pts": 0.0, "applies": False}
    t = team_trends()
    try:
        season, week = int(season), int(week)
    except (TypeError, ValueError):
        return none
    if not t or TREND_PTS == 0 or season != t["season"] or week != t["through_week"] + 1:
        return none
    h, a = t["by_team"].get(home), t["by_team"].get(away)
    if h is None and a is None:
        return none
    raw = TREND_PTS * ((h or 0.0) - (a or 0.0))
    pts = float(np.clip(raw, -TREND_CAP, TREND_CAP))
    return {"pts": round(pts, 2), "applies": True, "capped": bool(abs(raw) > TREND_CAP),
            "home": None if h is None else round(h, 1), "away": None if a is None else round(a, 1),
            "through_week": t["through_week"], "prev_week": t["prev_week"],
            "per_point": TREND_PTS, "cap": TREND_CAP}
