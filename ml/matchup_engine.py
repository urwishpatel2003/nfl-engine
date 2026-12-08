"""
ml/matchup_engine.py  —  unit-vs-unit matchup engine
=====================================================
Predicts a game by matching every phase of both teams against each other:
offense (pass & rush) vs the opponent's defense (pass & rush), plus special teams
and coaching. Produces a differentiated score AND total (good offense vs bad
defense = high scoring), and the opponent adjustments that shape each player's line.

team_units()  — per-team 2025 phase ratings (league-relative), the shared basis:
    off_pass, off_rush   : offensive EPA/play passing & rushing
    def_pass, def_rush    : EPA/play ALLOWED (negative = good defense)
    pace                  : offensive plays / game
    pass_rate             : offensive pass share
    pf, pa                : points for / against per game
    st                    : special-teams net (FG% + return/coverage), points/game
    coaching              : multi-year coaching score

project_game() — combine them into each team's expected points via a
points-for/against blend refined by the pass/rush unit matchups, pace, ST,
coaching and home field.

The margin is anchored to the roster-talent rating (ml.squad) so the matchup never
contradicts the power rankings; the unit model shapes the TOTAL and player stats.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).parent.parent / "data" / "raw"
PROC = Path(__file__).parent.parent / "data" / "processed"

_UNITS = None
W25_MAX = 0.40       # max weight on 2025 performance (so 2026 talent is always >= 60%)
PPG_SCALE = 4.5      # points/game per unit-talent z-score

# Margin calibration. The raw roster+unit margin ranks teams well but spreads them far too wide.
# Fitted against the 76 games of the 2026 schedule that already carry Vegas lines: raw model
# margin has sd 7.66 vs the market's 4.62 (ratio 1.66) and regresses as model = 1.45*market-0.47
# — yet correlates at r=0.88. So the ORDER is right and only the SCALE is wrong; shrinking it
# cuts MAE vs the market from 3.47 to 1.85 pts and reorders nothing. (Symptom that prompted this:
# DET projected 13.9 wins and was 5-13 pts too big in all four of its priced games.)
#
# Applied to the strength differential ONLY, leaving home field at full weight — scaling the whole
# margin drags HFA down with it and leaves a -0.65 pt home bias, vs +0.20 when HFA is held out.
#
# 0.60 makes model dispersion match the market exactly on those games. Raw MAE alone would prefer
# 0.52, but weeks 1-4 lines run 0.851x a full season's spread dispersion (pooled 2021-25), so the
# full-season-equivalent factor is 0.52/0.851 = 0.61. The two routes agree; 0.60 sits between them.
# Re-fit with scratch fit_k2-style sweep if the roster model's own dispersion ever changes.
#
# IN-SEASON IT DID CHANGE, so the constant is now the FALLBACK only. Once results blend into
# the units the raw margins are far less over-dispersed (week 3 of 2026: model sd 6.4 vs
# market 5.4, ratio 1.20 — not 1.66), and a fixed 0.60 then over-shrinks: calibrated sd 3.8,
# NARROWER than the market, so a 10-pt favorite read as 5 and the underdog gained 3 points
# it had not earned (KC at MIA: units said KC by 11.6, page said 5.0 and Miami 23).
# margin_calibration() measures the ratio market sd / raw model sd over this season's priced
# regular-season games (pooled, all weeks so far incl. the upcoming one), clipped to
# [CAL_MIN, 1.0]. Same derivation as the constant — match the market's scale — just re-done
# on every refresh instead of once in August.
MARGIN_CALIBRATION = 0.60          # fallback while fewer than CAL_MIN_GAMES priced games exist
# OWNER'S OVERRIDE (2026-11-23, "wire it at 0.9 and deploy"): the factor in use is 0.9, not the
# measured ratio (0.77 that week) — the board's gaps are deliberately WIDER than the market's.
# What it rests on: the Model record card re-priced the 41 frozen rows of weeks 9-11 and every
# factor above 0.77 missed by less (0.9: -0.38 +- 0.13); favourites had beaten the line by 3.3
# +- 1.6 in weeks 7-10 and 2.9 +- 2.8 in week 11 even as the books widened (average line 4.9 ->
# 8.5); over 20 seasons a weeks 7-11 favourites run carries into weeks 12-18 (corr +0.46; the
# seven hot seasons stayed +1.4 against the line, all seasons +0.6). What it does NOT rest on:
# the 134-game season replay, where 0.9 is flat (+0.04 +- 0.07 miss, no gain in the record;
# worse in weeks 2-6, better in weeks 7-10), and 2025, which was hot mid-season and reversed.
# So it is a bet that favourites keep beating adjusted lines, sized at the cheap end (1.0-1.1
# cleared the card too). Applies only when a measured ratio exists (never over the fallback).
# The measured ratio still rides along (`margin_measured` -> ledger `cal_measured`) and the
# Model record card grades every game with and without the override (`ledger_stats()["cal"]`).
# Set to None to go back to the measured ratio; revisit before week 1 of next season.
# RE-BASED 0.9 -> 0.85 on 2026-11-24, same board width: the DVOA term (W_DVOA below) widened the
# RAW margin by 6% (measured ratio 0.752 -> 0.709 on the same games), and a fixed factor does not
# absorb that the way the measured one does. 0.9 x 0.709 / 0.752 = 0.85 keeps the gaps exactly as
# wide as the 0.9 the owner chose; leaving 0.9 would have stretched his board a further 6% as a
# side effect of an unrelated change. Any later change to the raw margin's spread needs the same
# re-basing (compare `margin_measured` before and after).
# RE-BASED 0.85 -> 0.88 on 2026-12-08, same board width: the defence-follows-results piece
# (DEF_FOLLOW below) NARROWED the raw margin 3.3% (measured ratio 0.7212 -> 0.7456 on the same
# games; it pulls the roster half toward the units). 0.85 x 0.7456 / 0.7212 = 0.879; checked on
# the 175 replayed games: sd of the board 6.77 before, 6.57 with the term at 0.85, 6.76 at 0.88.
CAL_MARGIN_OVERRIDE = 0.88
CAL_MIN, CAL_MIN_GAMES = 0.50, 12
_CAL = None


def margin_calibration() -> float:
    return calibration()["margin"]


def calibration() -> dict:
    """{margin, total, total_mean}: market sd / raw model sd for margins AND totals over this
    season's priced games, clipped to [CAL_MIN, 1]; cached until refresh. Totals are scaled
    about the model's own mean total on those games (its mean is unbiased — week 3 of 2026:
    45.6 vs market 45.1 — but its spread is 1.5x the market's, so a 51-point projection was
    a 49 once the pass/rush nudges were put on the market's scale)."""
    global _CAL
    if _CAL is not None:
        return _CAL
    fallback = {"margin": MARGIN_CALIBRATION, "total": 1.0, "total_mean": None}
    try:
        from ml.current import state
        s = pd.read_parquet(RAW / "schedules.parquet")
        st = state()
        s = s[(s["season"] == st["season"]) & (s["game_type"].fillna("REG").str.upper() == "REG")
              & s["spread_line"].notna() & s["home_team"].notna() & s["away_team"].notna()]
        # upcoming games too (their lines exist); cap at the current week + 1
        wk_cap = (int(s[s["home_score"].notna()]["week"].max()) if s["home_score"].notna().any() else 0) + 1
        s = s[s["week"] <= wk_cap]
        raws, lines, tots, vtots = [], [], [], []
        for _, g in s.iterrows():
            r = _raw_project(g["home_team"], g["away_team"])
            if r is None:
                continue
            raws.append(r["raw_margin"] - r["hfa"])          # strength differential only (HFA held out)
            lines.append(float(g["spread_line"]))
            if pd.notna(g.get("total_line")):
                tots.append(r["total"]); vtots.append(float(g["total_line"]))
        if len(raws) < CAL_MIN_GAMES:
            _CAL = fallback
        else:
            sd_raw = float(np.std(raws)) or 1e-9
            out = {"margin": float(np.clip(np.std(lines) / sd_raw, CAL_MIN, 1.0)), "total": 1.0, "total_mean": None}
            out["margin_measured"] = out["margin"]
            if CAL_MARGIN_OVERRIDE is not None:
                out["margin"] = float(CAL_MARGIN_OVERRIDE)
            if len(tots) >= CAL_MIN_GAMES:
                sd_t = float(np.std(tots)) or 1e-9
                out["total"] = float(np.clip(np.std(vtots) / sd_t, CAL_MIN, 1.0))
                out["total_mean"] = float(np.mean(tots))
            _CAL = out
    except Exception:
        _CAL = fallback
    return _CAL


def _z(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 1e-9 else s * 0.0


def _squad_zunits() -> pd.DataFrame:
    """Per-team 2026 roster-talent phase z-scores (from ml.squad unit components)."""
    from ml.squad import squad_ratings
    _, g = squad_ratings(breakdown=True)
    z = g.apply(_z)
    out = pd.DataFrame(index=g.index)
    out["t_off_pass"] = _z(0.60 * z.qb + 0.25 * z.skill + 0.15 * z.ol)
    out["t_off_rush"] = _z(0.50 * z.skill + 0.50 * z.ol)
    out["t_def_pass"] = _z(0.55 * z.rush + 0.45 * z.cover)     # rush = pass rush
    out["t_def_rush"] = _z(0.60 * z.rush + 0.40 * z.cover)     # front-7 proxy for run D
    out["t_off"] = _z(0.5 * out.t_off_pass + 0.5 * out.t_off_rush)
    out["t_def"] = _z(0.5 * out.t_def_pass + 0.5 * out.t_def_rush)
    out["t_coach"] = z.coach
    return out


def _continuity() -> pd.DataFrame:
    """Per-team share of 2025 production still on the 2026 roster (offense & defense)."""
    p = pd.read_parquet(RAW / "pbp_2025.parquet")
    p = p[p["week"] <= 18]
    rost = pd.read_parquet(RAW / "rosters_2026.parquet")[["player_id", "team"]]

    # offense: pass attempts + targets + carries, by player & 2025 team
    ev = []
    ev.append(p[p.pass_attempt == 1][["passer_player_id", "posteam"]].rename(columns={"passer_player_id": "pid"}))
    ev.append(p[(p.pass_attempt == 1) & p.receiver_player_id.notna()][["receiver_player_id", "posteam"]].rename(columns={"receiver_player_id": "pid"}))
    ev.append(p[p.rush_attempt == 1][["rusher_player_id", "posteam"]].rename(columns={"rusher_player_id": "pid"}))
    off = pd.concat(ev).dropna(subset=["pid"]).assign(w=1).groupby(["pid", "posteam"], as_index=False)["w"].sum()
    off = off.merge(rost, left_on="pid", right_on="player_id", how="left")
    off["ret"] = off["team"] == off["posteam"]
    cont_off = off.assign(rw=off.w * off.ret).groupby("posteam").apply(
        lambda x: x.rw.sum() / max(1.0, x.w.sum()), include_groups=False)

    # defense: tackles/coverage credited to a defender, by player & 2025 team (defteam)
    tk = []
    for c in ["solo_tackle_1_player_id", "solo_tackle_2_player_id"]:
        if c in p.columns:
            tk.append(p[[c, "defteam"]].rename(columns={c: "pid"}))
    if tk:
        dfe = pd.concat(tk).dropna(subset=["pid"]).assign(w=1).groupby(["pid", "defteam"], as_index=False)["w"].sum()
        dfe = dfe.merge(rost, left_on="pid", right_on="player_id", how="left")
        dfe["ret"] = dfe["team"] == dfe["defteam"]
        cont_def = dfe.assign(rw=dfe.w * dfe.ret).groupby("defteam").apply(
            lambda x: x.rw.sum() / max(1.0, x.w.sum()), include_groups=False)
    else:
        cont_def = cont_off * 0 + 0.6
    return pd.DataFrame({"cont_off": cont_off, "cont_def": cont_def}).fillna(0.6)


# Unit-phase weights on the passing game. Until 2026-11-11 the phase added the offence's pass
# z and the defence's pass z with the same 0.8. Measured that day on a week-by-week replica of
# the results half of these units (scratchpad unit_weights.py: opponent-adjusted EPA/play, the
# g/(g+K) blend, z-scored; 1,359 games 2021-25, every candidate given the same two free numbers
# — home field and one overall scale — fitted leave-one-season-out):
#   a season-to-date pass DEFENCE predicts the next game about 0.3x as strongly as a pass
#   OFFENCE (free fit +0.31 +/- 0.44 per z against +1.08 +/- 0.54); cutting its weight to
#   0.6 / 0.4 / 0.2 / 0 changes MAE by -0.020 +/- 0.006 / -0.038 +/- 0.011 / -0.052 +/- 0.017 /
#   -0.061 +/- 0.024
#   how many points the OFFENCE loses to sacks is the stickiest piece of passing (per point of
#   season-to-date EPA it is worth 1.28 +/- 0.30 in the next margin against 0.59 +/- 0.08 for
#   the rest of the pass offence); adding its z at 0.2 / 0.4 / 0.6 changes MAE by -0.015 +/-
#   0.006 / -0.026 +/- 0.012 / -0.034 +/- 0.017. The sacks a DEFENCE gets predict nothing.
#   both at 0.4: -0.060 +/- 0.018, better in 2021-24, +0.009 in 2025; 2026 weeks 1-9 -0.022 +/-
#   0.064 (neutral). Rush weights measured flat and are unchanged.
# 0.4 / 0.4 is the middle of what was measured, not the optimum (the fit keeps improving toward
# pass defence 0) — the roster-talent half of z_def_pass could not be replayed, so the cut is
# deliberately partial. Idea from PFF's weekly data review (sack / negative-outcome charts).
# Injury deltas on the pass defence keep the full 0.8: that layer was tuned under it.
#
# W_PASS_SUCCESS (2026-11-11, same day): the offence's pass SUCCESS RATE as its own term. It came
# out of a screen of 150 candidate statistics built from six seasons of play-by-play and the
# pressure flags (screen_features.py: each added alone to these inputs, leave-one-season-out).
# Nothing cleared a strict bar on its own in that wide screen; the offence's success rates were
# the one family that helped in every season, so it was priced here on the engine replica, on
# top of the 0.4 / 0.4 above: + 0.4 x z(pass success) MAE -0.036 +/- 0.010 (better in all five
# seasons: -0.048 -0.041 -0.042 -0.038 -0.009), + 0.8 -0.061 +/- 0.019; 2026 weeks 1-9 neutral.
# EPA per play is driven by a few big plays; success rate is how often the offence stays on
# schedule, and it carries what EPA leaves out. The DEFENCE's success rate allowed measured
# +0.012 +/- 0.007 (worse) and is not used.
# Weight: with the term in, 0.6 against 0.4 is a further -0.014 +/- 0.005 and 0.8 a further
# -0.025 +/- 0.009, each in all five seasons; 0.6 is taken (the z it multiplies is already
# scaled by the performance weight, ~0.75 at mid-season, so the effective weight is ~0.45).
# The same pass priced the two other leads of the wide screen and left them out: the offence's
# sack RATE on top of sack EPA (-0.016 +/- 0.011) and the defence's interception rate
# (-0.007 +/- 0.006).
W_PASS_OFF = 0.8
W_PASS_DEF = 0.4
W_SACK = 0.4
W_PASS_SUCCESS = 0.6
# W_DVOA (2026-11-24, owner: "chase the 0.02"): FTN's WEIGHTED DVOA as one more piece of the unit
# phase — W_DVOA x z_dvoa per team (ml/dvoa.py: blended with last season's final by g/(g+K),
# z over the league, scaled by the performance weight like the sack and success terms; no
# roster-talent counterpart). It measures what our own units measure (corr 0.92), so it is a
# second opinion, not new information: on the engine replica (1,359 games 2021-25, leave-one-
# season-out) W 0.5 is −0.013 ± 0.006, 1.0 −0.021 ± 0.011, 2.0 −0.028 ± 0.018, 3.0 −0.030 ±
# 0.023 — better in all five seasons up to 3, and −0.029 ± 0.031 on 2026 weeks 1-11. 1.0 takes
# two thirds of what is there at the best ratio to its noise. Nothing against the spread
# (2003-25: 50.8%). The replica refits the overall scale; the engine does not, so the term
# widens the raw unit margin a little — the MEASURED calibration absorbs that, the fixed 0.9
# override does not — hence its re-basing 0.9 -> 0.85 the same day (note at CAL_MARGIN_OVERRIDE).
W_DVOA = 1.0
# DEF_FOLLOW (2026-12-08, owner: "Yes, wire it", after week 13 - Cowboys at Seahawks and Panthers at
# Vikings were toss-ups on the board against lines of 6.5 and 7 and finished 26 and 13; "better
# defenses don't get the credit"). The DEFENCE part of the roster-talent rating (def_team + rush +
# cover, 0.34 of the blend) follows what the defence has ALLOWED, by the same results weight as the
# units (g/(g+K), cap 0.8): shift = w x (results z on the talent part's own spread - talent part),
# results z = points allowed + opponent-adjusted pass and rush EPA allowed. Its own margin piece
# ("defres"), inside the calibrated part like the roster piece it corrects; the rankings pages still
# show the roster rating itself. Why: across teams the roster rating of a defence agrees with its
# results 0.65 (offence 0.84) - week 13: Cowboys 23rd on the rating, 32nd on results; Panthers 10th /
# 26th; Vikings 17th / 2nd - and per point of season scoring gap the line prices defence at 0.71 of
# offence (2021-25; 0.72 in 2026), results at 0.75, this model at 0.49 (0.56 with the term).
# Measured on the 2026 replay + frozen week 13 (175 games, scratchpad defup/deftal.py): miss -0.059
# +/- 0.051, cover 85-86 against 81-88, 6 picks flip and 5 win, 0.21 closer to the line; week 13
# Seahawks -0.3 -> +1.7, Vikings +0.3 -> +2.7 (both still picks on the underdog). NOT established:
# under 1.2 standard errors on one season and not replayable before 2026 (no PFF history) - the
# owner was told. The same treatment of the OFFENCE side is the generic "more results" effect
# (-0.033 +/- 0.062, away from the line) and was not taken. With/without tile on Model record
# (`ledger_stats()["defres"]`); set to 0.0 if it does not favour the term over a real sample.
# It narrows the raw margin, so the calibration override was re-based 0.85 -> 0.88 the same day
# (note there); with that, the 175 games read 86-85, 7 flips, 6 won, miss -0.055 +/- 0.050.
# Switching this off means re-basing back.
DEF_FOLLOW = 1.0
_DEF_TALENT = ("def_team", "rush", "cover")


def _def_follow(u: pd.DataFrame, pa_res: pd.Series, cw) -> pd.Series:
    """Per team, how far the defence part of the roster rating moves toward results, in the
    rating's own blend units (x RATING_SCALE x SPREAD_SCALE = points of roster margin)."""
    zero = pd.Series(0.0, index=u.index)
    if not DEF_FOLLOW or cw is None or not len(cw):
        return zero
    try:
        from ml.squad import squad_ratings, WEIGHTS
        out, _ = squad_ratings(breakdown=True)
        z = out.set_index("team").reindex(u.index)
        dtal = sum(WEIGHTS[k] * z[k] for k in _DEF_TALENT).fillna(0.0)
        dres = _z(_z(-pa_res.reindex(u.index)) - u["z25_def_pass"] - u["z25_def_rush"])   # good = high
        w = cw.reindex(u.index).fillna(0.0).clip(0, 0.8)
        return (DEF_FOLLOW * w * (dres * float(dtal.std(ddof=0)) - dtal)).fillna(0.0)
    except Exception:
        return zero


def team_units() -> pd.DataFrame:
    """Per-team 2025 phase ratings (offense pass/rush, defense pass/rush, ST, coaching)."""
    global _UNITS
    if _UNITS is not None:
        return _UNITS

    p = pd.read_parquet(RAW / "pbp_2025.parquet")
    p = p[p["week"] <= 18]
    plays = p[p["play_type"].isin(["pass", "run"]) & p["epa"].notna()].copy()
    pa, ru = plays[plays.play_type == "pass"], plays[plays.play_type == "run"]

    u = pd.DataFrame(index=sorted(set(plays.posteam.dropna())))
    # opponent-adjusted unit EPA (schedule-adjusted); falls back to raw means if unavailable.
    # IN-SEASON this is the CURRENT view (ml/current.py): this season's adjusted units shrunk
    # toward last season's by games played, so week-1 results nudge the units without
    # replacing a full season of evidence with one game.
    from ml.current import adjusted_units, weights as _cur_w, state as _cur_state
    adj = adjusted_units()
    _raw = {"off_pass": pa.groupby("posteam")["epa"].mean(),
            "off_rush": ru.groupby("posteam")["epa"].mean(),
            "def_pass": pa.groupby("defteam")["epa"].mean(),      # allowed (lower=better)
            "def_rush": ru.groupby("defteam")["epa"].mean()}
    if "success" in pa.columns:                                   # share of pass plays that stay on schedule
        _raw["off_psucc"] = pa[pa["success"].notna()].groupby("posteam")["success"].mean()
    if "sack" in pa.columns:                                      # EPA per pass play lost to sacks (higher = fewer)
        _raw["off_sack"] = pa.assign(v=np.where(pa["sack"].fillna(0) == 1, pa["epa"], 0.0)).groupby("posteam")["v"].mean()
    for col, rawvals in _raw.items():
        u[col] = (pd.Series({t: adj.get(t, {}).get(col) for t in u.index}).fillna(rawvals)
                  if adj else rawvals)
    gpg = plays.groupby("posteam")["game_id"].nunique()
    u["pace"] = plays.groupby("posteam").size() / gpg
    u["pass_rate"] = pa.groupby("posteam").size() / plays.groupby("posteam").size()

    # points for / against per game (from final scores) — last season, then blended with
    # this season's games by the same per-team weight
    cw = _cur_w()
    cst = _cur_state()

    def _pts(season):
        s = pd.read_parquet(RAW / "schedules.parquet")
        s = s[(s.season == season) & (s.game_type.str.upper() == "REG") & s.home_score.notna()]
        h = s.rename(columns={"home_team": "t", "home_score": "pf", "away_score": "pa"})[["t", "pf", "pa"]]
        a = s.rename(columns={"away_team": "t", "away_score": "pf", "home_score": "pa"})[["t", "pf", "pa"]]
        return pd.concat([h, a]).groupby("t").mean()
    pts = _pts(2025)
    u["pf"] = pts["pf"]; u["pa"] = pts["pa"]
    if len(cw) and cst["season"] != 2025:
        now = _pts(cst["season"]).reindex(u.index)
        w = cw.reindex(u.index).fillna(0.0)
        u["pf"] = w * now["pf"].fillna(u["pf"]) + (1 - w) * u["pf"]
        u["pa"] = w * now["pa"].fillna(u["pa"]) + (1 - w) * u["pa"]
        try:                                   # pace / pass rate from this season's plays, same blend
            pc = pd.read_parquet(RAW / f"pbp_{cst['season']}.parquet")
            pc = pc[pc["play_type"].isin(["pass", "run"]) & pc["epa"].notna() & (pc["week"] <= 18)]
            g2 = pc.groupby("posteam")["game_id"].nunique()
            pace2 = (pc.groupby("posteam").size() / g2).reindex(u.index)
            pr2 = (pc[pc.play_type == "pass"].groupby("posteam").size() / pc.groupby("posteam").size()).reindex(u.index)
            u["pace"] = w * pace2.fillna(u["pace"]) + (1 - w) * u["pace"]
            u["pass_rate"] = w * pr2.fillna(u["pass_rate"]) + (1 - w) * u["pass_rate"]
        except Exception:
            pass

    # special teams: FG make rate + return net, expressed as points/game vs average
    fg = p[p["play_type"] == "field_goal"]
    if "field_goal_result" in fg.columns and len(fg):
        fgm = fg.assign(made=(fg["field_goal_result"] == "made").astype(int)) \
            .groupby("posteam")["made"].mean()
        u["st"] = (fgm.reindex(u.index).fillna(fgm.mean()) - fgm.mean()) * 6.0
    else:
        u["st"] = 0.0

    # coaching: multi-year mean coaching score (down-weighted noise elsewhere)
    cp = PROC / "coaching_scores.parquet"
    if cp.exists():
        c = pd.read_parquet(cp)
        u["coaching"] = c[c.season.isin([2023, 2024, 2025])].groupby("team")["coaching_score"].mean()
    u["coaching"] = u.get("coaching", pd.Series(50.0, index=u.index)).fillna(50.0)

    u = u.fillna(u.mean(numeric_only=True))
    lg_pf = float(u["pf"].mean())
    # 2025-performance z-scores (defense: higher = worse, i.e. more EPA allowed)
    for col in ["off_pass", "off_rush", "def_pass", "def_rush", "st", "coaching"]:
        u[f"z25_{col}"] = _z(u[col])
    u["z25_off_sack"] = _z(u["off_sack"]) if "off_sack" in u.columns else 0.0
    u["z25_off_psucc"] = _z(u["off_psucc"]) if "off_psucc" in u.columns else 0.0

    # ── blend: majority 2026 roster talent, 2025 weighted by unit continuity ──
    tal = _squad_zunits().reindex(u.index).fillna(0.0)
    con = _continuity().reindex(u.index).fillna(0.6)
    w_off = (W25_MAX * con["cont_off"]).clip(0, W25_MAX)
    w_def = (W25_MAX * con["cont_def"]).clip(0, W25_MAX)
    # IN-SEASON: the performance side now contains this season's games, so its weight vs the
    # roster projection grows with games played — never below the continuity-based preseason
    # weight, and up to 0.8 by late season (the roster prior never fully disappears).
    if len(cw):
        wp = (cw.reindex(u.index).fillna(0.0) / 1.0).clip(0, 0.8)
        w_off = pd.concat([w_off, wp], axis=1).max(axis=1)
        w_def = pd.concat([w_def, wp], axis=1).max(axis=1)

    u["z_off_pass"] = (1 - w_off) * tal["t_off_pass"] + w_off * u["z25_off_pass"]
    u["z_off_rush"] = (1 - w_off) * tal["t_off_rush"] + w_off * u["z25_off_rush"]
    # defense talent is "good = high"; flip to the "EPA-allowed" convention (high = worse)
    u["z_def_pass"] = (1 - w_def) * (-tal["t_def_pass"]) + w_def * u["z25_def_pass"]
    u["z_def_rush"] = (1 - w_def) * (-tal["t_def_rush"]) + w_def * u["z25_def_rush"]
    # sack avoidance has no roster-talent counterpart: the results z at the same performance
    # weight as the other units, nothing in its place for the rest
    u["z_off_sack"] = w_off * u["z25_off_sack"]
    u["z_off_psucc"] = w_off * u["z25_off_psucc"]      # pass success rate: results only, like sack avoidance
    try:                                              # FTN weighted DVOA: results only, at the mean performance weight
        from ml.dvoa import z_dvoa
        _zd = z_dvoa(u.index)
    except Exception:
        _zd = None
    u["z_dvoa"] = ((w_off + w_def) / 2.0) * _zd.reindex(u.index).fillna(0.0) if _zd is not None else 0.0
    u["z_st"] = u["z25_st"]                          # ST has high continuity (kickers)
    u["z_coaching"] = tal["t_coach"]                 # coaching already multi-year in squad

    pa_res = u["pa"].copy()                          # results only (this season blended with last)
    u["def_follow"] = _def_follow(u, pa_res, cw)
    # blend points-for / points-against toward the 2026-talent expectation
    pf26 = lg_pf + tal["t_off"] * PPG_SCALE
    pa26 = lg_pf - tal["t_def"] * PPG_SCALE
    u["pf"] = (1 - w_off) * pf26 + w_off * u["pf"]
    u["pa"] = (1 - w_def) * pa26 + w_def * u["pa"]
    u["cont_off"] = con["cont_off"]; u["cont_def"] = con["cont_def"]
    _UNITS = u
    return u


# ── unit-vs-unit points model ───────────────────────────────────────
_MT_CACHE = None


def _market_total(home: str, away: str):
    """The posted total for this season's next unplayed game between these teams (either
    venue order), or None. Cached per refresh (ml/refresh rewrites schedules; the server
    resets _MT_CACHE with the other engine caches)."""
    global _MT_CACHE
    if _MT_CACHE is None:
        try:
            from ml.current import state
            s = pd.read_parquet(RAW / "schedules.parquet",
                                columns=["season", "home_team", "away_team", "home_score", "total_line", "week"])
            s = s[(s["season"] == state()["season"]) & s["home_score"].isna() & s["total_line"].notna()]
            s = s.sort_values("week")
            _MT_CACHE = {}
            for r in s.itertuples():
                _MT_CACHE.setdefault((r.home_team, r.away_team), float(r.total_line))
        except Exception:
            _MT_CACHE = {}
    return _MT_CACHE.get((home, away), _MT_CACHE.get((away, home)))


def _raw_project(home: str, away: str, neutral: bool = False, unit_adj: dict = None):
    """Everything up to the UNCALIBRATED margin: {raw_margin, hfa, total, u}. None if unknown."""
    u = team_units()
    if home not in u.index or away not in u.index:
        return None
    from ml.squad import predict_matchup, team_hfa
    roster = predict_matchup(home, away, neutral)
    hfa = 0.0 if neutral else team_hfa(home)
    lg_pace = float(u["pace"].mean())

    def uz(team, col):
        base = float(u.loc[team, col])
        return base + (unit_adj.get(team, {}).get(col, 0.0) if unit_adj else 0.0)

    def phase(off, deff, sign):
        """Expected points for `off` against `deff`, kept as named pieces so the matchup page
        can show WHERE the margin comes from (the sum is the phase's points)."""
        return {
            "base": float(0.5 * u.loc[off, "pf"] + 0.5 * u.loc[deff, "pa"]),
            # pass defence at W_PASS_DEF on the unit itself, its injury delta at the full weight
            "pass": float(W_PASS_OFF * uz(off, "z_off_pass") + W_PASS_DEF * float(u.loc[deff, "z_def_pass"])
                          + W_PASS_OFF * (uz(deff, "z_def_pass") - float(u.loc[deff, "z_def_pass"]))),
            "sack": float(W_SACK * float(u.loc[off, "z_off_sack"])) if "z_off_sack" in u.columns else 0.0,
            "success": float(W_PASS_SUCCESS * float(u.loc[off, "z_off_psucc"])) if "z_off_psucc" in u.columns else 0.0,
            "dvoa": float(W_DVOA * float(u.loc[off, "z_dvoa"])) if "z_dvoa" in u.columns else 0.0,
            "rush": float(0.8 * 0.6 * (uz(off, "z_off_rush") + uz(deff, "z_def_rush"))),
            "st": float(u.loc[off, "st"]),
            "coaching": float(0.4 * u.loc[off, "z_coaching"]),
            "hfa": float(sign * hfa / 2),
        }

    ph_parts, pa_parts = phase(home, away, +1), phase(away, home, -1)
    ph, pa_ = sum(ph_parts.values()), sum(pa_parts.values())
    pace_mult = (u.loc[home, "pace"] + u.loc[away, "pace"]) / (2 * lg_pace)
    total = (ph + pa_) * (0.85 + 0.15 * pace_mult)
    # the roster rating's defence part following results (DEF_FOLLOW), in points of roster margin
    from ml.squad import RATING_SCALE, SPREAD_SCALE
    dfl = ((float(u.loc[home, "def_follow"]) - float(u.loc[away, "def_follow"])) * RATING_SCALE * SPREAD_SCALE
           if "def_follow" in u.columns else 0.0)
    raw_margin = 0.55 * (roster["pred_margin"] + dfl) + 0.45 * (ph - pa_)
    # home-positive pieces of the RAW margin: roster talent (its own HFA held out) and the
    # unit-matchup phases (HFA held out of them too) — HFA is reported once, as itself
    parts = {"roster": 0.55 * (roster["pred_margin"] - hfa),
             "defres": 0.55 * dfl,
             **{k: 0.45 * (ph_parts[k] - pa_parts[k]) for k in ("base", "pass", "sack", "success", "dvoa", "rush", "st", "coaching")},
             "hfa": hfa}
    return {"raw_margin": raw_margin, "hfa": hfa, "total": total, "u": u, "parts": parts}


def project_game(home: str, away: str, neutral: bool = False, unit_adj: dict = None) -> dict:
    """Expected points for each team from offense-vs-defense + ST + coaching + pace,
    with the margin anchored to the roster-talent rating (consistent with the rankings).
    unit_adj = {team: {z_off_pass/z_off_rush/z_def_pass/z_def_rush: delta}} injects per-game
    unit downgrades (e.g. injury-to-unit routing) so they interact through the matchup nudge."""
    u = team_units()
    if home not in u.index or away not in u.index:
        return {"error": "unknown team(s)"}
    if True:
        r = _raw_project(home, away, neutral, unit_adj)
        hfa, raw_total, raw_margin = r["hfa"], r["total"], r["raw_margin"]
        c = calibration()
        cal = c["margin"]
        final_margin = hfa + cal * (raw_margin - hfa)
        total = raw_total if c["total_mean"] is None else c["total_mean"] + c["total"] * (raw_total - c["total_mean"])
        # TOTAL = THE MARKET TOTAL when one is posted. Measured on the 62 locked games of
        # 2026 weeks 1-4: the model's total missed by 11.7 pts/game vs the market's 10.8,
        # correlated 0.26 with the result vs the market's 0.40, and the DIRECTION of its
        # disagreement with the market was right 40% of the time (corr -0.02) — no signal
        # at any disagreement size. The market total is the better estimate, so every score,
        # box score and Kalshi price uses it; the model keeps the margin, where its top-5
        # edge lives. Before a line is posted the calibrated model total stands in.
        mt = _market_total(home, away)
        total_src = "model"
        if mt is not None:
            total, total_src = float(mt), "market"
        home_pts = (total + final_margin) / 2
        away_pts = (total - final_margin) / 2
        wp = float(1 / (1 + np.exp(-final_margin / 13.5 * np.pi / np.sqrt(3))))

        def edges(team):
            """The TEAM'S OWN six units, good = high (defense flipped from the EPA-allowed
            convention). This used to report the OPPONENT's defense under each team — the
            matchup page then showed the Rams' elite pass defense as Buffalo's."""
            return {"pass_off": round(float(u.loc[team, "z_off_pass"]), 2),
                    "rush_off": round(float(u.loc[team, "z_off_rush"]), 2),
                    "pass_def": round(float(-u.loc[team, "z_def_pass"]), 2),
                    "rush_def": round(float(-u.loc[team, "z_def_rush"]), 2),
                    "st": round(float(u.loc[team, "z_st"]), 2),
                    "coach": round(float(u.loc[team, "z_coaching"]), 2)}

        # "Where the margin comes from": every non-HFA piece is shrunk by the market
        # calibration (final = hfa + cal·(raw − hfa)), HFA is carried whole; the pieces sum
        # to the final margin (home-positive points). Injuries and scheme are added on top
        # by dashboard._adjusted_prediction.
        comps = {k: round(cal * v, 2) for k, v in r["parts"].items() if k != "hfa"}
        comps["hfa"] = round(hfa, 2)

        return {
            "home": home, "away": away,
            "pred_home_score": round(home_pts, 1), "pred_away_score": round(away_pts, 1),
            "pred_margin": round(final_margin, 1), "pred_total": round(total, 1),
            "raw_margin": round(raw_margin, 1), "raw_total": round(raw_total, 1), "total_source": total_src,
            "calibration": round(cal, 3), "total_calibration": round(c["total"], 3),
            "calibration_measured": round(float(c.get("margin_measured", cal)), 3),
            "home_win_prob": round(wp, 3), "away_win_prob": round(1 - wp, 3),
            "units": {home: edges(home), away: edges(away)},
            "components": comps,
        }


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        r = project_game(sys.argv[1].upper(), sys.argv[2].upper())
        print(f"{r['away']} {r['pred_away_score']} - {r['pred_home_score']} {r['home']}  "
              f"(total {r['pred_total']}, home win {r['home_win_prob']:.0%})")
        for t, e in r["units"].items():
            print(f"  {t}: passO {e['pass_off']:+.1f} rushO {e['rush_off']:+.1f} | "
                  f"passD {e['pass_def']:+.1f} rushD {e['rush_def']:+.1f} | ST {e['st']:+.1f} coach {e['coach']:+.1f}")
        sys.exit(0)
    u = team_units()
    lg_pf = u["pf"].mean()
    print(f"league avg pts/game: {lg_pf:.1f}\n")
    print("Best offenses (off_pass EPA):")
    print(u.sort_values("off_pass", ascending=False).head(5)[["off_pass", "off_rush", "pf", "pace"]].round(3).to_string())
    print("\nBest defenses (def_pass EPA allowed, lower=better):")
    print(u.sort_values("def_pass").head(5)[["def_pass", "def_rush", "pa"]].round(3).to_string())
