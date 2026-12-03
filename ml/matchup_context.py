"""
ml/matchup_context.py  —  injury-to-unit routing + scheme (play-caller) matchups
================================================================================
Two second-order effects the flat injury penalty and unit ratings miss:

1. INJURY → UNIT.  An 'Out' player weakens the specific unit he plays in, so the matchup
   engine's unit-vs-unit multiplication produces the interaction: a run-stuffer out
   downgrades def_rush, which then loses *harder* to a strong rushing offense, and barely
   matters against a pass-first team. Returns per-team deltas to the unit z-scores that
   project_game consumes (defense uses the EPA-allowed convention: + = weaker/allows more;
   offense: − = weaker).

2. SCHEME MATCHUP.  A play-caller's scheme IS his team's style. team_styles.parquet carries
   play-action / motion / blitz rates, the man/zone label, mobile-QB and QB-contain flags —
   so we can score offensive-scheme vs defensive-scheme mismatches (play-action punishes
   blitz-heavy man defenses; motion stresses man coverage; a mobile QB feasts on poor
   contain). Small, bounded points nudges + human-readable notes.

Honest scope: these make the prediction and matchup *analysis* more realistic; they do NOT
create a betting edge (the closing line already prices them).
"""

from pathlib import Path

import pandas as pd

RAW = Path(__file__).parent.parent / "data" / "raw"
PROC = Path(__file__).parent.parent / "data" / "processed"

_INJ = None
_STY = None


def _injuries():
    global _INJ
    if _INJ is None:
        p = RAW / "injuries.parquet"
        _INJ = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    return _INJ


def _styles():
    global _STY
    if _STY is None:
        p = PROC / "team_styles.parquet"
        _STY = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    return _STY


# ── 1. injury → unit routing (quality-weighted, starters only) ──────
# position (from the injury report) → which unit(s) it weakens.
_RUN_D = {"DT", "NT", "DL", "ILB", "MLB", "LB"}                 # interior run defenders
_PASS_D = {"CB", "DB", "S", "FS", "SS", "NB", "OLB"}           # coverage
_EDGE = {"DE", "EDGE"}                                          # edge rushers: both fronts
_OL = {"T", "G", "C", "OL", "OT", "OG", "LT", "RT", "LG", "RG", "T/G"}
_WR = {"WR", "TE"}
_RB = {"RB", "FB"}
_BASE = 0.42        # z downgrade for losing an ELITE starter; scaled down by rating
_CAP = 0.7          # max downgrade to any one unit

_RATINGS = {}       # team -> ({gsis: rec}, {norm_name: rec})


def _team_ratings(team):
    """Per-player rating + depth rank from the depth-chart model, keyed by id and name."""
    if team in _RATINGS:
        return _RATINGS[team]
    from ml.squad import team_depth_chart, _norm
    byg, bynm = {}, {}
    try:
        for grp in team_depth_chart(team):
            for p in grp["players"]:
                rec = {"rating": p.get("rating"), "rank": p.get("rank"), "group": grp["pos"]}
                if p.get("gsis"):
                    byg[p["gsis"]] = rec
                if p.get("name"):
                    bynm[_norm(p["name"])] = rec
    except Exception:
        pass
    _RATINGS[team] = (byg, bynm)
    return _RATINGS[team]


def _route(d, pos, mag):
    """Apply a downgrade of size `mag` to the unit(s) a position affects (sign-correct:
    defense +=allows more, offense -=less)."""
    if pos in _OL:
        d["z_off_pass"] -= mag; d["z_off_rush"] -= mag
    elif pos in _WR:
        d["z_off_pass"] -= mag
    elif pos in _RB:
        d["z_off_rush"] -= mag
    elif pos in _EDGE:
        d["z_def_pass"] += mag * 0.9; d["z_def_rush"] += mag * 0.5
    elif pos in _RUN_D:
        d["z_def_rush"] += mag
    elif pos in _PASS_D:
        d["z_def_pass"] += mag


def unit_injury_deltas(team: str) -> dict:
    """Unit z-score deltas from this team's Out list — only STARTERS / heavily-featured
    players count, and each is scaled by the injured player's 0-100 rating (losing an
    All-Pro >> losing a depth piece, which barely moves it since a similar player replaces him)."""
    from ml.projections import current_reports, reserve_ids, _injury_dnp
    d = {"z_off_pass": 0.0, "z_off_rush": 0.0, "z_def_pass": 0.0, "z_def_rush": 0.0}
    # (1) Out — or an injury DNP with no designation yet — in the team's CURRENT-SEASON
    #     report (never a prior season's list) …
    inj = current_reports(_injuries())
    rows = []
    if not inj.empty and "team" in inj.columns:
        t = inj[inj["team"] == team]
        t = t[(t["report_status"] == "Out") | t.apply(_injury_dnp, axis=1)]
        rows += [{"position": r.get("position"), "gsis_id": r.get("gsis_id"),
                  "full_name": r.get("full_name")} for _, r in t.iterrows()]
    # (2) … plus anyone on IR/PUP/exempt in the roster release who still sits on the
    # published depth chart (teams often leave an IR'd starter at #1 for weeks).
    res = reserve_ids(team)
    if res:
        try:
            dc = pd.read_parquet(RAW / "depth_2026_current.parquet",
                                 columns=["team", "gsis_id", "player_name", "pos_abb"])
            dc = dc[(dc["team"] == team) & dc["gsis_id"].isin(res)]
            seen = {r["gsis_id"] for r in rows}
            rows += [{"position": r.pos_abb, "gsis_id": r.gsis_id, "full_name": r.player_name}
                     for r in dc.itertuples() if r.gsis_id not in seen]
        except Exception:
            pass
    if not rows:
        return d
    from ml.squad import _norm
    byg, bynm = _team_ratings(team)
    for r in rows:
        pos = str(r.get("position") or "").upper()
        if pos == "QB":                                    # QB handled by the points penalty
            continue
        rec = byg.get(r.get("gsis_id")) or bynm.get(_norm(r.get("full_name") or ""))
        if not rec or rec.get("rating") is None:
            continue
        rating, rank = rec["rating"], rec.get("rank")
        # starter (rank 1 of the slot) OR a heavily-featured, well-rated #2 OR an elite player
        # buried on the chart — teams push IR/PUP players down the depth chart (Kerby Joseph,
        # rated 98, listed FS3 while on PUP), so for a ruled-out player rank alone under-counts.
        starter = (rank == 1) or (rank == 2 and rating >= 68) or (rating >= 80)
        if not starter:
            continue
        q = max(0.0, min(1.2, (rating - 45) / 45.0))       # quality above replacement
        if q <= 0:
            continue
        _route(d, pos, _BASE * q)
    d["z_off_pass"] = max(-_CAP, d["z_off_pass"]); d["z_off_rush"] = max(-_CAP, d["z_off_rush"])
    d["z_def_pass"] = min(_CAP, d["z_def_pass"]); d["z_def_rush"] = min(_CAP, d["z_def_rush"])
    return d


# ── 1b. missing starters by playing time: linemen, defenders, trades ─────────────────
# The unit deltas above move a unit's z by a rating-scaled amount that comes to ~0.1 point for a
# lost starter, and nothing at all for a man who was TRADED (he is not on the report). Measured
# 2026-11-11 (scratchpad absence.py / absence26.py / absence26_known.py):
#   2021-25, 687 games with both regular quarterbacks, PFR snap counts: per STARTER-EQUIVALENT a
#   team is missing (a player's share of the unit's snaps over all its earlier games that season,
#   zeros included, players at 0.25+), the market takes -0.44 +/- 0.06 off a results-based
#   expectation and the result -0.95 +/- 0.29. By unit vs the market: O-line -0.50, skill -0.41,
#   D-line -0.52, linebackers -0.34, defensive backs -0.41. Departed -0.38 +/- 0.25, arrived
#   +0.89 +/- 0.25.
#   OUR OWN 2026 board, 71 games: we sat +0.81 +/- 0.19 points per missing starter ABOVE the
#   closing line (+0.73 +/- 0.23 using only what was known before kickoff — Out / Doubtful /
#   reserve — which is 80% of the absences; +0.85 +/- 0.27 for linemen and defenders).
# So the model under-reacted to absences, by about the whole effect, for everyone but the skill
# players (whose usage-based charge in ml/projections.injury_impact is already ~0.4 a starter).
#   injured lineman / defender: ABSENT_PTS x share      (neither half of the model knows)
#   departed player (any non-QB): ABSENT_PTS x RESULTS_SHARE x share   (the talent half already
#       dropped him when the roster moved; only the results half still carries him)
#   arrived player: the mirror credit, on the share he earned elsewhere, fading as the new team's
#       own games with him accumulate
# ABSENT_PTS 0.4 is the market's figure less the ~0.05 the unit deltas already apply — the low
# end of the evidence on purpose: on the 71 games it moves us toward the line (MAE vs the closing
# line 2.04 -> 1.96) while the gain against results is too small to see there (-0.02 +/- 0.05).
# RAISED TO 0.6 on 2026-11-12, the owner's call ("raise it to 0.6 and deploy") after the
# Commanders-Giants card charged a team missing Payne, Kinlaw and Patrick 0.7: between the
# market's five-season figure (0.44 +/- 0.06) and what our own 2026 board was missing against
# the closing line (0.81 +/- 0.19; results 0.95 +/- 0.29). Not a new measurement — the frozen
# ledger's with/without on this component is what confirms or reverses it.
ABSENT_PTS = 0.6
RESULTS_SHARE = 0.45          # the results half of the raw margin (ml/matchup_engine)
ABSENT_MIN_SHARE = 0.25       # a rotation player below this is not a starter-equivalent
ABSENT_CAP = 4.0              # most one team can be charged; ABSENT_CREDIT_CAP the most credited
ABSENT_CREDIT_CAP = 1.5
_SNAP_GROUP = {"T": "OL", "G": "OL", "C": "OL", "OL": "OL", "OT": "OL", "OG": "OL",
               "WR": "SKILL", "TE": "SKILL", "RB": "SKILL", "FB": "SKILL", "HB": "SKILL",
               "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL",
               "LB": "LB", "OLB": "LB", "ILB": "LB", "MLB": "LB",
               "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB"}
_NAME_SUFFIX = {"jr", "sr", "ii", "iii", "iv", "v"}
_ABS_CACHE = None            # cleared with the other caches after a refresh


def _name_key(s) -> str:
    """Name key shared by the snap counts (PFR), the injury report and the depth chart."""
    import re as _re
    t = [w for w in _re.sub(r"[^a-z ]", "", str(s).lower().replace("-", " ")).split() if w not in _NAME_SUFFIX]
    return "".join(t)


def _last_key(s) -> str:
    """Surname part of _name_key (suffixes dropped): 'Sam Cosmi' and 'Samuel Cosmi' share it."""
    import re as _re
    t = [w for w in _re.sub(r"[^a-z ]", "", str(s).lower().replace("-", " ")).split() if w not in _NAME_SUFFIX]
    return t[-1] if t else ""


def _snap_ids(sc: pd.DataFrame, dc: pd.DataFrame, season: int) -> dict:
    """{pfr_player_id: gsis id} for everyone in this season's snap counts. The snap counts are
    PFR's (its ids, its spellings: 'Samuel Cosmi', 'Daxton Hill', 'Patrick Surtain II'); the depth
    chart, the injury report and the reserve list are the league's ('Sam', 'Dax', 'Pat'). Matching
    on the spelling missed 30 starters in week 10 of 2026 — an injured one was not charged
    (Gardner-Johnson, Mike Jackson). Order: the roster file's PFR-id crosswalk (covers ~4 in 5);
    the exact name on one of his teams, then league-wide if unique; same surname + first initial
    on his team, then the surname alone, each only when it names ONE man. Unresolved players keep
    a name key ('n:…') and can still match the chart by spelling."""
    ids = {}
    pool = dc[["team", "player_name", "gsis_id"]].rename(columns={"gsis_id": "gid"})
    try:
        ros = pd.read_parquet(RAW / f"rosters_{season}.parquet", columns=["team", "player_name", "player_id", "pfr_id"])
        ids = {str(p): str(g) for p, g in zip(ros["pfr_id"], ros["player_id"]) if pd.notna(p) and pd.notna(g)}
        pool = pd.concat([pool, ros[["team", "player_name", "player_id"]].rename(columns={"player_id": "gid"})])
    except Exception:
        pass
    pool = pool.dropna(subset=["gid", "player_name"]).copy()
    pool["gid"] = pool["gid"].astype(str)
    pool = pool.drop_duplicates(["team", "gid", "player_name"])
    pool["nk"] = pool["player_name"].map(_name_key)
    pool["last"] = pool["player_name"].map(_last_key)
    pool["ini"] = pool["nk"].str[:1]
    out = {}
    who = sc.dropna(subset=["pfr_player_id"]).groupby("pfr_player_id").agg(name=("player", "first"), teams=("team", lambda x: set(x)))
    for pid, r in who.iterrows():
        pid = str(pid)
        if pid in ids:
            out[pid] = ids[pid]
            continue
        nk, last = _name_key(r["name"]), _last_key(r["name"])
        mine = pool[pool["team"].isin(r["teams"])]
        for cand in (mine[mine["nk"] == nk], pool[pool["nk"] == nk],
                     mine[(mine["last"] == last) & (mine["ini"] == nk[:1])], mine[mine["last"] == last]):
            g = set(cand["gid"])
            if len(g) == 1:
                out[pid] = g.pop()
                break
        else:
            out[pid] = "n:" + nk
    return out


def _lineup_table() -> dict:
    """{team: {"pts", "out", "departed", "arrived"}} for the season in progress, {} before a
    team has played three games or when this season's snap counts are not on disk."""
    global _ABS_CACHE
    if _ABS_CACHE is not None:
        return _ABS_CACHE
    out = {}
    try:
        from ml.current import state
        from ml.projections import unavailable_map, current_reports, _injury_dnp, OUT_STATUSES
        import numpy as np
        st = state()
        sc = pd.read_parquet(RAW / "snap_counts.parquet")
        sc = sc[(sc["season"] == st["season"]) & (sc["game_type"].astype(str).str.upper() == "REG")].copy()
        if sc.empty or not st.get("in_progress"):
            _ABS_CACHE = {}
            return _ABS_CACHE
        sc["grp"] = sc["position"].map(_SNAP_GROUP)
        sc = sc[sc["grp"].notna()]
        sc["pct"] = np.where(sc["grp"].isin(["OL", "SKILL"]), sc["offense_pct"], sc["defense_pct"]).astype(float)
        dc = pd.read_parquet(RAW / "depth_2026_current.parquet", columns=["team", "gsis_id", "player_name", "pos_abb"])
        dc = dc[dc["pos_abb"] != "QB"].copy()
        # one key per MAN: his gsis id (see _snap_ids), the spelling only where no id exists
        pid2g = _snap_ids(sc, dc, int(st["season"]))
        sc["k"] = [pid2g.get(str(p), "n:" + _name_key(n)) for p, n in zip(sc["pfr_player_id"], sc["player"])]
        dc["k"] = [str(g) if pd.notna(g) else "n:" + _name_key(n) for g, n in zip(dc["gsis_id"], dc["player_name"])]
        chart = {t: set(x["k"]) | {"n:" + _name_key(n) for n in x["player_name"]} for t, x in dc.groupby("team")}
        on_team = {}
        for t, ks in chart.items():
            for k in ks:
                on_team.setdefault(k, set()).add(t)
        # unavailable: the same list every other layer reads (Out / Doubtful / injury DNP /
        # reserve / pinned), by id — a starter on IR who has dropped off the chart still counts
        un = unavailable_map()
        released = {g for g, lab in un.items() if lab == "CUT"}
        hurt_names = set()
        inj = current_reports()
        if not inj.empty and "team" in inj.columns:
            hurt = inj[inj["report_status"].isin(OUT_STATUSES) | inj.apply(_injury_dnp, axis=1)]
            hurt_names = {(t, "n:" + _name_key(n)) for t, n in zip(hurt["team"], hurt["full_name"])}

        def _is_out(team, k):
            return (k in un and k not in released) or (team, k) in hurt_names
        # each player's season share with each team he has played for: mean over ALL that
        # team's games so far (zeros included — a man gone for weeks fades as the results do)
        team_games = sc.groupby("team")["week"].nunique()
        tot = sc.groupby(["team", "k"]).agg(s=("pct", "sum"), n=("week", "nunique"), grp=("grp", "first"), name=("player", "first")).reset_index()
        tot["share"] = tot["s"] / tot["team"].map(team_games).clip(lower=1)
        last_week = sc.groupby(["team", "k"])["week"].max()
        for team, x in tot.groupby("team"):
            ng = int(team_games.get(team, 0))
            if ng < 3:
                continue
            rec = {"pts": 0.0, "out": [], "departed": [], "arrived": []}
            charge = 0.0
            for r in x[x["share"] >= ABSENT_MIN_SHARE].itertuples():
                elsewhere = on_team.get(r.k, set()) - {team}
                gone = r.k not in chart.get(team, set()) and (bool(elsewhere) or r.k in released)
                if gone:                                   # traded away or released: results half only
                    charge += ABSENT_PTS * RESULTS_SHARE * r.share
                    rec["departed"].append({"name": r.name, "share": round(float(r.share), 2),
                                            "to": sorted(elsewhere)[0] if elsewhere else "released"})
                elif _is_out(team, r.k):
                    if r.grp != "SKILL":                   # skill players: injury_impact charges them
                        charge += ABSENT_PTS * r.share
                        rec["out"].append({"name": r.name, "share": round(float(r.share), 2)})
            credit = 0.0
            for k in chart.get(team, set()):
                if _is_out(team, k):
                    continue
                prev = tot[(tot["k"] == k) & (tot["team"] != team)]
                if prev.empty:
                    continue
                p = prev.sort_values("s", ascending=False).iloc[0]
                # his share with the old team over ITS games up to his last one there
                old_games = max(int(sc[(sc["team"] == p["team"]) & (sc["week"] <= last_week[(p["team"], k)])]["week"].nunique()), 1)
                old_share = float(p["s"]) / old_games
                if old_share < ABSENT_MIN_SHARE:
                    continue
                mine = tot[(tot["k"] == k) & (tot["team"] == team)]
                with_us = int(mine["n"].iloc[0]) if len(mine) else 0
                w = max(0.0, 1.0 - with_us / ng)
                if w <= 0:
                    continue
                credit += ABSENT_PTS * RESULTS_SHARE * old_share * w
                rec["arrived"].append({"name": str(p["name"]), "share": round(old_share, 2), "from": str(p["team"])})
            rec["pts"] = round(min(charge, ABSENT_CAP) - min(credit, ABSENT_CREDIT_CAP), 2)
            for key in ("out", "departed", "arrived"):
                rec[key].sort(key=lambda d: -d["share"])
            out[team] = rec
    except Exception as e:
        print(f"[lineup] skipped: {str(e)[:140]}", flush=True)
        out = {}
    _ABS_CACHE = out
    return _ABS_CACHE


def lineup_absences(team: str) -> dict:
    """Points this team should be marked DOWN (negative = up) for missing / departed / newly
    arrived non-quarterback starters, with the names. See the note at ABSENT_PTS."""
    return _lineup_table().get(team) or {"pts": 0.0, "out": [], "departed": [], "arrived": []}


# ── mobile QB: the QUARTERBACK's own scramble share, not the team's ──────────────────
# The "mobile QB vs contain" rule read team_styles.qb_rush_rate, a TEAM season stat. When the
# starter changes mid-season that rate keeps describing the old starter: Hurts went to IR in
# 2026 week 6 and Philadelphia stayed at the 88th percentile under McKee, a pocket passer, so
# the rule kept paying the Eagles +0.9 for a quarterback who was not playing. It now reads
# the CURRENT QB1's own scramble share — scrambles over (pass attempts + scrambles) on his
# own dropbacks, this season plus the two before — as a league percentile among quarterbacks
# with QB_MOB_MIN_DB dropbacks. A quarterback without that history sits at the median, so
# the rule stays silent for him instead of inheriting the team's number. (2026-11-02)
QB_MOB_MIN_DB = 100
_QBMOB = None


def qb_mobility() -> dict:
    """{team: percentile (0-1) of its current available QB1's own scramble share}; 0.5 when
    the quarterback has no qualifying history. The same dict feeds the matchup page's
    'Mobile QB' chip (dashboard._tendencies), so the chip and the rule cannot disagree."""
    global _QBMOB
    if _QBMOB is not None:
        return _QBMOB
    out = {}
    try:
        from ml.current import state
        from ml.projections import _depth_qbs, unavailable_ids
        st = state()
        seasons = [s for s in (st["season"] - 2, st["season"] - 1, st["season"])
                   if (RAW / f"pbp_{s}.parquet").exists()]
        att, scr = {}, {}
        for s in seasons:
            p = pd.read_parquet(RAW / f"pbp_{s}.parquet",
                                columns=["week", "passer_player_id", "pass_attempt", "qb_scramble", "rusher_player_id"])
            p = p[p["week"] <= 18]
            a = p[(p["pass_attempt"] == 1) & p["passer_player_id"].notna()].groupby("passer_player_id").size()
            sc = p[(p["qb_scramble"] == 1) & p["rusher_player_id"].notna()].groupby("rusher_player_id").size()
            for k, v in a.items():
                att[k] = att.get(k, 0) + int(v)
            for k, v in sc.items():
                scr[k] = scr.get(k, 0) + int(v)
        share = {k: scr.get(k, 0) / (att[k] + scr.get(k, 0))
                 for k in att if att[k] + scr.get(k, 0) >= QB_MOB_MIN_DB}
        pct = pd.Series(share).rank(pct=True) if share else pd.Series(dtype=float)
        unavail = unavailable_ids()
        for team, qs in _depth_qbs().items():
            qb = next((g for g, _ in qs if g not in unavail), qs[0][0] if qs else None)
            out[team] = float(pct.get(qb, 0.5)) if qb is not None else 0.5
    except Exception:
        out = {}
    _QBMOB = out
    return out


# ── 2. scheme (play-caller) matchups ────────────────────────────────
def _style_row(team, season=None):
    s = _styles()
    if s.empty:
        return None
    ss = s[s["team"] == team]
    if ss.empty:
        return None
    if season is not None and (ss["season"] == season).any():
        return ss[ss["season"] == season].iloc[0]
    return ss[ss["season"] == ss["season"].max()].iloc[0]


# The boolean archetype flags in team_styles are miscalibrated (poor_qb_contain is true for
# all 32, high_play_action/blitz_heavy never fire), so we use the continuous rates that have
# real variance, as league percentiles, plus the defense_label (Man / Aggressive Blitz / Zone).
_SCHEME = None
_SCHEME_COLS = ["play_action_rate", "motion_rate", "avg_blitzers", "qb_rush_rate",
                "def_qb_scramble_epa_allowed"]
# The play-action and motion rules read FTN charting through team_styles. Nobody refreshed that
# file in 2026 (it is not part of ml.refresh), so both rates were empty and BOTH RULES WERE SILENT
# for weeks 1-10; `update_sources.py` (2026-11-17) brought the charting in and they would have
# switched on mid-season, moving 4 of 13 week-11 games by 0.5-0.8. Tested first (scratchpad
# `pa_rule.py`, 534 regular-QB games 2022-25, season-to-date rates):
#   play-action (>65th pct) vs a blitzing front (>60th): market -0.22 +/- 0.22 and result
#     -0.91 +/- 1.00 per flag where the rule says +0.8; flagged side 72-77 against the closing
#     line; adding it makes the prediction worse in all four seasons (+0.028 +/- 0.018 MAE).
#     Set to 0.0 — the board keeps the behaviour it has been graded on all season.
#   motion (>65th) vs a Man-label defence: market +0.53 +/- 0.31, result +0.43 +/- 1.43 where the
#     rule says +0.6; no measurable gain (+0.008 +/- 0.010). Kept as designed.
PA_VS_BLITZ_PTS = 0.0
MOTION_VS_MAN_PTS = 0.6
# Mobile quarterback vs contain: +0.9 against a defence that gives up scramble EPA, -0.6 against
# one that does not. Switched off 2026-11-18 after the season replay (replay_season.py +
# diagnose.py: today's model on each past week's as-of inputs, 134 games of weeks 2-10) ranked
# the scheme component the one piece the model was better WITHOUT (MAE vs the result -0.096 +/-
# 0.066, vs the closing line -0.117 +/- 0.064; result-minus-line on it -2.9 +/- 1.3) and this
# rule its most active part (56 games; -0.066 +/- 0.038 by itself). Five seasons agree there is
# nothing in it (scratchpad `mobile_rule.py`, 687 regular-QB games 2021-25, as-of rates): market
# -0.04 +/- 0.19 and result +0.42 +/- 0.89 per point the rule adds, no gain in MAE (+0.008 +/-
# 0.021), the side it favours 151-136 against the closing line. The "Mobile QB" chip stays.
MOBILE_VS_POOR_CONTAIN_PTS = 0.0      # was +0.9
MOBILE_VS_STRONG_CONTAIN_PTS = 0.0    # was -0.6


def _scheme_tables(season):
    global _SCHEME
    if _SCHEME is not None and _SCHEME[0] == season:
        return _SCHEME[1]
    s = _styles()
    tab = {"label": {}}
    if not s.empty:
        s = s[s["season"] == season]
        if "defense_label" in s:
            tab["label"] = dict(zip(s["team"], s["defense_label"].fillna("")))
        for col in _SCHEME_COLS:
            if col in s:
                r = s[["team", col]].dropna()
                tab[col] = dict(zip(r["team"], r[col].rank(pct=True)))
            else:
                tab[col] = {}
    _SCHEME = (season, tab)
    return tab


def _offense_vs_defense(off_t, def_t, tab) -> tuple:
    """Points bonus for the OFFENSE from scheme mismatches + notes. Each side's scheme is
    read from its COORDINATOR'S source team (his prior team if he's new = 'carries his scheme';
    the team itself otherwise), and the edge is scaled by how confident that source is."""
    from ml.coaching import off_source, def_source
    o_team, o_conf = off_source(off_t)                 # whose offense + how sure
    d_team, d_conf = def_source(def_t)                 # whose defense + how sure

    def p(col, t):
        return tab.get(col, {}).get(t, 0.5)
    b, notes = 0.0, []
    dlabel = str(tab.get("label", {}).get(d_team, "") or "")
    if PA_VS_BLITZ_PTS and p("play_action_rate", o_team) > 0.65 and (p("avg_blitzers", d_team) > 0.6 or "Blitz" in dlabel):
        b += PA_VS_BLITZ_PTS; notes.append("play-action vs aggressive front")
    if MOTION_VS_MAN_PTS and p("motion_rate", o_team) > 0.65 and "Man" in dlabel:
        b += MOTION_VS_MAN_PTS; notes.append("motion vs man coverage")
    # the quarterback on the field (off_t), not the coordinator's source team: mobility is
    # the player's, not the scheme's (see qb_mobility)
    if (MOBILE_VS_POOR_CONTAIN_PTS or MOBILE_VS_STRONG_CONTAIN_PTS) and qb_mobility().get(off_t, 0.5) > 0.65:
        cont = p("def_qb_scramble_epa_allowed", d_team)
        if cont > 0.65 and MOBILE_VS_POOR_CONTAIN_PTS:
            b += MOBILE_VS_POOR_CONTAIN_PTS; notes.append("mobile QB vs poor contain")
        elif cont < 0.35 and MOBILE_VS_STRONG_CONTAIN_PTS:
            b += MOBILE_VS_STRONG_CONTAIN_PTS; notes.append("mobile QB vs strong contain")
    b *= o_conf * (0.5 + 0.5 * d_conf)                 # dampen for new-coordinator uncertainty
    if o_team != off_t:
        notes.append(f"new OC — scheme modeled on {o_team}")
    elif o_conf < 1.0:
        notes.append("new OC — scheme uncertain")
    return round(b, 2), notes


# ── coverage-scheme clash (PFF man/zone charting) ───────────────────
# "Does this passing attack beat man or zone?" vs "how much man will they see?"
# DEF side: each team's man-coverage rate + snap-weighted man/zone coverage grades from
# per-defender PFF charting. OFF side: the CURRENT roster's top route-runners (players are
# mapped to their 2026 team via the PFF grades table, so a traded WR carries his splits),
# route-weighted man vs zone route grades. The clash: a man-heavy defense amplifies the
# offense's man-vs-zone differential. Small bounded nudge — charting is one season and
# receiver-centric (it proxies the QB+receivers jointly, which is what actually meets
# the coverage).
_COV_SCHEME = None
_COV_MIN_ROUTES = 50        # receiver needs real 2025 route volume to inform the split
_COV_PTS_SCALE = 0.45       # pts per (man-rate deviation × grade differential)
# Cap per offense. Was 1.5 (±3 on a margin) from 2026-08-26 to 2026-10-26. Shrunk to 0.5
# after the first stability check: across the 32 teams the receivers' man−zone grade
# differential correlates −0.04 between full-2025 and 2026-through-wk7 (noise), the defense
# man rate 0.41, and ~40% of game sides sat at the old cap — swapping the tables moved
# wk7/wk8 margins 1.6 pts on average and flipped three picks. At 0.5 the term keeps its
# direction but can no longer decide a pick on its own. Owner's call, 2026-10-26.
# SWITCHED OFF on 2026-12-02 (owner: "turn off the coverage clash and deploy"), cap 0.0 = no
# points and no note. The season replay had it as the one piece the model was better without:
# `scheme` removed −0.104 ± 0.066 vs the result and −0.117 ± 0.064 vs the line (163 games), the
# clash alone slope −3.3 ± 1.7 on 108 games. It took a full point off Seattle in week 13's
# Cowboys-Seahawks (0.5 each way, both at the cap). The tables (`pff_scheme_*.parquet`) are
# still pulled every week; set the cap back to 0.5 to restore the term as it ran.
_COV_PTS_CAP = 0.0


def _coverage_scheme() -> dict:
    global _COV_SCHEME
    if _COV_SCHEME is not None:
        return _COV_SCHEME
    pr, pdf, pg = (PROC / "pff_scheme_receiving.parquet", PROC / "pff_scheme_defense.parquet",
                   PROC / "pff_grades.parquet")
    if not (pr.exists() and pdf.exists()):
        _COV_SCHEME = {}
        return _COV_SCHEME
    d = pd.read_parquet(pdf)
    dd = d.groupby("team").agg(man=("man_snap_counts_coverage", "sum"),
                               zone=("zone_snap_counts_coverage", "sum")).astype(float)
    dd["man_rate"] = dd["man"] / (dd["man"] + dd["zone"]).clip(lower=1)

    def _wavg(sub, grade, wt):
        s = sub.dropna(subset=[grade])
        w = s[wt].clip(lower=0)
        return float((s[grade] * w).sum() / w.sum()) if w.sum() > 0 else None

    dd["man_grade"] = [ _wavg(d[d.team == t], "man_grades_coverage_defense", "man_snap_counts_coverage") for t in dd.index]
    dd["zone_grade"] = [_wavg(d[d.team == t], "zone_grades_coverage_defense", "zone_snap_counts_coverage") for t in dd.index]

    r = pd.read_parquet(pr)
    r["routes_total"] = r["man_routes"].fillna(0) + r["zone_routes"].fillna(0)
    r = r[r["routes_total"] >= _COV_MIN_ROUTES]
    if pg.exists():                                   # map to CURRENT team (grades table is live-roster)
        cur = pd.read_parquet(pg)[["pff_id", "team"]].dropna().drop_duplicates("pff_id")
        r = r.merge(cur.rename(columns={"pff_id": "player_id", "team": "cur_team"}),
                    on="player_id", how="left")
        r["team"] = r["cur_team"].fillna(r["team"])
    off = {}
    for t, sub in r.groupby("team"):
        top = sub.nlargest(5, "routes_total")
        man = _wavg(top, "man_grades_pass_route", "man_routes")
        zone = _wavg(top, "zone_grades_pass_route", "zone_routes")
        if man is not None and zone is not None:
            off[t] = {"man": man, "zone": zone}
    _COV_SCHEME = {"def": dd.to_dict("index"), "off": off,
                   "lg_man_rate": float(dd["man_rate"].mean())}
    return _COV_SCHEME


def _coverage_clash(off_team: str, def_team: str):
    """(points for the offense, note or None) for this passing attack vs that coverage mix."""
    cs = _coverage_scheme()
    if not cs or off_team not in cs["off"] or def_team not in cs["def"]:
        return 0.0, None
    o, dfn = cs["off"][off_team], cs["def"][def_team]
    dev = float(dfn["man_rate"]) - cs["lg_man_rate"]          # + = man-heavy opponent
    diff = o["man"] - o["zone"]                               # + = receivers better vs man
    pts = max(-_COV_PTS_CAP, min(_COV_PTS_CAP, dev * diff * _COV_PTS_SCALE * 10))
    if abs(pts) < 0.3:
        return round(pts, 1), None
    note = (f"{def_team} plays man {dfn['man_rate']:.0%} ({'above' if dev > 0 else 'below'} the "
            f"{cs['lg_man_rate']:.0%} league norm) — {off_team}'s top receivers grade "
            f"{diff:+.1f} vs man relative to zone ({pts:+.1f} pts)")
    return round(pts, 1), note


def scheme_matchup(home: str, away: str, season=None) -> dict:
    """Per-team scheme-mismatch points + notes. Each side's scheme follows its coordinator: a
    new OC/DC borrows his prior team's style (fingerprint), and unknown new hires are regressed."""
    from ml.coaching import team_coaching
    s = _styles()
    if season is None:
        season = int(s["season"].max()) if not s.empty else None
    tab = _scheme_tables(season) if season is not None else {"label": {}}
    h_b, h_notes = _offense_vs_defense(home, away, tab)   # home offense vs away defense
    a_b, a_notes = _offense_vs_defense(away, home, tab)   # away offense vs home defense
    cov_h, note_h = _coverage_clash(home, away)           # PFF man/zone charting clash
    cov_a, note_a = _coverage_clash(away, home)
    h_b, a_b = round(h_b + cov_h, 1), round(a_b + cov_a, 1)
    if note_h:
        h_notes.append(note_h)
    if note_a:
        a_notes.append(note_a)
    hs, aws = _style_row(home, season), _style_row(away, season)
    return {
        "home_delta": h_b, "away_delta": a_b,
        "notes": {home: h_notes, away: a_notes},
        "labels": {
            home: {"off": str(hs.get("offense_label")) if hs is not None else None,
                   "def": str(hs.get("defense_label")) if hs is not None else None},
            away: {"off": str(aws.get("offense_label")) if aws is not None else None,
                   "def": str(aws.get("defense_label")) if aws is not None else None},
        },
        "coaching": {home: team_coaching(home), away: team_coaching(away)},
    }


def clear():
    global _INJ, _STY, _SCHEME, _RATINGS, _COV_SCHEME, _QBMOB
    _INJ = _STY = _SCHEME = _COV_SCHEME = _QBMOB = None
    _RATINGS = {}
