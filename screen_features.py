"""
screen_features.py  —  which statistics in the data we hold predict the NEXT game beyond what the model already uses?
=====================================================================================================================
The standing answer to "all this data and we are not making use of it". Builds ~150 candidate
team statistics per game from full nflverse play-by-play plus the participation pressure flags
— efficiency shape (success rates, explosives, early/late downs, red zone, neutral script),
passing detail (CPOE, depth, YAC, pressure, time to throw, blitz), rushing detail, turnovers,
drives and series, fourth downs, penalties, special teams, win-probability leverage — each on
OFFENCE (produced) and DEFENCE (allowed).

Method, the same walk-forward frame that set every in-season dial (ml/current, ml/calibrate):
  season-to-date mean of each statistic blended with last season's by g/(g+K) (K 4, 3 from
  week 10), home minus away; each candidate added ALONE to BASELINE (the results inputs the
  engine uses today) in a regression of the actual margin; leave-one-season-out change in
  absolute error with its paired standard error, the coefficient's t, the seasons it helped.
THE BAR: about 150 candidates are tried, so ~3 show |t| > 2 by chance. A candidate is worth
taking to the engine replica only if it is better by 2.5 standard errors AND in 4+ of the
seasons — and a FAMILY that helps in every season (as the offence's success rates did on
2026-11-11) is worth pricing there even when no single member clears it. Wire nothing from this
table directly: price it on the engine's own units first (see W_PASS_SUCCESS in
ml/matchup_engine for the worked example), then on the frozen ledger.

    python screen_features.py                 # 2021 -> last completed season, top 25
    python screen_features.py --top 40 --first 2022

Inputs : full play-by-play parquet per season from the nflverse release (about 20 MB each,
         cached in the system temp folder — NOT in the repo or OneDrive; data/raw/pbp_*.parquet
         keeps only the 72 columns the runtime needs), data/raw/participation.parquet,
         data/raw/schedules.parquet
Output : data/processed/feature_screen.csv  (one row per candidate) + the table on stdout
Run LOCALLY (needs internet for the first download). When a candidate is wired into the engine,
add its screen name to BASELINE so the next run measures what is left.
"""

import argparse
import sys
import tempfile
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
CACHE = Path(tempfile.gettempdir()) / "nfl_engine_pbp_full"
URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet"

# the results inputs the engine reads today (ml/matchup_engine unit phase), by their screen names
BASELINE = ["pd_", "o_pass_epa", "d_pass_epa", "o_rush_epa", "d_rush_epa", "o_sack_epa", "o_pass_success"]

COLS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "away_team", "play_type", "epa", "success",
        "down", "ydstogo", "yardline_100", "yards_gained", "pass_attempt", "rush_attempt", "qb_scramble", "sack", "qb_hit", "interception",
        "fumble", "fumble_lost", "penalty", "penalty_team", "penalty_yards", "cpoe", "air_yards", "yac_epa", "air_epa", "shotgun", "no_huddle",
        "pass_oe", "wp", "wpa", "qtr", "third_down_converted", "third_down_failed", "fourth_down_converted", "fourth_down_failed",
        "fixed_drive", "fixed_drive_result", "series", "series_success", "field_goal_result", "fg_prob", "touchdown", "first_down",
        "complete_pass", "score_differential", "half_seconds_remaining", "qb_kneel", "qb_spike", "tackled_for_loss", "xyac_epa", "return_yards", "kick_distance"]


def _pbp(y: int) -> Path:
    """Full play-by-play for a season, downloaded once into the temp cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"play_by_play_{y}.parquet"
    if not p.exists() or p.stat().st_size < 1_000_000:
        for attempt in range(4):
            try:
                print(f"  downloading play-by-play {y} ...", flush=True)
                urllib.request.urlretrieve(URL.format(y=y), p)
                break
            except Exception:                            # connection resets are common on this network
                if attempt == 3:
                    raise
                time.sleep(3)
    return p


_PART = None


def _participation() -> pd.DataFrame:
    global _PART
    if _PART is None:
        _PART = pd.read_parquet(RAW / "participation.parquet",
                                columns=["nflverse_game_id", "play_id", "was_pressure", "time_to_throw",
                                         "number_of_pass_rushers", "defenders_in_box", "offense_personnel"]
                                ).rename(columns={"nflverse_game_id": "game_id"})
    return _PART


_FTN = None


def _ftn() -> pd.DataFrame:
    """FTN charting (2022+): play action, motion, screens, RPO, catchable / contested balls, …"""
    global _FTN
    if _FTN is None:
        p = RAW / "ftn_data.parquet"
        if p.exists():
            f = pd.read_parquet(p).rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
            keep = ["game_id", "play_id", "is_motion", "is_play_action", "is_screen_pass", "is_rpo", "is_qb_out_of_pocket",
                    "is_interception_worthy", "is_catchable_ball", "is_contested_ball", "is_created_reception", "is_drop",
                    "is_qb_fault_sack", "n_blitzers", "n_pass_rushers", "n_defense_box"]
            _FTN = f[[c for c in keep if c in f.columns]].drop_duplicates(["game_id", "play_id"])
        else:
            _FTN = pd.DataFrame(columns=["game_id", "play_id"])
    return _FTN


def extra_feats(tg: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """Team-game statistics from the sources that are NOT play-by-play: PFR charting (bad throws,
    drops, pressures, yards before / after contact, broken and missed tackles) and NGS tracking
    (time to throw, aggressiveness, completion over expected, rush yards over expected, receiver
    separation). o_* = the team's own offence, d_* = what its defence allowed (the opponent's
    offence in that game). Returns one row per (game_id, team)."""
    gm = pd.concat([g[["game_id", "season", "week", "home_team", "away_team"]].rename(columns={"home_team": "team", "away_team": "opp"}),
                    g[["game_id", "season", "week", "home_team", "away_team"]].rename(columns={"away_team": "team", "home_team": "opp"})])
    out = gm[["game_id", "team", "opp", "season", "week"]].copy()
    den = tg.set_index(["game_id", "team"])
    off = pd.DataFrame(index=pd.MultiIndex.from_frame(out[["game_id", "team"]]))

    def reg(d):
        return d[d["game_type"].astype(str).str.upper() == "REG"] if "game_type" in d.columns else d
    try:                                                   # ── PFR passing
        p = reg(pd.read_parquet(RAW / "pfr_passing.parquet")).groupby(["game_id", "team"])[
            ["passing_bad_throws", "passing_drops", "times_blitzed", "times_hurried", "times_hit", "times_pressured"]].sum()
        n = den["o_dropbacks"].reindex(p.index)
        for src, nm in (("passing_bad_throws", "bad_throw_rate"), ("passing_drops", "drop_rate"), ("times_blitzed", "pfr_blitzed_rate"),
                        ("times_hurried", "hurry_rate"), ("times_hit", "pfr_hit_rate"), ("times_pressured", "pfr_pressure_rate")):
            off["o_" + nm] = (p[src] / n.clip(lower=1)).reindex(off.index)
    except Exception as e:
        print("  pfr_passing skipped:", str(e)[:80])
    try:                                                   # ── PFR rushing
        r = reg(pd.read_parquet(RAW / "pfr_rushing.parquet")).groupby(["game_id", "team"])[
            ["carries", "rushing_yards_before_contact", "rushing_yards_after_contact", "rushing_broken_tackles"]].sum()
        c = r["carries"].clip(lower=1)
        off["o_yards_before_contact"] = (r["rushing_yards_before_contact"] / c).reindex(off.index)
        off["o_yards_after_contact"] = (r["rushing_yards_after_contact"] / c).reindex(off.index)
        off["o_broken_tackle_rate"] = (r["rushing_broken_tackles"] / c).reindex(off.index)
    except Exception as e:
        print("  pfr_rushing skipped:", str(e)[:80])
    try:                                                   # ── PFR defence: tackling (a defensive stat by nature)
        df = reg(pd.read_parquet(RAW / "pfr_defense.parquet")).groupby(["game_id", "team"])[["def_missed_tackles", "def_tackles_combined"]].sum()
        mt = (df["def_missed_tackles"] / (df["def_missed_tackles"] + df["def_tackles_combined"]).clip(lower=1))
        own = mt.reindex(off.index)                         # this team's defence
        opp_idx = pd.MultiIndex.from_frame(out[["game_id", "opp"]])
        off["o_missed_tackles_forced"] = mt.reindex(opp_idx).values          # what the OPPONENT's defence missed against us
        off["_d_missed_tackle_rate"] = own.values
    except Exception as e:
        print("  pfr_defense skipped:", str(e)[:80])
    key = out.set_index(["season", "week", "team"])["game_id"]

    def ngs(fname, wcol, cols):
        d = pd.read_parquet(RAW / fname)
        d = d[(d["season_type"] == "REG") & (d["week"] > 0)].copy()
        d["team"] = d["team_abbr"].replace({"LAR": "LA"})
        res = {}
        for src, nm in cols:
            v = d[d[src].notna() & (d[wcol] > 0)]
            num = (v[src] * v[wcol]).groupby([v["season"], v["week"], v["team"]]).sum()
            w = v.groupby(["season", "week", "team"])[wcol].sum()
            x = (num / w)
            x.index = pd.MultiIndex.from_arrays([key.reindex(x.index).values, x.index.get_level_values(2)], names=["game_id", "team"])
            res[nm] = x[x.index.get_level_values(0).notna()]
        return res
    for fname, wcol, cols in (
            ("ngs_passing.parquet", "attempts", [("avg_time_to_throw", "ngs_time_to_throw"), ("aggressiveness", "ngs_aggressiveness"),
                                                 ("completion_percentage_above_expectation", "ngs_cpoe"), ("avg_air_yards_to_sticks", "ngs_air_to_sticks"),
                                                 ("avg_air_yards_differential", "ngs_air_yards_diff")]),
            ("ngs_rushing.parquet", "rush_attempts", [("rush_yards_over_expected_per_att", "ngs_ryoe"), ("efficiency", "ngs_rush_efficiency"),
                                                      ("percent_attempts_gte_eight_defenders", "ngs_stacked_box"), ("avg_time_to_los", "ngs_time_to_los")]),
            ("ngs_receiving.parquet", "targets", [("avg_separation", "ngs_separation"), ("avg_cushion", "ngs_cushion"),
                                                  ("avg_yac_above_expectation", "ngs_yac_over_expected")])):
        try:
            for nm, x in ngs(fname, wcol, cols).items():
                off["o_" + nm] = x[~x.index.duplicated()].reindex(off.index)
        except Exception as e:
            print(f"  {fname} skipped:", str(e)[:80])
    off = off.reset_index()
    # defence = the opponent's offence in the same game
    ocols = [c for c in off.columns if c.startswith("o_")]
    opp = off[["game_id", "team"] + ocols].rename(columns={"team": "opp", **{c: "d_" + c[2:] for c in ocols}})
    res = out[["game_id", "team", "opp"]].merge(off, on=["game_id", "team"], how="left").merge(opp, on=["game_id", "opp"], how="left")
    if "_d_missed_tackle_rate" in res.columns:
        res["d_missed_tackle_rate"] = res.pop("_d_missed_tackle_rate")
    return res.drop(columns=["opp"])


# ──── team-game statistics ────────────────────────────────────────────────────────────────────
def game_feats(y):
    d = pd.read_parquet(_pbp(y), columns=COLS)
    d = d[(d.season_type == "REG") & d.posteam.notna() & (d.posteam != "") & d.defteam.notna()].copy()
    d = d.merge(_participation(), on=["game_id", "play_id"], how="left")
    d = d.merge(_ftn(), on=["game_id", "play_id"], how="left", suffixes=("", "_ftn"))
    scrim = d.play_type.isin(["pass", "run"]) & d.epa.notna() & (d.qb_kneel != 1) & (d.qb_spike != 1)
    s = d[scrim].copy()
    s["is_pass"] = (s.play_type == "pass").astype(float); s["is_run"] = 1 - s.is_pass
    db = s[(s.pass_attempt == 1) | (s.qb_scramble == 1)]
    att = s[(s.pass_attempt == 1) & (s.sack != 1)]
    ru = s[s.play_type == "run"]
    F = {}
    def both(name, off_series, def_series):
        F["o_" + name] = off_series; F["d_" + name] = def_series
    def mean_by(frame, col):
        return frame.groupby(["game_id", "posteam"])[col].mean(), frame.groupby(["game_id", "defteam"])[col].mean()
    def rate(frame, mask):
        f = frame.assign(_m=mask.astype(float))
        return f.groupby(["game_id", "posteam"])._m.mean(), f.groupby(["game_id", "defteam"])._m.mean()
    # ── baseline pieces ──
    both("pass_epa", *mean_by(s[s.play_type == "pass"], "epa")); both("rush_epa", *mean_by(ru, "epa"))
    sk = s[s.play_type == "pass"].assign(v=lambda x: np.where(x.sack == 1, x.epa, 0.0)); both("sack_epa", *mean_by(sk, "v"))
    # ── efficiency shape ──
    both("success", *mean_by(s, "success")); both("pass_success", *mean_by(s[s.play_type == "pass"], "success")); both("rush_success", *mean_by(ru, "success"))
    both("epa_all", *mean_by(s, "epa"))
    both("epa_capped", *mean_by(s.assign(c=s.epa.clip(-2.5, 2.5)), "c"))
    both("explosive_pass", *rate(att, att.yards_gained >= 20)); both("explosive_rush", *rate(ru, ru.yards_gained >= 10))
    both("stuffed_rush", *rate(ru, ru.yards_gained <= 0))
    both("early_down_epa", *mean_by(s[s.down <= 2], "epa")); both("late_down_epa", *mean_by(s[s.down >= 3], "epa"))
    both("first_down_epa", *mean_by(s[s.down == 1], "epa"))
    both("early_down_success", *mean_by(s[s.down <= 2], "success"))
    td = s[(s.third_down_converted == 1) | (s.third_down_failed == 1)]; both("third_down_conv", *mean_by(td, "third_down_converted"))
    both("third_long_rate", *rate(s[s.down == 3], s[s.down == 3].ydstogo >= 7))
    both("redzone_epa", *mean_by(s[s.yardline_100 <= 20], "epa")); both("redzone_td", *mean_by(s[s.yardline_100 <= 20], "touchdown"))
    both("backed_up_epa", *mean_by(s[s.yardline_100 >= 80], "epa"))
    nz = s[s.wp.between(0.2, 0.8)]; both("neutral_epa", *mean_by(nz, "epa")); both("neutral_pass_rate", *mean_by(nz, "is_pass"))
    both("first_half_epa", *mean_by(s[s.qtr <= 2], "epa")); both("second_half_epa", *mean_by(s[s.qtr >= 3], "epa"))
    both("q4_epa", *mean_by(s[s.qtr == 4], "epa")); both("two_minute_epa", *mean_by(s[s.half_seconds_remaining <= 120], "epa"))
    both("first_down_rate", *mean_by(s, "first_down"))
    # ── passing detail ──
    both("cpoe", *mean_by(att[att.cpoe.notna()], "cpoe")); both("adot", *mean_by(att[att.air_yards.notna()], "air_yards"))
    both("air_epa", *mean_by(att[att.air_epa.notna()], "air_epa")); both("yac_epa", *mean_by(att[att.yac_epa.notna()], "yac_epa"))
    both("comp_pct", *mean_by(att, "complete_pass")); both("ypa", *mean_by(att, "yards_gained"))
    both("deep_rate", *rate(att[att.air_yards.notna()], att[att.air_yards.notna()].air_yards >= 20))
    both("sack_rate", *rate(db, db.sack == 1)); both("qb_hit_rate", *rate(db, db.qb_hit == 1)); both("int_rate", *rate(att, att.interception == 1))
    both("scramble_rate", *rate(db, db.qb_scramble == 1)); both("scramble_epa", *mean_by(db.assign(v=np.where(db.qb_scramble == 1, db.epa, 0.0)), "v"))
    both("pass_oe", *mean_by(s[s.pass_oe.notna()], "pass_oe")); both("pass_rate", *mean_by(s, "is_pass"))
    both("shotgun_rate", *mean_by(s, "shotgun")); both("no_huddle_rate", *mean_by(s, "no_huddle"))
    fl = db[db.was_pressure.notna()]
    if len(fl):
        fl = fl.assign(pr=fl.was_pressure.astype(float))
        both("pressure_rate", *mean_by(fl, "pr")); both("clean_epa", *mean_by(fl[fl.pr == 0], "epa")); both("pressured_epa", *mean_by(fl[fl.pr == 1], "epa"))
        both("sack_per_pressure", *mean_by(fl[fl.pr == 1], "sack"))
        tt = db[db.time_to_throw.notna()]; both("time_to_throw", *mean_by(tt, "time_to_throw"))
        bz = db[db.number_of_pass_rushers.notna()]; both("blitz_rate", *rate(bz, bz.number_of_pass_rushers >= 5)); both("blitz_epa", *mean_by(bz[bz.number_of_pass_rushers >= 5], "epa"))
        bx = ru[ru.defenders_in_box.notna()]; both("box_count", *mean_by(bx, "defenders_in_box")); both("light_box_epa", *mean_by(bx[bx.defenders_in_box <= 6], "epa"))
    # ── rushing detail ──
    both("ypc", *mean_by(ru, "yards_gained")); both("tfl_rate", *rate(ru, ru.tackled_for_loss == 1))
    both("short_yardage_conv", *mean_by(s[(s.ydstogo <= 2) & (s.down >= 3)], "first_down"))
    # ── turnovers and ball security ──
    both("fumble_rate", *rate(s, s.fumble == 1)); both("fumble_lost_rate", *rate(s, s.fumble_lost == 1))
    to = s.assign(v=((s.interception == 1) | (s.fumble_lost == 1)).astype(float)); both("turnover_rate", *mean_by(to, "v"))
    both("turnover_epa", *mean_by(s.assign(v=np.where((s.interception == 1) | (s.fumble_lost == 1), s.epa, 0.0)), "v"))
    # ── drives and series ──
    dr = s.groupby(["game_id", "posteam", "defteam", "fixed_drive"]).agg(res=("fixed_drive_result", "first"), n=("play_id", "size"), start=("yardline_100", "first"), first_downs=("first_down", "sum")).reset_index()
    dr["pts"] = dr.res.map({"Touchdown": 7.0, "Field goal": 3.0}).fillna(0.0); dr["score"] = (dr.pts > 0).astype(float)
    dr["three_out"] = ((dr.n <= 3) & (dr.res == "Punt")).astype(float); dr["td"] = (dr.res == "Touchdown").astype(float)
    for nm, col in (("pts_per_drive", "pts"), ("drive_score_rate", "score"), ("three_and_out", "three_out"), ("drive_td_rate", "td"), ("start_field_pos", "start"), ("plays_per_drive", "n")):
        both(nm, dr.groupby(["game_id", "posteam"])[col].mean(), dr.groupby(["game_id", "defteam"])[col].mean())
    both("drives", dr.groupby(["game_id", "posteam"]).size().astype(float), dr.groupby(["game_id", "defteam"]).size().astype(float))
    se_ = s.drop_duplicates(["game_id", "posteam", "series"]); both("series_success", *mean_by(se_[se_.series_success.notna()], "series_success"))
    # ── fourth downs, penalties, pace ──
    d4 = d[(d.down == 4) & d.play_type.isin(["pass", "run", "punt", "field_goal"])]
    both("fourth_go_rate", *rate(d4, d4.play_type.isin(["pass", "run"])))
    go = d4[d4.play_type.isin(["pass", "run"]) & d4.epa.notna()]; both("fourth_go_epa", go.groupby(["game_id", "posteam"]).epa.sum(), go.groupby(["game_id", "defteam"]).epa.sum())
    pen = d[(d.penalty == 1) & d.penalty_team.notna()]
    py = pen.groupby(["game_id", "penalty_team"]).penalty_yards.sum(); py.index.names = ["game_id", "posteam"]
    F["o_penalty_yards"] = py; F["o_penalties"] = pen.groupby(["game_id", "penalty_team"]).size().astype(float).rename_axis(["game_id", "posteam"])
    both("plays", s.groupby(["game_id", "posteam"]).size().astype(float), s.groupby(["game_id", "defteam"]).size().astype(float))
    both("dropbacks", db.groupby(["game_id", "posteam"]).size().astype(float), db.groupby(["game_id", "defteam"]).size().astype(float))
    # ── FTN charting (2022+): scheme and ball placement ──
    if "is_play_action" in s.columns and s["is_play_action"].notna().any():
        fa = att[att.is_catchable_ball.notna()]; fd_ = db[db.is_play_action.notna()]; fs = s[s.is_motion.notna()]
        for nm, frame, col in (("play_action_rate", fd_, "is_play_action"), ("motion_rate", fs, "is_motion"), ("screen_rate", fd_, "is_screen_pass"),
                               ("rpo_rate", fs, "is_rpo"), ("out_of_pocket_rate", fd_, "is_qb_out_of_pocket"), ("int_worthy_rate", fa, "is_interception_worthy"),
                               ("catchable_rate", fa, "is_catchable_ball"), ("contested_rate", fa, "is_contested_ball"), ("created_reception_rate", fa, "is_created_reception"),
                               ("ftn_drop_rate", fa, "is_drop"), ("qb_fault_sack_rate", fd_, "is_qb_fault_sack")):
            both(nm, *mean_by(frame.assign(_v=frame[col].astype(float)), "_v"))
        both("play_action_epa", *mean_by(fd_[fd_.is_play_action == True], "epa")); both("no_play_action_epa", *mean_by(fd_[fd_.is_play_action == False], "epa"))
        both("motion_epa", *mean_by(fs[fs.is_motion == True], "epa"))
        bl_ = fd_[fd_.n_blitzers.notna()]; both("ftn_blitz_rate", *rate(bl_, bl_.n_blitzers >= 1)); both("ftn_pass_rushers", *mean_by(bl_[bl_.n_pass_rushers.notna()], "n_pass_rushers"))
    # ── special teams and kicking ──
    for nm, pt in (("punt_epa", "punt"), ("kickoff_epa", "kickoff"), ("fg_epa", "field_goal")):
        x = d[(d.play_type == pt) & d.epa.notna()]
        both(nm, x.groupby(["game_id", "posteam"]).epa.sum(), x.groupby(["game_id", "defteam"]).epa.sum())
    fg = d[(d.play_type == "field_goal") & d.fg_prob.notna()]
    if len(fg):
        fg = fg.assign(oe=(fg.field_goal_result == "made").astype(float) - fg.fg_prob)
        both("fg_over_expected", fg.groupby(["game_id", "posteam"]).oe.sum(), fg.groupby(["game_id", "defteam"]).oe.sum())
    # ── win probability / leverage ──
    both("wpa", s[s.wpa.notna()].groupby(["game_id", "posteam"]).wpa.sum(), s[s.wpa.notna()].groupby(["game_id", "defteam"]).wpa.sum())
    hl = s[s.wp.between(0.1, 0.9)]; both("competitive_epa", *mean_by(hl, "epa"))
    out = []
    for k, v in F.items():
        v = v.rename(k); v.index.names = ["game_id", "team"]; out.append(v)
    t = pd.concat(out, axis=1).reset_index(); t["season"] = y
    return t


# ──── the screen ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Screen candidate statistics against the model's results inputs")
    ap.add_argument("--first", type=int, default=2021, help="first test season (the season before it is the prior)")
    ap.add_argument("--last", type=int, default=None, help="last test season (default: last completed season)")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    first, top = a.first, a.top
    sched = pd.read_parquet(RAW / "schedules.parquet", columns=["season", "game_type", "home_score"])
    sched = sched[sched.game_type.str.upper() == "REG"]
    done = sched.groupby("season").home_score.apply(lambda v: v.notna().all())
    last = a.last or int(done[done].index.max())
    print(f"building team-game features {first - 1}-{last} ..."); sys.stdout.flush()
    TG = pd.concat([game_feats(y) for y in range(first - 1, last + 1)], ignore_index=True)
    g = pd.read_parquet(RAW / "schedules.parquet")
    g = g[(g.game_type.str.upper() == "REG") & g.home_score.notna() & g.season.between(first - 1, last)].copy(); g["margin"] = g.home_score - g.away_score
    wk = g.set_index("game_id").week
    TG["week"] = TG.game_id.map(wk); TG = TG[TG.week.notna()]
    pts = pd.concat([g.assign(team=g.home_team, pd_=g.margin, win=(g.margin > 0).astype(float), close=(g.margin.abs() <= 8).astype(float))[["game_id", "team", "pd_", "win", "close"]],
                     g.assign(team=g.away_team, pd_=-g.margin, win=(g.margin < 0).astype(float), close=(g.margin.abs() <= 8).astype(float))[["game_id", "team", "pd_", "win", "close"]]])
    TG = TG.merge(pts, on=["game_id", "team"])
    TG["o_close_game_wins"] = np.where(TG.close == 1, TG.win - 0.5, 0.0)          # close-game record above .500
    TG = TG.merge(extra_feats(TG, g), on=["game_id", "team"], how="left")       # PFR charting + NGS tracking
    FEATS = [c for c in TG.columns if c.startswith(("o_", "d_"))] + ["pd_"]
    cover = TG.groupby("season")[FEATS].apply(lambda x: x.notna().mean())
    THIN = [c for c in FEATS if (cover[c] > 0.5).sum() < len(cover)]             # not available in every season screened
    print(f"{len(THIN)} statistics are missing in some seasons (FTN starts 2022): they are screened on the seasons they cover")
    print(f"{len(FEATS)} raw team-game statistics, {len(TG)} team-games"); sys.stdout.flush()

    # walk-forward blend
    prior = {y: TG[TG.season == y].groupby("team")[FEATS].mean() for y in range(first - 1, last)}
    rows = []
    for y in range(first, last + 1):
        s_ = TG[TG.season == y]; gy = g[g.season == y]; pr = prior[y - 1]
        for w_ in sorted(gy.week.unique()):
            past = s_[s_.week < w_]
            cur = past.groupby("team")[FEATS].mean(); n = past.groupby("team").size()
            K = 4.0 if w_ <= 9 else 3.0
            teams = sorted(set(gy.home_team) | set(gy.away_team))
            cur = cur.reindex(teams); nn = n.reindex(teams).fillna(0.0); p0 = pr.reindex(teams)
            wt = (nn / (nn + K)).values[:, None]
            bl = pd.DataFrame(np.where(np.isnan(cur.values), p0.values, wt * cur.values + (1 - wt) * np.where(np.isnan(p0.values), cur.values, p0.values)), index=teams, columns=FEATS)
            bl = bl.fillna(bl.mean())
            for r in gy[gy.week == w_].itertuples():
                f = bl.loc[r.home_team] - bl.loc[r.away_team]
                rows.append({"season": y, "week": w_, "margin": r.margin, "line": r.spread_line, "home": 0.0 if str(r.location).lower() == "neutral" else 1.0, **f.to_dict()})
    D = pd.DataFrame(rows).fillna(0.0)
    BASE = list(BASELINE)
    def ols(X, y):
        b, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ b
        return b, np.sqrt(np.diag(res.var(ddof=X.shape[1]) * np.linalg.pinv(X.T @ X)))
    def loso(cols):
        err = np.zeros(len(D)); m = D.margin.values
        for y in sorted(D.season.unique()):
            tr, te = (D.season != y).values, (D.season == y).values
            X = np.column_stack([D.home.values[tr]] + [D[c].values[tr] for c in cols]); b, _ = ols(X, m[tr])
            err[te] = np.abs(np.column_stack([D.home.values[te]] + [D[c].values[te] for c in cols]) @ b - m[te])
        return err
    e0 = loso(BASE)
    print(f"\nbaseline (today's results inputs): MAE {e0.mean():.3f} on {len(D)} games; closing line MAE {(D.line - D.margin).abs().mean():.3f}")
    res = []
    for f in FEATS:
        if f in BASE: continue
        e = loso(BASE + [f]); dd = e - e0
        X = np.column_stack([D.home] + [D[c] for c in BASE + [f]]); b, s = ols(X, D.margin.values)
        zc = (D[f] - D[f].mean()) / (D[f].std() or 1.0)
        by = [float(dd[(D.season == y).values].mean()) for y in sorted(D.season.unique())]
        v = D[D.line.notna()]
        res.append({"feature": f, "d_mae": dd.mean(), "se": dd.std(ddof=1) / np.sqrt(len(dd)), "t_coef": b[-1] / s[-1] if s[-1] > 0 else 0.0,
                    "pts_per_sd": b[-1] * D[f].std(), "seasons_better": int(sum(x < 0 for x in by)),
                    "r_vs_line": float(np.corrcoef(D.loc[v.index, f], v.margin - v.line)[0, 1]), "partial_seasons": f in THIN})
    R = pd.DataFrame(res); R["z"] = R.d_mae / R.se
    R = R.sort_values("z")
    print(f"\nTOP {top} (most helpful beyond the baseline):")
    print(R.head(top).round(3).to_string(index=False))
    print("\nBOTTOM 8 (adding them hurts most):")
    print(R.tail(8).round(3).to_string(index=False))
    passed = R[(R.z <= -2.5) & (R.seasons_better >= 4)]
    print(f"\ncandidates clearing the bar (Δ better than 2.5 se AND better in 4+ of 5 seasons): {len(passed)} of {len(R)}")
    print(passed.round(3).to_string(index=False) if len(passed) else "  none")
    print(f"\nfeatures with |corr| vs (margin − closing line) above 0.05: ", R[R.r_vs_line.abs() > 0.05][["feature", "r_vs_line"]].round(3).values.tolist())
    R.to_csv(PROC / "feature_screen.csv", index=False)
    print(f"\nsaved -> {PROC / 'feature_screen.csv'}")


if __name__ == "__main__":
    main()
