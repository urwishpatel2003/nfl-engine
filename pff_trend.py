"""
pff_trend.py  —  week-to-week movement of the PFF grades: who is rising, falling, swinging
==========================================================================================
PFF publishes SEASON-TO-DATE grades, so one pull says nothing about direction. The weekly pull
keeps a dated copy of every table in data/processed/pff_history/ (pff_assemble.py --week N, plus
the unit-report and scheme tables copied by hand); this script turns those snapshots into the
movement between them.

    python pff_trend.py              # build the two tables, print the movers
    python pff_trend.py --test       # does the team trend predict the NEXT week beyond the line?

Inputs  (local only, licensed):  data/processed/pff_history/pff_team_grades_<S>_wkNN.parquet
                                 data/processed/pff_history/pff_grades_<S>_wkNN.parquet
                                 data/processed/pff_history/pff_season_<role>_<S>_wkNN.parquet
Outputs (git-ignored, ship with the deploy like every pff_*.parquet):
    data/processed/pff_trend_teams.parquet     one row per team x grade category
    data/processed/pff_trend_players.parquet   one row per player x role

How a single stretch is recovered from two season-to-date grades. A season grade is, to a close
approximation, the playing-time-weighted mean of the game grades, so the stretch between two
snapshots is
        last = (n_now * G_now - n_prev * G_prev) / (n_now - n_prev)
with n = games for a team and snaps / dropbacks / routes / carries for a player. It is an
APPROXIMATION (PFF's own conversion is not exactly linear; small n can land outside 0-100, so
players are clipped and need MIN_SNAPS in the stretch) — good for ranking movers, not a grade to
quote. Columns:
    season     the season-to-date grade at the latest snapshot
    prev       the same grade at the previous snapshot
    delta      season - prev            (how far the season grade itself moved)
    last       the recovered grade of the stretch since the previous snapshot
    trend      last - prev              (the newest stretch against the body of work before it)
    swing      sd of every stretch's trend over the snapshots (teams; needs three snapshots)
    tag        up / down (trend beyond +-1 sd of the league's trends), swing (top-quartile swing
               without a trend), steady

A MODEL INPUT SINCE 2026-11-10 (owner's call): ml/trend.py turns the OVERALL-grade `trend` of
the two teams into a capped margin term for the week right after the snapshot — so this script
must run at every weekly pull, after the unit reports are copied into pff_history/, or the term
is silent that week. The season-to-date grades still feed the roster-talent units separately
(ml/squad._pff_table). `--test` measures whether the trend carries information about the next
week beyond the closing line on every snapshot pair on disk — 25 games when the term was wired
(slope +0.142 +/- 0.092 pts per grade point, t +1.5); the results-based version of the idea
(last three games vs the season mean) added nothing over 2021-25 (t +0.9). Re-run --test at
every pull and read it next to the with/without check on the Model record page.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
PROC = ROOT / "data" / "processed"
HIST = PROC / "pff_history"
RAW = ROOT / "data" / "raw"

# team-table grade columns -> display name (order = the order of the premium table)
TEAM_CATS = {
    "grades_overall": "Overall", "grades_offense": "Offense", "grades_pass": "Passing",
    "grades_pass_block": "Pass block", "grades_pass_route": "Receiving", "grades_run": "Rushing",
    "grades_run_block": "Run block", "grades_defense": "Defense", "grades_run_defense": "Run defense",
    "grades_tackle": "Tackling", "grades_pass_rush_defense": "Pass rush", "grades_coverage_defense": "Coverage",
}
# unit-report stem -> (role label, grade column, playing-time column, minimum playing time in the
# stretch for a recovered grade to be shown). The minimums are roughly one game's worth of work.
ROLES = {
    "passing":       ("Passing",    "grades_pass",              "dropbacks",              15),
    "receiving":     ("Receiving",  "grades_pass_route",        "routes",                 15),
    "rushing":       ("Rushing",    "grades_run",               "attempts",                8),
    "pass_blocking": ("Pass block", "grades_pass_block",        "snap_counts_pass_block", 15),
    "run_blocking":  ("Run block",  "grades_run_block",         "snap_counts_run_block",  12),
    "pass_rush":     ("Pass rush",  "grades_pass_rush_defense", "snap_counts_pass_rush",  12),
    "coverage":      ("Coverage",   "grades_coverage_defense",  "snap_counts_coverage",   15),
    "defense":       ("Defense",    "grades_defense",           "snap_counts_defense",    20),
}


# ──── snapshots ───────────────────────────────────────────────────────────────────────────────
def snapshots(stem: str, season: int) -> dict:
    """{week: path} of the dated copies of one table. Mid-week copies (…_wk08_fri) are skipped:
    a trend is measured between completed weeks."""
    out = {}
    for p in HIST.glob(f"{stem}_{season}_wk*.parquet"):
        m = re.fullmatch(rf"{re.escape(stem)}_{season}_wk(\d+)", p.stem)
        if m:
            out[int(m.group(1))] = p
    return dict(sorted(out.items()))


def _recover(n1, g1, n0, g0):
    """Grade of the stretch between two season-to-date grades (see the module docstring)."""
    dn = n1 - n0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(dn > 0, (n1 * g1 - n0 * g0) / dn, np.nan)


# ──── teams ───────────────────────────────────────────────────────────────────────────────────
def team_stretches(season: int) -> pd.DataFrame:
    """Long table: team, cat, week (snapshot), games, season grade, the recovered stretch grade."""
    snaps = snapshots("pff_team_grades", season)
    rows, prev = [], None
    for wk, path in snaps.items():
        d = pd.read_parquet(path).set_index("team")
        d["games"] = d[["wins", "losses", "ties"]].fillna(0).sum(axis=1)
        for col in TEAM_CATS:
            if col not in d.columns:
                continue
            if prev is None:
                last = d[col].astype(float).values                      # the opening stretch is the grade itself
                step = np.full(len(d), np.nan)
            else:
                p = prev.reindex(d.index)
                raw = _recover(d["games"].values, d[col].astype(float).values, p["games"].values, p[col].astype(float).values)
                # the stretch against the body of work before it, UNCLIPPED: a team season grade
                # is not a plain mean of game grades (GB 67.4 → 71.3 in one game "recovers" to
                # 102), so the recovered number is a ranking device, never shown as a grade
                step = raw - p[col].astype(float).values
                last = np.clip(raw, 0, 100)
            rows.append(pd.DataFrame({"team": d.index, "cat": col, "week": wk, "games": d["games"].values,
                                      "season": d[col].astype(float).values, "last": last, "step": step}))
        prev = d
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def team_trend(season: int) -> pd.DataFrame:
    st = team_stretches(season)
    if st.empty or st["week"].nunique() < 2:
        return pd.DataFrame()
    weeks = sorted(st["week"].unique())
    now, before = weeks[-1], weeks[-2]
    cur = st[st["week"] == now].set_index(["team", "cat"])
    prv = st[st["week"] == before].set_index(["team", "cat"])
    out = cur[["games", "season", "last"]].copy()
    out["prev"] = prv["season"].reindex(out.index)
    out["delta"] = out["season"] - out["prev"]
    out["trend"] = cur["step"]
    # swing = how uneven the stretches have been: sd of every stretch's step (needs two steps,
    # i.e. three snapshots)
    out["swing"] = st.groupby(["team", "cat"])["step"].std().reindex(out.index) if len(weeks) >= 3 else np.nan
    out = out.reset_index()
    # tags are relative to the league this week, per category: a 6-point move in pass blocking
    # is routine, the same move in the overall grade is not
    z = out.groupby("cat")["trend"].transform(lambda v: (v - v.mean()) / (v.std() or 1.0))
    q = out.groupby("cat")["swing"].transform(lambda v: v.quantile(0.75))
    out["tag"] = np.where(z >= 1, "up", np.where(z <= -1, "down", np.where(out["swing"] > q, "swing", "steady")))
    out.loc[out["trend"].isna(), "tag"] = "bye"                          # no game since the previous snapshot
    out["label"] = out["cat"].map(TEAM_CATS)
    out["season_yr"], out["through_week"], out["prev_week"] = season, now, before
    out["stretches"] = ",".join(str(w) for w in weeks)
    return out


# ──── players ─────────────────────────────────────────────────────────────────────────────────
def player_trend(season: int) -> pd.DataFrame:
    rows = []
    for stem, (label, gcol, ncol, min_n) in ROLES.items():
        snaps = snapshots(f"pff_season_{stem}", season)
        if len(snaps) < 2:
            continue
        (w0, p0), (w1, p1) = list(snaps.items())[-2:]
        a, b = pd.read_parquet(p1), pd.read_parquet(p0)
        if gcol not in a.columns or ncol not in a.columns:
            continue
        b = b.drop_duplicates("player_id").set_index("player_id")
        a = a.drop_duplicates("player_id")
        n1, g1 = a[ncol].astype(float).values, a[gcol].astype(float).values
        n0 = b[ncol].astype(float).reindex(a["player_id"]).fillna(0.0).values
        g0 = b[gcol].astype(float).reindex(a["player_id"]).values
        new = np.isnan(g0)                                                # not in the previous snapshot
        last = np.where(new, g1, _recover(n1, g1, n0, np.nan_to_num(g0)))
        d = pd.DataFrame({"pff_id": a["player_id"].values, "player": a["player"].values, "team": a["team"].values,
                          "position": a["position"].values, "role": label, "n_season": n1, "n_last": n1 - n0,
                          "season": g1, "prev": g0, "last": np.clip(last, 0, 100), "min_n": min_n,
                          "through_week": w1, "prev_week": w0})
        d = d[d["n_last"] >= min_n]                                       # played enough in the stretch to say anything
        d["delta"] = d["season"] - d["prev"]
        d["trend"] = d["last"] - d["prev"]
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    # the headline grade's path over every snapshot of the roster file (season-to-date at each)
    hist = snapshots("pff_grades", season)
    path = None
    for wk, p in hist.items():
        g = pd.read_parquet(p, columns=["pff_id", "pff_grade"]).drop_duplicates("pff_id").set_index("pff_id")["pff_grade"].rename(f"wk{wk:02d}")
        path = g.to_frame() if path is None else path.join(g, how="outer")
    if path is not None:
        steps = path.diff(axis=1).iloc[:, 1:]
        out["path"] = out["pff_id"].map(path.round(1).apply(lambda r: [None if pd.isna(v) else float(v) for v in r], axis=1))
        out["swing"] = out["pff_id"].map(steps.std(axis=1)) if steps.shape[1] >= 2 else np.nan
        out["path_weeks"] = ",".join(c[2:] for c in path.columns)
    out["season_yr"] = season
    return out


# ──── does it predict? ────────────────────────────────────────────────────────────────────────
def test(season: int) -> None:
    """Trend known after snapshot k (stretch since k-1 vs the body of work before it) against
    the games of the weeks up to the next snapshot: actual margin minus the closing line, home
    perspective, on (home trend - away trend). Also the same on the plain season grade."""
    st = team_stretches(season)
    weeks = sorted(st["week"].unique()) if len(st) else []
    s = pd.read_parquet(RAW / "schedules.parquet")
    s = s[(s["season"] == season) & (s["game_type"].str.upper() == "REG") & s["home_score"].notna() & s["spread_line"].notna()]
    rows = []
    for i in range(1, len(weeks)):
        k, before = weeks[i], weeks[i - 1]
        nxt = weeks[i + 1] if i + 1 < len(weeks) else 99
        a = st[(st["week"] == k) & (st["cat"] == "grades_overall")].set_index("team")
        b = st[(st["week"] == before) & (st["cat"] == "grades_overall")].set_index("team")
        tr = a["step"]                                                       # unclipped stretch - body of work
        lvl = a["season"]
        g = s[(s["week"] > k) & (s["week"] <= min(nxt, k + 1))]              # only the NEXT week: a trend is short-lived
        for r in g.itertuples():
            if r.home_team in tr.index and r.away_team in tr.index and pd.notna(tr[r.home_team]) and pd.notna(tr[r.away_team]):
                rows.append({"snap": k, "week": r.week, "trend": tr[r.home_team] - tr[r.away_team],
                             "level": lvl[r.home_team] - lvl[r.away_team],
                             "vs_line": (r.home_score - r.away_score) - r.spread_line, "margin": r.home_score - r.away_score})
    d = pd.DataFrame(rows)
    print(f"PFF team trend vs the next week — snapshots {weeks}, {len(d)} games "
          f"({d.groupby('week').size().to_dict() if len(d) else {}})")
    if len(d) < 10:
        print("  too few games to fit anything"); return

    def fit(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        b = np.cov(x, y, ddof=1)[0, 1] / x.var(ddof=1); a = y.mean() - b * x.mean()
        res = y - a - b * x
        return b, float(np.sqrt(res.var(ddof=2) / (len(x) * x.var(ddof=0)))), float(np.corrcoef(x, y)[0, 1])
    for name, col in (("trend (newest stretch - body of work)", "trend"), ("level (season grade)", "level")):
        for yname, ycol in (("actual - closing line", "vs_line"), ("actual margin", "margin")):
            b, se, r = fit(d[col], d[ycol])
            print(f"  {name:40} -> {yname:22} slope {b:+.3f} +/- {se:.3f} pts per grade point  (t {b / se:+.2f}, r {r:+.2f})")
    side = np.sign(d["trend"]); ok = (side != 0) & (d["vs_line"] != 0)
    w = int((side[ok] == np.sign(d["vs_line"][ok])).sum())
    print(f"  backing the team with the better trend against the line: {w}-{int(ok.sum()) - w}")
    print("  a slope within two standard errors of zero is no evidence; re-run as snapshots accumulate")


# ──── cli ─────────────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Week-to-week PFF grade movement from the dated snapshots")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--test", action="store_true", help="measure the team trend against the next week's results")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    if a.test:
        test(a.season); return
    tt = team_trend(a.season)
    pt = player_trend(a.season)
    if tt.empty:
        print("need at least two team snapshots in pff_history/"); return
    tt.to_parquet(PROC / "pff_trend_teams.parquet", index=False)
    print(f"teams: {tt['team'].nunique()} x {tt['cat'].nunique()} categories, week {int(tt['prev_week'].iloc[0])} -> {int(tt['through_week'].iloc[0])}"
          f" (stretches {tt['stretches'].iloc[0]}) -> pff_trend_teams.parquet")
    o = tt[tt["cat"] == "grades_overall"].sort_values("trend", ascending=False)
    cols = ["team", "season", "prev", "delta", "last", "trend", "swing", "tag"]
    print("\nOVERALL — rising"); print(o.head(a.top // 2)[cols].round(1).to_string(index=False))
    print("\nOVERALL — falling"); print(o.dropna(subset=["trend"]).tail(a.top // 2)[cols].round(1).to_string(index=False))
    print("\nOVERALL — swinging most"); print(o.sort_values("swing", ascending=False).head(a.top // 2)[cols].round(1).to_string(index=False))
    if pt.empty:
        print("\nplayers: need two snapshots of the unit reports (pff_season_*_wkNN) — archived from this pull on"); return
    pt.to_parquet(PROC / "pff_trend_players.parquet", index=False)
    print(f"\nplayers: {len(pt)} player-roles with enough work in the stretch -> pff_trend_players.parquet")
    for label in ("Passing", "Receiving", "Pass block", "Defense"):
        q = pt[(pt["role"] == label) & pt["trend"].notna()].sort_values("trend", ascending=False)
        pc = ["player", "team", "position", "n_last", "prev", "last", "trend", "season"]
        print(f"\n{label} — up"); print(q.head(5)[pc].round(1).to_string(index=False))
        print(f"{label} — down"); print(q.tail(5)[pc].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
