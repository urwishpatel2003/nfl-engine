"""
replay_season.py — re-predict the season's past weeks with TODAY'S model on what was known then
===============================================================================================
The self-diagnosis harness. The frozen ledger says how the board did; it cannot say how the
model AS IT IS NOW would have done, or which of its pieces earned their place — every week was
predicted by a different version. This replays each week N with the current code and, through a
pandas.read_parquet wrapper (no model code changes), inputs cut to before that week:

    play-by-play, snap counts, PFR files   games of weeks < N
    schedule                               scores of weeks >= N blanked (lines kept)
    injuries                               reports of weeks <= N
    depth chart                            each team's last snapshot before that week's Sunday
                                           (the cumulative depth_charts.parquet keeps every day)
    roster / reserve list                  nflverse's weekly roster for week N (--weekly-rosters,
                                           roster_weekly_<season>.parquet from the weekly_rosters
                                           release; without it today's list is used and says so)
    PFF grades, unit reports, scheme       the newest pff_history snapshot older than week N
                                           (the earliest one when none is — flagged `pff_leak`)

NOT as-of (today's file for every week, so read those pieces with care): team_styles (the scheme
rules and quarterback mobility), coaching scores, the PFF trend (it is zero in every replayed
week — `pff_trend.py --test` is its own check).

The market term (ml/market.py, component `market` → column `c_market`, weeks 2-9 only) IS as-of
by construction: it reads the closing lines of the weeks before N and nothing else, so a replayed
week carries the piece the live board would have carried. `diagnose.py` prices it like any other
piece; `python -m ml.market --test --replay <this file>` re-prices it from the other pieces.

    python replay_season.py --season 2026 --weeks 2 10 --weekly-rosters <file>
    python replay_season.py --season 2026 --week 7 --out wk7.json      # one week, in-process

Output: data/processed/replay_<season>.parquet (git-ignored) — one row per game with the
prediction, every component (home-positive, they sum to the margin), the closing line and the
result. `python diagnose.py` reads it. One subprocess per week: the model caches everything.
Never writes the ledger or the slate cache (it calls `_predict_week`, not `_slate`).
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
HIST = PROC / "pff_history"
CUT_BEFORE = {"snap_counts.parquet", "pfr_defense.parquet", "pfr_passing.parquet",
              "pfr_receiving.parquet", "pfr_rushing.parquet"}
SCORE_COLS = ["home_score", "away_score", "result", "total", "overtime"]


# ──── the as-of overlay: files that replace today's for one week ─────
def _depth_asof(season: int, cutoff: str) -> pd.DataFrame:
    cur_cols = list(pd.read_parquet(RAW / f"depth_{season}_current.parquet").columns)
    d = pd.read_parquet(RAW / "depth_charts.parquet", columns=cur_cols)
    d = d[d["dt"].notna()].copy()
    d["dt"] = d["dt"].astype(str)
    d = d[(d["dt"] >= f"{season}-08-01") & (d["dt"] <= cutoff)]
    return d[d["dt"] == d.groupby("team")["dt"].transform("max")][cur_cols]


def _roster_asof(path: Path, week: int) -> pd.DataFrame:
    w = pd.read_parquet(path)
    # each TEAM's latest week up to N, not the league's: the weekly file only lists teams that
    # play, so a single-week slice dropped the four teams on a bye, their roster rating came back
    # empty, and the market calibration (which re-prices every earlier game) fell back to 0.60
    # for the whole week — weeks 5-10 of the first replay (found 2026-11-23)
    w = w[w["week"] <= week]
    w = w[w["week"] == w.groupby("team")["week"].transform("max")].copy()
    if "gsis_id" in w.columns:                            # a player traded off a bye team: keep his newest row
        w = w.sort_values("week")
        w = w[~(w["gsis_id"].notna() & w.duplicated("gsis_id", keep="last"))]
    w = w.rename(columns={"full_name": "player_name", "gsis_id": "player_id"})   # as ml.refresh does
    w["team"] = w["team"].replace({"AZ": "ARI"})
    if "age" not in w.columns and "birth_date" in w.columns:
        w["age"] = ((pd.Timestamp.now() - pd.to_datetime(w["birth_date"], errors="coerce")).dt.days / 365.25).round(1)
    return w


def _pff_asof(season: int, week: int) -> tuple:
    """{live file name: history file} for the newest snapshot older than `week`, and whether
    any piece had to use a snapshot from that week or later."""
    out, leak = {}, False
    stems = {}
    for f in HIST.glob(f"pff_*_{season}_wk*.parquet"):
        m = re.fullmatch(rf"(pff_.+)_{season}_wk(\d\d)\.parquet", f.name)     # skips _wk08_fri
        if m:
            stems.setdefault(m.group(1), {})[int(m.group(2))] = f
    for stem, by_week in stems.items():
        older = [w for w in by_week if w < week]
        pick = max(older) if older else min(by_week)
        leak = leak or not older
        out[f"{stem}.parquet"] = by_week[pick]
    return out, leak


def _dvoa_asof(season: int, week: int) -> pd.DataFrame | None:
    """The FTN DVOA table as it stood before `week`, in ftn_dvoa.parquet's shape, from the
    'as of week X' archive (data/raw/ftn_dvoa_asof.csv, licensed, local). None without the
    archive — the replay then reads today's table, which leaks, so say so in that case."""
    p = RAW / "ftn_dvoa_asof.csv"
    if not p.exists():
        print("  [replay] no DVOA archive: the DVOA term uses TODAY'S table (leak)", flush=True)
        return None
    d = pd.read_csv(p)
    d = d[d["total"].notna()].copy()
    d["team"] = d["team"].replace({"JAC": "JAX", "LAR": "LA", "LARM": "LA", "LACH": "LAC"})
    cur = d[(d["season"] == season) & (d["after_week"] < week)].sort_values("after_week").groupby("team").tail(1)
    pri = d[d["season"] == season - 1].sort_values("after_week").groupby("team").tail(1).set_index("team")
    if cur.empty:
        return None
    out = pd.DataFrame({"season": season, "team": cur["team"].values, "through_week": cur["after_week"].astype(int).values,
                        "w_l": cur["wl"].astype(str).values,
                        "games": [sum(int(x) for x in str(v).split("-") if x.isdigit()) for v in cur["wl"]]})
    for c in ("total", "wtotal", "off", "def", "st"):
        out[c] = cur[c].astype(float).values * 100.0
    out["prior_wtotal"] = [float(pri["wtotal"].get(t, float("nan"))) * 100.0 for t in out["team"]]
    out["prior_total"] = [float(pri["total"].get(t, float("nan"))) * 100.0 for t in out["team"]]
    return out


def install_asof(season: int, week: int, weekly_rosters: str | None) -> tuple:
    """Make every later pandas.read_parquet in THIS process see the inputs as of `week`.
    Returns (cutoff timestamp, whether a PFF piece had no snapshot old enough). Call before
    importing anything from ml/ or dashboard/ — the model caches what it reads."""
    sch = pd.read_parquet(RAW / "schedules.parquet")
    wk = sch[(sch["season"] == season) & (sch["week"] == week) & (sch["game_type"].astype(str).str.upper() == "REG")]
    days = pd.to_datetime(wk["gameday"])
    sunday = days[days.dt.dayofweek == 6].min() if (days.dt.dayofweek == 6).any() else days.max()
    cutoff = f"{sunday.date()}T13:00:00Z"
    tmp = Path(tempfile.mkdtemp(prefix=f"replay_{season}_{week:02d}_"))
    overlay = {}
    _depth_asof(season, cutoff).to_parquet(tmp / "depth.parquet", index=False)
    overlay[f"depth_{season}_current.parquet"] = tmp / "depth.parquet"
    if weekly_rosters:
        _roster_asof(Path(weekly_rosters), week).to_parquet(tmp / "roster.parquet", index=False)
        overlay[f"rosters_{season}.parquet"] = tmp / "roster.parquet"
    pff, pff_leak = _pff_asof(season, week)
    overlay.update(pff)
    dv = _dvoa_asof(season, week)                          # FTN DVOA as published before this week
    if dv is not None:
        dv.to_parquet(tmp / "ftn_dvoa.parquet", index=False)
        overlay["ftn_dvoa.parquet"] = tmp / "ftn_dvoa.parquet"

    orig = pd.read_parquet

    def read(path, *a, **k):
        name = Path(str(path)).name
        if name in overlay:
            return orig(overlay[name], *a, **k)
        cut = name == f"pbp_{season}.parquet" or name in CUT_BEFORE or name in ("schedules.parquet", "injuries.parquet")
        if not cut:
            return orig(path, *a, **k)
        cols = k.get("columns")
        if cols is not None:                              # the filter needs season + week
            k = dict(k, columns=list(cols) + [c for c in ("season", "week") if c not in cols])
        df = orig(path, *a, **k)
        if not {"season", "week"} <= set(df.columns):
            return df if cols is None else df[list(cols)]
        cur = df["season"] == season
        w = pd.to_numeric(df["week"], errors="coerce")
        if name == "schedules.parquet":
            df = df.copy()
            for c in SCORE_COLS:
                if c in df.columns:
                    df.loc[cur & (w >= week), c] = float("nan")
        elif name == "injuries.parquet":
            df = df[~(cur & (w > week))]
        else:
            df = df[~(cur & (w >= week))]
        return df if cols is None else df[list(cols)]

    pd.read_parquet = read
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "dashboard"))
    return cutoff, pff_leak


def run_week(season: int, week: int, weekly_rosters: str | None) -> dict:
    """Predict one week in this process with every input cut to before it."""
    cutoff, pff_leak = install_asof(season, week, weekly_rosters)
    import server
    d, _ = server._reg_weeks(season)
    games = server._predict_week(season, week, d)
    rows = []
    for g in games:
        rows.append({"game_id": g.get("game_id"), "season": season, "week": week, "home": g.get("home"), "away": g.get("away"),
                     "pred_margin": g.get("pred_margin"), "pred_home": g.get("pred_home"), "pred_away": g.get("pred_away"),
                     "components": g.get("components") or {}, "cal": g.get("cal"), "cal_measured": g.get("cal_measured"),
                     "pff_leak": bool(pff_leak), "roster_asof": bool(weekly_rosters)})
    return {"week": week, "cutoff": cutoff, "games": rows}


# ──── driver ─────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Replay past weeks with today's model on as-of inputs")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--week", type=int, help="one week, in this process (writes --out)")
    ap.add_argument("--weeks", type=int, nargs=2, metavar=("FIRST", "LAST"))
    ap.add_argument("--weekly-rosters", help="roster_weekly_<season>.parquet (nflverse weekly_rosters release)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.week:
        res = run_week(a.season, a.week, a.weekly_rosters)
        Path(a.out or f"replay_{a.season}_wk{a.week:02d}.json").write_text(json.dumps(res, default=str), encoding="utf-8")
        print(f"week {a.week}: {len(res['games'])} games (inputs as of {res['cutoff']})")
        return
    first, last = a.weeks or (2, 2)
    tmp = Path(tempfile.mkdtemp(prefix="replay_out_"))
    rows = []
    for w in range(first, last + 1):
        out = tmp / f"wk{w:02d}.json"
        cmd = [sys.executable, str(Path(__file__)), "--season", str(a.season), "--week", str(w), "--out", str(out)]
        if a.weekly_rosters:
            cmd += ["--weekly-rosters", a.weekly_rosters]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0 or not out.exists():
            print(f"week {w}: FAILED\n{r.stderr[-800:]}", flush=True)
            continue
        rows += json.loads(out.read_text(encoding="utf-8"))["games"]
        print(f"week {w}: ok", flush=True)
    df = pd.DataFrame(rows)
    comp = pd.DataFrame(list(df.pop("components"))).fillna(0.0).add_prefix("c_")
    df = pd.concat([df, comp], axis=1)
    sch = pd.read_parquet(RAW / "schedules.parquet", columns=["game_id", "home_score", "away_score", "spread_line", "location"])
    df = df.merge(sch, on="game_id", how="left")
    df["actual"] = df["home_score"] - df["away_score"]
    try:                                                   # a week at the fallback factor is a broken replay, say so
        from ml.matchup_engine import MARGIN_CALIBRATION
        fell = sorted(df.loc[pd.to_numeric(df["cal"], errors="coerce").round(3) == round(MARGIN_CALIBRATION, 3), "week"].unique())
        if fell:
            print(f"WARNING: weeks {fell} ran at the FALLBACK calibration {MARGIN_CALIBRATION} — an input was missing; do not read them")
    except Exception:
        pass
    dst =PROC / f"replay_{a.season}.parquet"
    df.to_parquet(dst, index=False)
    print(f"saved {len(df)} games -> {dst}")


if __name__ == "__main__":
    main()
