"""
update_sources.py — bring EVERY nflverse source up to date, not just the weekly ones.

`python -m ml.refresh --season 2026` (and the server's daily job) refreshes what the live
prediction reads: play-by-play, schedules, injuries, depth charts, rosters, snap counts and the
four PFR advanced-stat files. Everything else in data/raw was written once by fetch_data.py
through nfl_data_py and then sat there — on 2026-11-17 the tracking files stopped at the 2025
season, the charting file had no 2026 at all (so ml/line could not tell a quarterback-fault
sack from a line's this season) and player stats stopped at 2024. This script is the other
half of the refresh:

    python update_sources.py                 # current season (2026) + the files with no season
    python update_sources.py --season 2026 --also 2025
    python update_sources.py --only ngs_passing ftn_data
    python update_sources.py --dry-run       # download + compare, write nothing

Inputs : nflverse release files over HTTPS (ml.refresh._fetch_first: requests, then curl — the
         work network resets python on the larger files), dynastyprocess' player id table.
Outputs: data/raw/{ngs_passing, ngs_rushing, ngs_receiving, ftn_data, player_stats,
         seasonal_stats, qbr, officials, combine, player_ids}.parquet — each
         keeps its existing columns and earlier seasons; only the named seasons are replaced
         (the all-season files are replaced whole, from the local file's first season on).
Not here: rosters_weekly — its 2026 rows are NOT a download: roster_update.build_2026_roster
         writes a week-0 snapshot there from the live depth chart on every refresh, and that
         snapshot is the roster the model reads (same-day trades); the release's own weekly
         rows lag and would sit beside it. Also not here: the weekly files (ml.refresh), PFF
         (browser pull, licensed), ESPN win rates
         (fetch_espn_winrates.py, browser), the weather archive (python -m ml.weather --archive),
         participation (the league stopped publishing it after 2025), odds (server, keyed).

Run LOCALLY; nothing on the server imports this. No nfl_data_py needed.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
sys.path.insert(0, str(ROOT))
from ml.refresh import _fetch_first, _safe_to_parquet          # noqa: E402

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
IDS_URL = "https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv"

# nflverse renamed the player-stat release (player_stats → stats_player) and some of its columns
# in 2025; the local files keep nfl_data_py's names, which is what engine/composite reads.
STAT_RENAME = {"team": "recent_team", "passing_interceptions": "interceptions",
               "sacks_suffered": "sacks", "sack_yards_lost": "sack_yards"}
# nfl_data_py's season file carried its own share columns; the release has these equivalents
# (the rest — dom, w8dom, ppr_sh, yptmpa, … — stay empty for the new seasons)
SEASONAL_RENAME = {**STAT_RENAME, "target_share": "tgt_sh", "air_yards_share": "ay_sh", "wopr": "wopr_x"}


# ──── helpers ────────────────────────────────────────────────────────
def _span(df: pd.DataFrame) -> str:
    """'2021-2026 wk10' for a file with a season (and week) column, '' otherwise."""
    if "season" not in df.columns or df.empty:
        return f"{len(df):,} rows"
    s = pd.to_numeric(df["season"], errors="coerce")
    out = f"{len(df):,} rows, {int(s.min())}-{int(s.max())}"
    if "week" in df.columns:
        w = pd.to_numeric(df.loc[s == s.max(), "week"], errors="coerce").max()
        if pd.notna(w):
            out += f" wk{int(w)}"
    return out


def _conform(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """The new rows in the OLD file's columns and order (a column the release dropped is
    empty, one it added is left out) — readers never see the schema move under them."""
    for c in old.columns:
        if c not in new.columns:
            new[c] = np.nan
    return new[list(old.columns)]


def _write(name: str, df: pd.DataFrame, old: pd.DataFrame | None, dry: bool) -> str:
    was = _span(old) if old is not None else "new file"
    if not dry:
        _safe_to_parquet(df, RAW / f"{name}.parquet")
    return f"{was}  →  {_span(df)}" + ("  (dry run, not written)" if dry else "")


def _old(name: str) -> pd.DataFrame | None:
    p = RAW / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def _replace_seasons(name: str, frames: dict, dry: bool) -> str:
    """Swap the given seasons' rows into a multi-season file."""
    old = _old(name)
    new = pd.concat(frames.values(), ignore_index=True)
    if old is not None:
        new = _conform(new, old)
        new = pd.concat([old[~old["season"].isin(list(frames))], new], ignore_index=True)
    return _write(name, new, old, dry)


def _replace_whole(name: str, new: pd.DataFrame, dry: bool) -> str:
    """Swap an all-seasons release file in, from the local file's first season on."""
    old = _old(name)
    if old is not None:
        new = _conform(new, old)
        if "season" in old.columns and len(old):
            new = new[pd.to_numeric(new["season"], errors="coerce") >= pd.to_numeric(old["season"], errors="coerce").min()]
    return _write(name, new.reset_index(drop=True), old, dry)


# ──── one function per source ────────────────────────────────────────
def ngs(kind):
    def run(seasons, dry):
        return _replace_whole(f"ngs_{kind}", _fetch_first([f"{NFLVERSE}/nextgen_stats/ngs_{kind}.parquet"]), dry)
    return run


def ftn_data(seasons, dry):
    return _replace_seasons("ftn_data", {s: _fetch_first([f"{NFLVERSE}/ftn_charting/ftn_charting_{s}.parquet"]) for s in seasons}, dry)


def _offence_rows(d: pd.DataFrame) -> pd.DataFrame:
    """The release now lists every player (defenders, kickers, linemen: ~19k rows a season);
    nfl_data_py's file was the ~5.6k who threw, ran or were thrown to. Keep that population."""
    cols = [c for c in ("attempts", "carries", "targets", "receptions") if c in d.columns]
    return d[d[cols].fillna(0).sum(axis=1) > 0] if cols else d


def player_stats(seasons, dry):
    fr = {s: _offence_rows(_fetch_first([f"{NFLVERSE}/stats_player/stats_player_week_{s}.parquet"]).rename(columns=STAT_RENAME)) for s in seasons}
    return _replace_seasons("player_stats", fr, dry)


def seasonal_stats(seasons, dry):
    fr = {s: _offence_rows(_fetch_first([f"{NFLVERSE}/stats_player/stats_player_reg_{s}.parquet"]).rename(columns=SEASONAL_RENAME)) for s in seasons}
    return _replace_seasons("seasonal_stats", fr, dry)


def qbr(seasons, dry):
    return _replace_whole("qbr", _fetch_first([f"{NFLVERSE}/espn_data/qbr_week_level.parquet"]), dry)


def officials(seasons, dry):
    d = _fetch_first([f"{NFLVERSE}/officials/officials.parquet"]).rename(columns={"official_name": "name", "position": "off_pos"})
    return _replace_whole("officials", d, dry)


def combine(seasons, dry):
    return _replace_whole("combine", _fetch_first([f"{NFLVERSE}/combine/combine.parquet"]), dry)


def player_ids(seasons, dry):
    return _replace_whole("player_ids", _fetch_first([IDS_URL]), dry)


SOURCES = {"ngs_passing": ngs("passing"), "ngs_rushing": ngs("rushing"), "ngs_receiving": ngs("receiving"),
           "ftn_data": ftn_data, "player_stats": player_stats, "seasonal_stats": seasonal_stats,
           "qbr": qbr, "officials": officials,
           "combine": combine, "player_ids": player_ids}


def main():
    ap = argparse.ArgumentParser(description="Update every nflverse source the weekly refresh does not cover")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--also", type=int, nargs="*", default=[], help="extra seasons to (re)load in the per-season files")
    ap.add_argument("--only", nargs="*", choices=sorted(SOURCES), help="just these sources")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    seasons = sorted(set([a.season] + list(a.also)))
    failed = 0
    for name, fn in SOURCES.items():
        if a.only and name not in a.only:
            continue
        try:
            print(f"{name:15} {fn(seasons, a.dry_run)}", flush=True)
        except Exception as e:
            failed += 1
            print(f"{name:15} FAILED — {str(e)[:160]}", flush=True)
    print(f"\n{'dry run; ' if a.dry_run else ''}{failed} source(s) failed" if failed else "\nall sources updated" + (" (dry run)" if a.dry_run else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
