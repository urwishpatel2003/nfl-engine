"""
ml/refresh.py  —  current-season data refresh for the HOSTED dashboard
======================================================================
Pulls the latest nflverse data (injuries, weekly player stats, play-by-play,
schedules, depth charts, rosters) for one season and refreshes the light
processed tables the dashboard reads (situational_stats + team_styles).

Design constraints (why this exists instead of fetch_data.py):
  • Runs ON the server (Railway), so it must NOT import nfl_data_py — that library
    pins pandas<2 and conflicts with the app's pandas 3 (it broke the first deploy).
    Instead we download the nflverse RELEASE parquet files directly over HTTPS with
    pandas + requests.
  • Kept "light": no engine composite rebuild, current season only, so it finishes in
    seconds-to-a-minute and fits a background thread.
  • Multi-season raw files (injuries, player_stats, …) are MERGED by season, not
    replaced, so history is preserved. Per-season PBP is replaced. PBP is filtered to
    the same column subset fetch_data.py uses, to keep files small (~1-2 MB, not 400 MB).

Usage:
    python -m ml.refresh --season 2026
    python -m ml.refresh --season 2025 --skip-download   # just rebuild the light tables
"""

import argparse
import io
import os
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
STATUS_FILE = PROC / "last_refresh.json"

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
NFLDATA = "https://github.com/nflverse/nfldata/raw/master/data"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_log(msg, level="INFO"):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {level:5} {msg}")


# ── download helpers ─────────────────────────────────────────────────
def _candidate_urls(season: int) -> dict:
    """local-name -> [candidate URLs]; first that downloads+parses wins.

    Scoped to exactly what the hosted dashboard's LIGHT rebuild + live views consume:
      injuries      → matchup injury panels
      pbp_{season}  → trends/form, team styles, unit ratings (rebuilt into team_styles)
      schedules     → points for/against + upcoming games
      depth_charts  → live team assignments (cuts/trades/signings) → 2026 roster rebuild,
                      so squad ratings track the CURRENT roster, not a stale snapshot
    Player weekly stats are intentionally NOT fetched here: they only feed the engine's
    composite rebuild, which is a heavy/offline step, not part of this light refresh.
    (nflverse has fallback asset names, hence the lists.)"""
    s = season
    return {
        "injuries":  [f"{NFLVERSE}/injuries/injuries_{s}.parquet"],
        f"pbp_{s}":  [f"{NFLVERSE}/pbp/play_by_play_{s}.parquet"],
        "schedules": [f"{NFLDATA}/games.parquet", f"{NFLDATA}/games.csv"],
        "depth_charts": [f"{NFLVERSE}/depth_charts/depth_charts_{s}.parquet"],
        f"rosters_{s}": [f"{NFLVERSE}/rosters/roster_{s}.parquet"],
        # per-game snap counts (PFR): each player's share of his unit's snaps → the
        # missing-starters term (ml/matchup_context.lineup_absences). ~130 KB a season.
        "snap_counts": [f"{NFLVERSE}/snap_counts/snap_counts_{s}.parquet"],
        # PFR weekly advanced stats (per-season assets): the per-player pass-rush, coverage
        # and O-line pass-protection tables in ml/squad read these, so player cards and unit
        # grades roll with the season instead of freezing on last year's file.
        "pfr_defense":   [f"{NFLVERSE}/pfr_advstats/advstats_week_def_{s}.parquet"],
        "pfr_passing":   [f"{NFLVERSE}/pfr_advstats/advstats_week_pass_{s}.parquet"],
        "pfr_receiving": [f"{NFLVERSE}/pfr_advstats/advstats_week_rec_{s}.parquet"],
        "pfr_rushing":   [f"{NFLVERSE}/pfr_advstats/advstats_week_rush_{s}.parquet"],   # yards before contact → ml/line
    }


def _fetch_first(urls: list) -> pd.DataFrame:
    """Download the first URL that succeeds; parse parquet or csv into a DataFrame."""
    last = None
    for u in urls:
        try:
            r = requests.get(u, timeout=90)
            r.raise_for_status()
            buf = io.BytesIO(r.content)
            if u.endswith(".csv"):
                return pd.read_csv(buf, low_memory=False)
            return pd.read_parquet(buf)
        except Exception as e:                       # try the next candidate
            last = e
            try:                                     # ... after one retry through curl
                return _fetch_curl(u)
            except Exception:
                pass
    raise last or RuntimeError("no candidate URL succeeded")


def _fetch_curl(u: str) -> pd.DataFrame:
    """Same download through the system's curl. The owner's work network resets python's
    connection on the larger GitHub release files (every laptop refresh of 2026-11-10 failed on
    play-by-play, depth charts and rosters that way, leaving local data a week stale) while curl
    gets them; on the server requests works and this is never reached."""
    import shutil
    import subprocess
    import tempfile
    exe = shutil.which("curl")
    if not exe:
        raise RuntimeError("curl not available")
    tmp = Path(tempfile.gettempdir()) / ("nfl_refresh_" + u.rsplit("/", 1)[-1])
    subprocess.run([exe, "-sL", "--fail", "--retry", "3", "--retry-all-errors", "-m", "300", "-o", str(tmp), u],
                   check=True, timeout=400)
    try:
        return pd.read_csv(tmp, low_memory=False) if u.endswith(".csv") else pd.read_parquet(tmp)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _safe_to_parquet(df: pd.DataFrame, path: Path):
    """Write parquet; if a mixed/object column (e.g. datetime.date after a concat) breaks
    the arrow conversion, coerce the offending object columns to string and retry once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except Exception:
        df = df.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str)
        df.to_parquet(path, index=False)


def _filter_pbp(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the columns fetch_data.py stores, so the file stays ~1-2 MB not ~400 MB."""
    try:
        sys.path.insert(0, str(ROOT))
        from fetch_data import PBP_COLUMNS         # top-level module, no nfl_data_py import
        want = [c for c in PBP_COLUMNS if c in df.columns]
        if want:
            return df[want]
    except Exception:
        pass
    return df


def _merge_by_season(name: str, df: pd.DataFrame, season: int) -> int:
    """Replace only `season`'s rows in a multi-season raw file, preserving history."""
    path = RAW / f"{name}.parquet"
    if path.exists() and "season" in df.columns:
        try:
            old = pd.read_parquet(path)
            if "season" in old.columns:
                old = old[old["season"] != season]
                df = pd.concat([old, df], ignore_index=True)
        except Exception:
            pass
    _safe_to_parquet(df, path)
    return len(df)


LIGHT_FILES = ("injuries", "depth_charts", "schedules", "snap_counts")   # + rosters_{season}: availability feeds
                                                          # (schedules = final scores → the pick record grades itself)


def download_nflverse(season: int, log=_default_log, only: tuple | None = None,
                      light_only: bool = False) -> dict:
    """Download the current-season release files (or just `only`). Returns per-file status.
    light_only skips the heavy cumulative depth-chart merge (the light availability pull)."""
    results = {}
    for name, urls in _candidate_urls(season).items():
        if only is not None and name not in only:
            continue
        try:
            df = _fetch_first(urls)
            if name.startswith("pbp_"):
                df = _filter_pbp(df)
                _safe_to_parquet(df, RAW / f"{name}.parquet")
                n = len(df)
            elif name == "schedules":                # full multi-season file; authoritative
                _safe_to_parquet(df, RAW / "schedules.parquet")
                n = len(df)
            elif name == "depth_charts":
                # depth_{season}_current.parquet is the CANONICAL "current depth chart" every
                # model reads (squad, projections, roster rebuild): each team's most recent
                # published snapshot from the cumulative live release.
                cur = df.copy()
                cur["dt"] = cur["dt"].astype(str)
                cur = cur[cur["dt"] == cur.groupby("team")["dt"].transform("max")]
                _safe_to_parquet(cur, RAW / f"depth_{season}_current.parquet")
                log(f"  depth_{season}_current: {len(cur):,} rows (latest per-team snapshot)")
                n = len(cur)
                # The cumulative depth_charts.parquet (670k rows; only the offline engine
                # build reads it) is re-merged on the FULL refresh only: loading it to splice
                # in the new snapshot was the single biggest memory spike of the light pull.
                if not light_only:
                    path = RAW / "depth_charts.parquet"
                    if path.exists():
                        old = pd.read_parquet(path)
                        hist = old[old["season"].notna()] if "season" in old.columns else old
                        combined = pd.concat([hist, df], ignore_index=True)
                        del old, hist
                    else:
                        combined = df
                    _safe_to_parquet(combined, path)
                    n = len(combined)
                    del combined
            elif name.startswith("rosters_"):
                # nflverse seasonal roster release → the canonical rosters_{season}.parquet
                # consumed across ml/ (squad, fantasy, matchup_engine, …). Align the release
                # schema to the columns consumers expect.
                df = df.rename(columns={"full_name": "player_name", "gsis_id": "player_id"})
                if "team" in df.columns:              # this release calls Arizona "AZ";
                    df["team"] = df["team"].replace({"AZ": "ARI"})   # everything else here uses ARI
                if "age" not in df.columns and "birth_date" in df.columns:
                    bd = pd.to_datetime(df["birth_date"], errors="coerce")
                    df["age"] = ((pd.Timestamp.now() - bd).dt.days / 365.25).round(1)
                _safe_to_parquet(df, RAW / f"{name}.parquet")
                n = len(df)
            else:
                n = _merge_by_season(name, df, season)
            results[name] = {"rows": int(n)}
            log(f"  {name}: {n:,} rows")
        except Exception as e:
            results[name] = {"error": str(e)[:200]}
            log(f"  {name}: FAILED — {e}", "WARN")
    return results


def pull_pff(log=_default_log) -> str:
    """Optionally sync the PFF grade parquets from the owner's PRIVATE GitHub data repo
    (the transfer channel between the dev laptop and this server — the laptop cannot
    reach the server directly). Enabled by two env vars:
        PFF_DATA_REPO  = owner/repo          (e.g. urwishpatel2003/nfl-pff-data)
        PFF_DATA_TOKEN = fine-grained PAT with contents:read on that repo only
    Skips silently when unconfigured. Files are licensed subscriber data — the repo
    must stay private."""
    repo = os.environ.get("PFF_DATA_REPO")
    tok = os.environ.get("PFF_DATA_TOKEN")
    if not repo or not tok:
        return "skipped (not configured)"
    got = []
    for fname in ("pff_grades.parquet", "pff_team_grades.parquet"):
        try:
            r = requests.get(f"https://api.github.com/repos/{repo}/contents/{fname}",
                             headers={"Authorization": f"Bearer {tok}",
                                      "Accept": "application/vnd.github.raw"}, timeout=60)
            r.raise_for_status()
            df = pd.read_parquet(io.BytesIO(r.content))     # validate before writing
            _safe_to_parquet(df, PROC / fname)
            got.append(f"{fname}:{len(df)}")
        except Exception as e:
            log(f"  pff {fname}: FAILED — {str(e)[:120]}", "WARN")
    if got:
        try:                                                # drop the squad-side grade cache
            import ml.squad as _sq
            _sq._PFF_CACHE = None
        except Exception:
            pass
        log(f"  pff data synced ({', '.join(got)})")
    return ", ".join(got) or "failed"


# ── light rebuild (no network, idempotent) ───────────────────────────
def rebuild_roster(log=_default_log) -> dict:
    """2026 roster: rebuild week-0 assignments from the just-refreshed live depth charts so
    squad ratings/depth pages track cuts, trades and signings. refresh=False keeps this
    network-free and (critically) avoids the nfl_data_py import that breaks the server env."""
    sys.path.insert(0, str(ROOT))
    try:
        from roster_update import build_2026_roster
        build_2026_roster(refresh=False)
        log("  2026 roster rebuilt from live depth charts")
        return {"roster_2026": "ok"}
    except Exception as e:
        log(f"  2026 roster rebuild FAILED — {e}", "WARN")
        return {"roster_2026": f"error: {str(e)[:200]}"}


def rebuild_light(log=_default_log) -> dict:
    """Recompute situational_stats (from PBP) + team_styles (all PBP seasons)."""
    out = {}
    sys.path.insert(0, str(ROOT))

    try:
        from fetch_data import compute_situational_stats
        compute_situational_stats(force=True)
        out["situational_stats"] = "ok"
        log("  situational_stats rebuilt")
    except Exception as e:
        out["situational_stats"] = f"error: {str(e)[:200]}"
        log(f"  situational_stats FAILED — {e}", "WARN")

    try:
        seasons = sorted({int(p.stem.split("_")[1]) for p in RAW.glob("pbp_*.parquet")})
        from engine.styles import build_team_styles
        # Rebuild ONLY the current season and splice it into the committed table. Every metric
        # and label in team_styles is computed within a season, so prior seasons never change
        # here (code changes reach them via the committed build that each deploy re-syncs).
        # Rebuilding all eight seasons loaded ~1.1 GB of PBP into the server process every
        # morning for a result identical to the file already on disk — most of a $20 Railway bill.
        cur = max(seasons)
        path = PROC / "team_styles.parquet"
        old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        new = build_team_styles(seasons=[cur])              # writes the parquet with just `cur`
        if len(old) and "season" in old.columns:
            keep = old[old["season"] != cur]
            merged = pd.concat([keep, new], ignore_index=True)
            _safe_to_parquet(merged, path)
            out["team_styles"] = f"ok ({cur} rebuilt, {sorted(keep['season'].unique().tolist())} kept)"
        else:
            out["team_styles"] = f"ok ({cur})"
        log(f"  team_styles: {out['team_styles']}")
    except Exception as e:
        out["team_styles"] = f"error: {str(e)[:200]}"
        log(f"  team_styles FAILED — {e}", "WARN")

    # Line play in points (ml/line): the current season's rows from the refreshed PFR
    # pressures / yards-before-contact + PBP. Rating layer only (team profile, matchup,
    # League Stats); nothing in the prediction reads it.
    try:
        from ml.line import update_season
        cur = max(int(p.stem.split("_")[1]) for p in RAW.glob("pbp_*.parquet"))
        n = update_season(cur, log)
        out["line_metrics"] = f"ok ({cur}: {n} team-games)"
    except Exception as e:
        out["line_metrics"] = f"error: {str(e)[:200]}"
        log(f"  line_metrics FAILED — {e}", "WARN")

    # Weekly self-measurement of the blend dials (ml/calibrate): walk-forward 2021 → now,
    # verdicts REPORTED on the Model record page, never applied.
    try:
        from ml.calibrate import run as _calibrate
        _calibrate(log=lambda m, *a: None)
        out["calibration"] = "ok"
        log("  calibration measured (ml/calibrate)")
    except Exception as e:
        out["calibration"] = f"error: {str(e)[:200]}"
        log(f"  calibration FAILED — {e}", "WARN")

    out.update(rebuild_roster(log))

    # Season projections: precomputed + stored (win totals fold in completed games from the
    # refreshed schedule; player totals pick up refreshed styles/SOS). This is the weekly update.
    try:
        import importlib
        import ml.season as _season
        importlib.reload(_season)                       # ensure it reads the just-refreshed data
        res = _season.build_season()
        out["season_projections"] = f"ok ({res['games_played']} games played)"
        log(f"  season projections rebuilt ({res['games_played']} games played)")
    except Exception as e:
        out["season_projections"] = f"error: {str(e)[:200]}"
        log(f"  season projections FAILED — {e}", "WARN")

    return out


# ── orchestration ────────────────────────────────────────────────────
def run(season: int, log=_default_log, skip_download: bool = False, light: bool = False) -> dict:
    """Full refresh: download current season, then rebuild the light tables.

    light=True is the in-season AVAILABILITY pull: injuries + depth charts + roster release
    only, then the 2026 roster rebuild — seconds, not minutes — so the server can run it
    several times a day. Injury reports land Wed–Fri afternoons and IR moves any day; a
    single 09:00 UTC pull left the matchup box scores a day behind them."""
    t0 = time.time()
    started = _now()
    # A FULL refresh only has new work when games have been played since the last one:
    # play-by-play, the adjusted units, team_styles and the season projections all key off
    # completed games. On the other days (most Wednesdays, Saturdays) it rebuilt everything
    # from unchanged data. Pull the schedule first (cheap) and downgrade to a light pull if
    # the number of finals has not moved. `games_played` is stored in the status file.
    finals = None
    if not light and not skip_download:
        try:
            download_nflverse(season, log, only=("schedules",), light_only=True)
            s = pd.read_parquet(RAW / "schedules.parquet", columns=["season", "home_score"])
            finals = int(((s["season"] == season) & s["home_score"].notna()).sum())
            prev = (last_status() or {}).get("games_played")
            if prev is not None and finals == prev:
                light = True
                log(f"no new finals since the last full refresh ({finals} games) — running light instead")
        except Exception as e:
            log(f"  finals check failed ({e}); running full", "WARN")
    log(f"Refresh start — season {season}{' (light: availability only)' if light else ''}")

    if light:
        files = download_nflverse(season, log, only=LIGHT_FILES + (f"rosters_{season}",), light_only=True)
        rebuild = rebuild_roster(log)
    else:
        files = {} if skip_download else download_nflverse(season, log)
        files["pff_sync"] = {"status": pull_pff(log)}
        rebuild = rebuild_light(log)
    if not skip_download:
        try:                                             # kickoff-window forecasts for the week ahead (ml/weather.py)
            from ml.weather import fetch_forecast
            files["weather_forecast"] = fetch_forecast(season, log)
        except Exception as e:
            log(f"  weather forecast failed — {e}", "WARN")

    ok = (skip_download or any("rows" in v for v in files.values())) and \
         all(not str(v).startswith("error") for v in rebuild.values())
    if finals is None:                                   # light pulls / skip-download: carry forward
        finals = (last_status() or {}).get("games_played")
    if not light:
        try:
            s = pd.read_parquet(RAW / "schedules.parquet", columns=["season", "home_score"])
            finals = int(((s["season"] == season) & s["home_score"].notna()).sum())
        except Exception:
            pass
    status = {
        "season": season, "started": started, "finished": _now(), "time": _now(),
        "elapsed_sec": round(time.time() - t0, 1), "light": bool(light), "games_played": finals,
        "files": files, "rebuild": rebuild, "ok": bool(ok),
    }
    try:
        PROC.mkdir(parents=True, exist_ok=True)
        STATUS_FILE.write_text(json.dumps(status, indent=2))
    except Exception as e:
        log(f"  could not write status file — {e}", "WARN")
    log(f"Refresh done in {status['elapsed_sec']}s (ok={ok})")
    return status


def last_status() -> dict | None:
    if STATUS_FILE.exists():
        try:
            return json.loads(STATUS_FILE.read_text())
        except Exception:
            return None
    return None


def main():
    ap = argparse.ArgumentParser(description="Refresh current-season NFL data (no nfl_data_py)")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--skip-download", action="store_true",
                    help="only rebuild situational_stats + team_styles from existing PBP")
    ap.add_argument("--light", action="store_true",
                    help="availability only: injuries + depth charts + roster release, then the roster rebuild")
    args = ap.parse_args()
    st = run(args.season, skip_download=args.skip_download, light=args.light)
    print("\n" + json.dumps(st, indent=2))


if __name__ == "__main__":
    main()
