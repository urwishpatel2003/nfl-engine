"""
dashboard/seed.py — seed / sync the data/ volume from the image's baked-in copy.

On Railway a persistent Volume is mounted at /app/data, which shadows the committed data
that shipped in the image. We must both:
  1. populate an empty volume on first boot, AND
  2. keep git-managed ("curated") data files in sync on every later deploy — otherwise a new
     or edited committed file (e.g. data/coaching_2026.json) never reaches the server, because
     the volume was seeded once and would otherwise be skipped forever.

So on each boot we copy from data_seed → data:
  • everything, if the volume is empty (first boot);
  • otherwise: curated (git-managed) files are always synced from the image, while
    REFRESH-managed files (updated in place by ml/refresh.py) are preserved on the volume and
    only copied if missing.

Run before gunicorn:  python dashboard/seed.py && gunicorn ...
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
SEED = ROOT / "data_seed"

# Files ml/refresh.py rewrites on the server — the volume copy is authoritative for these,
# so we don't clobber a refresh with the (older) baked-in image copy.
#
# NOTE: team_styles.parquet is intentionally NOT here. It's a deterministic derived table
# (pure function of PBP + engine/styles.py), so the committed build must be the baseline that
# carries labeler/code fixes to the volume on every deploy — otherwise a one-time seed freezes
# stale labels forever. A live refresh still rebuilds it at runtime; that output simply persists
# until the next redeploy re-syncs the committed baseline.
_REFRESH_NAMES = {"injuries.parquet", "schedules.parquet", "situational_stats.parquet",
                  # the rest of the light availability pull (ml/refresh.py LIGHT_FILES + the
                  # roster release + its 2026 roster rebuild). Until 2026-10-30 these were
                  # treated as curated, so EVERY deploy overwrote the server's fresh copies
                  # with whatever the laptop had pulled last — a deploy regressed IR moves and
                  # depth-chart changes until the next 2-4-hourly pull (McLaurin's IR listing
                  # vanished from the site for a few hours after the week-8 deploys).
                  "depth_2026_current.parquet", "rosters_2026.parquet", "rosters_weekly.parquet",
                  "snap_counts.parquet",       # in the availability pull since 2026-11-11 (missing-starters term)
                  "weather_forecast.parquet",  # kickoff forecasts (ml/weather.py), re-pulled by every refresh
                  "last_refresh.json", "season_2026.json",
                  "picks_ledger.parquet",      # the site's own pre-kickoff pick record — never clobber
                  "social_posts.jsonl",        # what was posted where (social/post.py) — never re-post a week
                  "calibration.parquet",       # the weekly blend-dial measurement log (ml/calibrate) — the server's history
                  "kalshi_exposure.jsonl"}     # confirmed Kalshi orders: a cap that forgets is not a cap


# RECORDS the server writes itself and nothing can rebuild: never replaced from the image, not
# even for a schema upgrade (their loaders add a missing column on read). On 2026-11-26 a deploy
# whose laptop copy of picks_ledger.parquet carried one new column (`game_locked`) took the
# schema-upgrade branch below and OVERWROTE the season's frozen pick record on the volume with
# the laptop's partial ledger. These files are also kept out of the upload (.railwayignore).
_SERVER_RECORDS = {"picks_ledger.parquet", "social_posts.jsonl", "kalshi_exposure.jsonl", "calibration.parquet",
                   "props_ledger.parquet", "props_calib.parquet"}


def _refresh_managed(name: str) -> bool:
    return name in _REFRESH_NAMES or name.startswith("pbp_")


def _schema_behind(image: Path, volume: Path) -> bool:
    """True if the image's parquet carries columns the volume's copy lacks. A refresh-managed
    file is normally left alone, but its SCHEMA comes from the code: when fetch_data.py adds
    columns (penalty_team in 2026-08), the volume's old slim would otherwise stay behind
    forever — and the server-side team_styles rebuild then silently drops those metrics."""
    if image.suffix != ".parquet":
        return False
    try:
        import pyarrow.parquet as pq
        have = set(pq.read_schema(volume).names)
        want = set(pq.read_schema(image).names)
        return bool(want - have)
    except Exception:
        return False


def main():
    if not SEED.exists():
        print("seed: no data_seed/ present — nothing to seed (dev or no volume)")
        return
    volume_empty = not (DATA.exists() and any(DATA.rglob("*.parquet")))
    copied = synced = 0
    for p in SEED.rglob("*"):
        dest = DATA / p.relative_to(SEED)
        if p.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if volume_empty:
            shutil.copy2(p, dest); copied += 1
        elif _refresh_managed(p.name):
            if not dest.exists():
                shutil.copy2(p, dest); copied += 1        # only fill a gap; keep refresh output
            elif p.name in _SERVER_RECORDS:
                pass                                       # the server's own record: never clobbered
            elif _schema_behind(p, dest):
                shutil.copy2(p, dest); synced += 1        # schema upgrade: image slim has new columns
                print(f"seed: schema upgrade {p.name} (image has columns the volume lacked)")
        else:
            shutil.copy2(p, dest); synced += 1            # curated git data always matches image
    summary = ("first-boot copied " + str(copied) if volume_empty
               else f"synced {synced} curated files, filled {copied} missing")
    print(f"seed: {summary} -> {DATA}")
    # PFF grades ship via .railwayignore (git-ignored, deploy-carried) — log their state so
    # the boot logs prove whether the licensed overlay made it onto the volume.
    pff = DATA / "processed" / "pff_grades.parquet"
    print(f"seed: pff grades {'present' if pff.exists() else 'absent'} on volume")


if __name__ == "__main__":
    main()
