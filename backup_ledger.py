"""
backup_ledger.py  —  pull the SERVER'S records off the Railway volume into data/backups/
=========================================================================================
The season's pick record (`picks_ledger.parquet`), the calibration log and the Kalshi exposure
ledger exist only on the Railway volume, and the plan has no volume backups. On 2026-11-26 a
deploy overwrote the pick ledger and eleven weeks of game-by-game record were lost for good
(only the season totals could be restored, from the owner's memory — record_baseline.json).

    python backup_ledger.py                 # dated copies into data/backups/ (git-tracked)

Run it in the weekly round BEFORE `railway up`, and before any deploy that changes the ledger's
columns. Uses the Railway CLI's volume file access (the same login `railway up` uses); nothing
is uploaded. Restore = `railway volume files -v nfl-engine-volume upload --overwrite <copy>
/processed/picks_ledger.parquet` (in Git Bash set MSYS_NO_PATHCONV=1, or the remote path is
rewritten to a Windows one).
"""
import argparse
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "backups"
VOLUME = "nfl-engine-volume"
FILES = ["/processed/picks_ledger.parquet", "/processed/calibration.parquet", "/processed/kalshi_exposure.jsonl",
         "/processed/social_posts.jsonl"]


def _railway() -> str:
    for c in ("railway", "railway.cmd", str(Path(os.environ.get("APPDATA", "")) / "npm" / "railway.cmd")):
        if shutil.which(c) or Path(c).exists():
            return c
    raise SystemExit("railway CLI not found")


def main():
    ap = argparse.ArgumentParser(description="Back up the server's own records from the Railway volume")
    ap.add_argument("--volume", default=VOLUME)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    rw = _railway()
    got = 0
    for remote in FILES:
        name = Path(remote).name
        dst = OUT / f"{Path(name).stem}_{stamp}{Path(name).suffix}"
        r = subprocess.run([rw, "volume", "files", "-v", a.volume, "download", remote, str(dst)],
                           capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            got += 1
            extra = ""
            if dst.suffix == ".parquet":
                try:
                    import pandas as pd
                    extra = f" ({len(pd.read_parquet(dst))} rows)"
                except Exception:
                    pass
            print(f"  {name:28} -> {dst.name}{extra}")
        else:
            if dst.exists():
                dst.unlink()
            print(f"  {name:28} not on the volume (skipped)")
    if not got:
        raise SystemExit("nothing was backed up — is the Railway CLI logged in and linked?")
    print(f"{got} file(s) in {OUT}")


if __name__ == "__main__":
    main()
