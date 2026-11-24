r"""
fetch_ftn_dvoa.py  —  FTN's team DVOA table for the current week (display + the DVOA term)
==========================================================================================
FTN (ftnfantasy.com, the owner's subscription since 2026-11-24) publishes DVOA — play-by-play
value over average, adjusted for situation and opponent. Their rankings table is plain JSON
behind the member login, so it is read in the Browser pane like the PFF pull and parsed here:

    in the Browser pane, signed in, on https://ftnfantasy.com/stats/nfl/team-total-dvoa :
        (async () => { const r = await fetch('https://fantasydata.ftnfantasy.com/api/ftn/dvoa/rankings',
            {credentials: 'include'}); const j = await r.json(); const out = {};
          for (const y of ['2025', '2026']) out[y] = j[y];
          return JSON.stringify({status: r.status, fetched: new Date().toISOString(), rankings: out})
                 + "\n" + "#".repeat(160000); })()          // padding -> a tool-results file
    then:
        python fetch_ftn_dvoa.py <capture.txt> --season 2026

Writes (licensed subscriber data: git-ignored, ships inside the Railway deploy like pff_*):
    data/processed/ftn_dvoa.parquet                    one row per team: season, through_week (FTN's
        label, e.g. "11M" = through Monday of week 11 -> 11), games, total / weighted / offense /
        defense / special-teams DVOA in PERCENT with their ranks, non-adjusted VOA, past and future
        schedule, variance, estimated wins, and prior_wtotal / prior_total = LAST season's final
        numbers (the prior the in-season blend shrinks toward)
    data/processed/ftn_dvoa_history/ftn_dvoa_<season>_wkNN.parquet   the same table, dated

Defense DVOA is better when NEGATIVE (it is value allowed). The week-by-week history of every
season since 2002 ("DVOA as of week X", the download page's spreadsheet) lives in
data/raw/ftn_dvoa/ + data/raw/ftn_dvoa_asof.csv for testing; this script does not need it.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
PROC = ROOT / "data" / "processed"
OUT = PROC / "ftn_dvoa.parquet"
HIST = PROC / "ftn_dvoa_history"

TEAM = {"JAC": "JAX", "LAR": "LA", "LARM": "LA", "LACH": "LAC"}       # FTN -> nflverse codes


def _load(path: Path) -> dict:
    """The capture is a tool-results file: JSON [{type, text}] whose text is the (possibly
    JSON-quoted) payload followed by '#' padding — or the bare payload."""
    t = path.read_text(encoding="utf-8")
    try:
        j = json.loads(t)
        if isinstance(j, list) and j and isinstance(j[0], dict) and "text" in j[0]:
            t = j[0]["text"]
    except json.JSONDecodeError:
        pass
    t = t.lstrip()
    dec = json.JSONDecoder()
    obj, _ = dec.raw_decode(t)
    if isinstance(obj, str):                               # the pane returned a JSON-quoted string
        obj, _ = dec.raw_decode(obj.lstrip())
    return obj


def _pct(v):
    if v is None:
        return None
    s = str(v).replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _num(v):
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def _pick(row: dict, *names):
    """First key present, matched loosely (FTN's field names are not consistent: 'non_adj_tot_voi')."""
    low = {re.sub(r"[^a-z0-9]", "", k.lower()): k for k in row}
    for n in names:
        k = low.get(re.sub(r"[^a-z0-9]", "", n.lower()))
        if k is not None:
            return row[k]
    return None


def build(payload: dict, season: int) -> pd.DataFrame:
    rk = payload.get("rankings", payload)
    cur, prev = rk.get(str(season)) or {}, rk.get(str(season - 1)) or {}
    if not cur:
        raise SystemExit(f"no {season} rows in the capture (signed out?)")
    rows = []
    for code, r in cur.items():
        t = TEAM.get(code, code)
        wl = str(_pick(r, "w_l") or "")
        games = sum(int(x) for x in re.findall(r"\d+", wl)) if wl else None
        wk = str(_pick(r, "week") or "")
        m = re.match(r"(\d+)", wk)
        p = prev.get(code) or prev.get({"LV": "OAK"}.get(code, code)) or {}
        rows.append({
            "season": season, "team": t, "week_label": wk, "through_week": int(m.group(1)) if m else None,
            "w_l": wl, "games": games,
            "total": _pct(_pick(r, "total_dvoa")), "total_rank": _num(_pick(r, "total_dvoa_rank")),
            "last_week_rank": _num(_pick(r, "last_week")),
            "non_adj_voa": _pct(_pick(r, "non_adj_tot_voi", "non_adj_tot_voa", "non_adj_total_voa")),
            "off": _pct(_pick(r, "offense_dvoa")), "off_rank": _num(_pick(r, "offense_dvoa_rank", "offense_rank")),
            "def": _pct(_pick(r, "defense_dvoa")), "def_rank": _num(_pick(r, "defense_dvoa_rank", "defense_rank")),
            "st": _pct(_pick(r, "special_teams_dvoa", "st_dvoa")), "st_rank": _num(_pick(r, "special_teams_dvoa_rank", "st_dvoa_rank", "special_teams_rank")),
            "wtotal": _pct(_pick(r, "weighted_dvoa", "wei_dvoa")), "wtotal_rank": _num(_pick(r, "weighted_dvoa_rank", "wei_dvoa_rank", "rank2")),
            "est_wins": _num(_pick(r, "estimated_wins", "est_wins", "estim_wins")),
            "past_sched": _pct(_pick(r, "past_schedule", "sched")), "future_sched": _pct(_pick(r, "future_schedule", "future")),
            "variance": _pct(_pick(r, "variance", "var")),
            "prior_total": _pct(_pick(p, "total_dvoa")) if p else None,
            "prior_wtotal": _pct(_pick(p, "weighted_dvoa", "wei_dvoa")) if p else None,
        })
    d = pd.DataFrame(rows).sort_values("total", ascending=False).reset_index(drop=True)
    d["fetched"] = str(payload.get("fetched") or "")
    return d


def main():
    ap = argparse.ArgumentParser(description="Parse an FTN DVOA rankings capture into ftn_dvoa.parquet")
    ap.add_argument("capture", help="the Browser-pane capture (tool-results .txt/.json)")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--show-keys", action="store_true", help="print the raw field names of one row and stop")
    a = ap.parse_args()
    payload = _load(Path(a.capture))
    if a.show_keys:
        rk = payload.get("rankings", payload)
        row = next(iter(rk[str(a.season)].values()))
        print(json.dumps(row, indent=1)); return
    d = build(payload, a.season)
    need = ["total", "wtotal", "off", "def", "st"]
    miss = [c for c in need if d[c].isna().all()]
    if miss or len(d) != 32:
        raise SystemExit(f"capture looks wrong: {len(d)} teams, empty columns {miss} — run with --show-keys")
    PROC.mkdir(parents=True, exist_ok=True); HIST.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT, index=False)
    wk = int(d["through_week"].dropna().max())
    d.to_parquet(HIST / f"ftn_dvoa_{a.season}_wk{wk:02d}.parquet", index=False)
    print(f"{len(d)} teams, {a.season} through week {wk} ({d['week_label'].iloc[0]}); prior ({a.season - 1} final) for {int(d['prior_wtotal'].notna().sum())} teams")
    print(d[["team", "w_l", "total", "total_rank", "wtotal", "off", "def", "st", "prior_wtotal"]].head(8).to_string(index=False))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
