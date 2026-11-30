"""
ml/ledger.py  —  the model's betting record: picks frozen BEFORE kickoff, graded after
=====================================================================================
Why a ledger instead of re-predicting finished games: the model moves every day (rosters,
injuries, live lines), so a prediction regenerated after the final score is not the pick
that was actually on the board. Only a pick written before kickoff is a fair test.

record(season, week, games)
    Upsert one row per game from a freshly computed slate (dashboard /api/schedule payload):
    the model's numbers, the line it was priced against, and the three picks —
      ATS   : ats_pick / edge / cover_prob / pick_rank (top-5 flag)
      Total : total_pick (Over/Under) / total_prob
      ML    : ml_pick (model's straight-up favorite) / ml_prob / posted odds / no-vig implied
    Until the week's LOCK TIME (Saturday 9am ET, see week_lock_time) a game is re-written on
    every slate computation — the board is provisional while lines and injury reports are
    still arriving. From the lock time on the whole week is frozen: rows are never
    overwritten, so the top-5 a reader sees is the top-5 that gets graded. Nothing is ever
    written once a game has kicked off.

grade(season)
    Join the ledger with schedules (final scores) and grade every pick: W / L / P (push),
    units at -110 for ATS & totals, units at the posted price for ML. Returns the per-game
    log, week-by-week rows and market summaries (all picks + the model's higher-conviction
    subsets: top-5 ATS, totals >= 57% and ML value >= +5 pts over the market's no-vig price).

Storage: data/processed/picks_ledger.parquet — refresh-managed on the server volume (never
overwritten by a deploy) and git-ignored (the laptop's ledger is not the site's).
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).parent.parent / "data" / "processed"
RAW = Path(__file__).parent.parent / "data" / "raw"
LEDGER = PROC / "picks_ledger.parquet"

JUICE = -110                     # standard price assumed for ATS / totals
TOTAL_CONF = 0.57                # "confident total" threshold on the model's over/under prob
ML_VALUE = 0.05                  # model win prob must beat the no-vig market price by 5 pts

COLS = ["game_id", "season", "week", "home", "away", "kickoff_utc", "locked_at", "frozen", "week_locked_at",
        "pred_home", "pred_away", "pred_margin", "pred_total", "home_win_prob",
        "vegas_spread", "vegas_total", "home_ml", "away_ml", "line_source",
        "ats_pick", "edge", "cover_prob", "pick_rank", "pick_tier",
        "total_pick", "total_prob",
        "ml_pick", "ml_prob", "ml_odds", "ml_implied",
        # since 2026-11-05: the live BOOK line when the graded line is a pinned contest sheet
        # (the Wednesday number vs the market at lock — ml/calibrate's line-move check), and
        # the prediction's pieces (dashboard components dict as JSON + the market calibration
        # factor) so ml/calibrate can re-weight talent vs units on the frozen record.
        "market_spread", "components", "cal",
        # since 2026-11-23: the MEASURED calibration beside the one used (an owner's override
        # runs the board at 0.9) so the record can be graded with and without the override
        "cal_measured",
        # since 2026-11-26: an eligible early game (Thanksgiving week) that held a top-five rank on
        # its game day is locked THEN, row by row, ahead of the week's Saturday lock
        "game_locked"]


# ── time / odds helpers ───────────────────────────────────────────────
def kickoff_utc(gameday, gametime) -> datetime | None:
    """nflverse gameday (YYYY-MM-DD) + gametime (HH:MM, US Eastern) → aware UTC datetime."""
    if not isinstance(gameday, str) or not gameday:
        return None
    hm = gametime if isinstance(gametime, str) and gametime else "13:00"
    try:
        naive = datetime.strptime(f"{gameday} {hm}", "%Y-%m-%d %H:%M")
    except ValueError:
        return None
    try:
        from zoneinfo import ZoneInfo
        return naive.replace(tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
    except Exception:                                  # no tz database: EDT Mar-Nov, else EST
        off = -4 if 3 <= naive.month <= 11 else -5
        return naive.replace(tzinfo=timezone(timedelta(hours=off))).astimezone(timezone.utc)


def implied(odds) -> float | None:
    """American odds → implied probability (with vig)."""
    if odds is None or (isinstance(odds, float) and np.isnan(odds)):
        return None
    o = float(odds)
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


def novig(home_odds, away_odds) -> tuple:
    """(home, away) fair probabilities with the book's margin removed."""
    h, a = implied(home_odds), implied(away_odds)
    if h is None or a is None or h + a <= 0:
        return None, None
    return h / (h + a), a / (h + a)


def units(odds, won: bool) -> float:
    """Profit on a 1-unit stake at American odds."""
    if not won:
        return -1.0
    o = float(odds)
    return o / 100 if o > 0 else 100 / -o


# ── write ─────────────────────────────────────────────────────────────
def load() -> pd.DataFrame:
    if LEDGER.exists():
        try:
            df = pd.read_parquet(LEDGER)
            for c in COLS:                              # ledgers written before a column existed
                if c not in df.columns:
                    df[c] = False if c in ("frozen", "game_locked") else None
            return df
        except Exception:
            pass
    return pd.DataFrame(columns=COLS)


def week_lock_time(games: list) -> datetime | None:
    """When a week's board freezes: SATURDAY 13:00 UTC (9am ET) before the week's Sunday
    slate — after Friday's final injury designations and the overnight availability pulls
    (09:00 UTC is the last one before the lock). One fixed moment per week, so the top-5 a
    reader sees Saturday morning is the top-5 that gets graded.

    Games that kick off BEFORE the lock (Thursday night, Friday/Saturday internationals)
    are frozen by their own kickoff: record() never writes a game after it has started, so
    the last provisional row before kickoff is their pick of record."""
    kos = [kickoff_utc(g.get("gameday"), g.get("gametime")) for g in games]
    kos = [k for k in kos if k is not None]
    if not kos:
        return None
    sundays = [k for k in kos if k.weekday() == 6]
    anchor = min(sundays) if sundays else max(kos)                   # the Sunday slate, else the last game
    sat = (anchor - timedelta(days=1)).replace(hour=13, minute=0, second=0, microsecond=0)
    if sat > anchor - timedelta(hours=2):                             # never inside the anchor game
        sat = anchor - timedelta(hours=2)
    return sat


def unrank_early(season: int, week: int | None = None, keep: set | None = None) -> int:
    """Strip pick_rank / pick_tier from rows whose game kicked off BEFORE its week's lock
    (Thursday night, Friday/Saturday internationals). The top five is the Saturday board; an
    early game's row is frozen at its own kickoff and so could carry a rank from the time the
    early-games-eligible rule was on (2026-10-22, one day). The pick, line and result stay —
    only the rank goes, so the all-games record is untouched. `keep` is a set of game_ids whose
    early rows are ELIGIBLE this week (dashboard TOP5_EARLY_WEEKS) and keep their rank. `week` limits the sweep to one
    week: the server passes the CURRENT week so the published record of earlier weeks is never
    rewritten by a rule change (week 2's DET@BUF Thursday row carries a rank from before the
    rule existed — the owner decides on that one). Idempotent. Returns rows changed."""
    df = load()
    if not len(df):
        return 0
    m = df["season"] == int(season)
    if week is not None:
        m &= df["week"] == int(week)
    changed = 0
    for wk, rows in df[m].groupby("week"):
        kos = []
        for k in rows["kickoff_utc"]:
            try:
                kos.append(datetime.fromisoformat(str(k)))
            except Exception:
                kos.append(None)
        valid = [k for k in kos if k is not None]
        if not valid:
            continue
        sundays = [k for k in valid if k.weekday() == 6]
        anchor = min(sundays) if sundays else max(valid)
        lock = (anchor - timedelta(days=1)).replace(hour=13, minute=0, second=0, microsecond=0)
        if lock > anchor - timedelta(hours=2):
            lock = anchor - timedelta(hours=2)
        for idx, ko in zip(rows.index, kos):
            if keep and df.at[idx, "game_id"] in keep:
                continue
            if ko is not None and ko < lock and pd.notna(df.at[idx, "pick_rank"]):
                df.at[idx, "pick_rank"] = None
                df.at[idx, "pick_tier"] = None
                changed += 1
    if changed:
        df.to_parquet(LEDGER, index=False)
    return changed


EARLY_LOCK_HOURS = 12.0     # an eligible, ranked early game locks this long before its kickoff (its game day)


def record(season: int, week: int, games: list, now: datetime | None = None, early_lock: set | None = None) -> int:
    """Upsert a computed slate into the ledger. Returns rows written.

    Before the week's lock time every not-yet-kicked-off game is re-written on each call
    (lines and injuries are still moving, the board is provisional). From the lock time
    on, the week is FROZEN: existing rows are never overwritten; only a game missing from
    the ledger is added, once. A game that has kicked off is never written either way.

    `early_lock` (game_ids): pre-lock games allowed on the top five this week (dashboard
    TOP5_EARLY_WEEKS). One of them that holds a pick_rank within EARLY_LOCK_HOURS of its kickoff
    is written once more with game_locked=True and never rewritten after — the owner's
    "lock today's games before start time if on the board" (2026-11-26): the contest entry for
    a Thursday game is made on the day, so the pick must not drift until the whistle."""
    now = now or datetime.now(timezone.utc)
    lock_at = week_lock_time(games)
    frozen = bool(lock_at is not None and now >= lock_at)
    old = load()
    if frozen and len(old):
        wk = (old["season"] == int(season)) & (old["week"] == int(week))
        if wk.any() and not old.loc[wk, "frozen"].fillna(False).astype(bool).all():
            old.loc[wk, "frozen"] = True                      # first post-lock call: stamp the board
            old.loc[wk, "week_locked_at"] = lock_at.isoformat()
            old.to_parquet(LEDGER, index=False)
        keep = set(old.loc[wk, "game_id"])
    else:
        keep = set()
    if len(old) and "game_locked" in old.columns:           # rows locked on their own game day stay as written
        gl = old[(old["season"] == int(season)) & (old["week"] == int(week)) & old["game_locked"].fillna(False).astype(bool)]
        keep |= set(gl["game_id"])
    rows = []
    for g in games:
        if g.get("pred_margin") is None or not g.get("game_id"):
            continue
        if g["game_id"] in keep:
            continue                                   # frozen board: never overwrite
        ko = kickoff_utc(g.get("gameday"), g.get("gametime"))
        if ko is None or now >= ko or g.get("final"):
            continue                                   # kicked off → the book is closed
        hp = g.get("home_win_prob")
        ml_pick = ml_prob = ml_odds = ml_imp = None
        if hp is not None:
            home_side = hp >= 0.5
            ml_pick = g["home"] if home_side else g["away"]
            ml_prob = hp if home_side else 1 - hp
            ml_odds = g.get("home_ml") if home_side else g.get("away_ml")
            fh, fa = novig(g.get("home_ml"), g.get("away_ml"))
            ml_imp = fh if home_side else fa
        rows.append({
            "game_id": g["game_id"], "season": int(season), "week": int(week),
            "home": g["home"], "away": g["away"],
            "kickoff_utc": ko.isoformat(), "locked_at": now.isoformat(),
            "frozen": frozen, "week_locked_at": lock_at.isoformat() if lock_at else None,
            "pred_home": g.get("pred_home"), "pred_away": g.get("pred_away"),
            "pred_margin": g.get("pred_margin"), "pred_total": g.get("pred_total"),
            "home_win_prob": hp,
            "vegas_spread": g.get("vegas_spread"), "vegas_total": g.get("vegas_total"),
            "home_ml": g.get("home_ml"), "away_ml": g.get("away_ml"),
            "line_source": g.get("line_source"),
            "ats_pick": g.get("ats_pick"), "edge": g.get("edge"), "cover_prob": g.get("cover_prob"),
            "pick_rank": g.get("pick_rank"), "pick_tier": g.get("pick_tier"),
            "total_pick": g.get("total_pick"), "total_prob": g.get("total_prob"),
            "ml_pick": ml_pick, "ml_prob": ml_prob, "ml_odds": ml_odds, "ml_implied": ml_imp,
            "market_spread": g.get("market_spread"),
            "components": json.dumps(g["components"]) if isinstance(g.get("components"), dict) else None,
            "cal": g.get("cal"),
            "cal_measured": g.get("cal_measured"),
            "game_locked": bool(early_lock and g["game_id"] in early_lock and g.get("pick_rank")
                                and (ko - now).total_seconds() <= EARLY_LOCK_HOURS * 3600),
        })
    if not rows:
        return 0
    new = pd.DataFrame(rows, columns=COLS)
    if len(old):
        old = old[~old["game_id"].isin(new["game_id"])]
    out = pd.concat([old, new], ignore_index=True)
    for c in ("pred_home", "pred_away", "pred_margin", "pred_total", "home_win_prob", "vegas_spread",
              "vegas_total", "home_ml", "away_ml", "edge", "cover_prob", "pick_rank", "total_prob",
              "ml_prob", "ml_odds", "ml_implied", "market_spread", "cal", "cal_measured"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    PROC.mkdir(parents=True, exist_ok=True)
    out.to_parquet(LEDGER, index=False)
    return len(rows)


# ── grade ─────────────────────────────────────────────────────────────
def _grade_row(r, hs, as_) -> dict:
    """W/L/P + units for the three markets of one finished game."""
    margin, total = hs - as_, hs + as_
    out = {"ats": None, "ats_units": 0.0, "ou": None, "ou_units": 0.0, "ml": None, "ml_units": 0.0}
    # ATS: nflverse spread is home-perspective, positive = home favored → home covers iff margin > line
    if r.get("ats_pick") and pd.notna(r.get("vegas_spread")):
        cover = margin - float(r["vegas_spread"])            # >0 home covers
        side = 1 if r["ats_pick"] == r["home"] else -1
        res = "P" if abs(cover) < 1e-9 else ("W" if cover * side > 0 else "L")
        out["ats"] = res
        out["ats_units"] = 0.0 if res == "P" else units(JUICE, res == "W")
    if r.get("total_pick") and pd.notna(r.get("vegas_total")):
        diff = total - float(r["vegas_total"])
        want = 1 if r["total_pick"] == "Over" else -1
        res = "P" if abs(diff) < 1e-9 else ("W" if diff * want > 0 else "L")
        out["ou"] = res
        out["ou_units"] = 0.0 if res == "P" else units(JUICE, res == "W")
    if r.get("ml_pick"):
        if margin == 0:
            res = "P"
        else:
            winner = r["home"] if margin > 0 else r["away"]
            res = "W" if winner == r["ml_pick"] else "L"
        out["ml"] = res
        odds = r.get("ml_odds")
        out["ml_units"] = 0.0 if res == "P" else (units(odds, res == "W") if pd.notna(odds) else 0.0)
    return out


def _tally(df: pd.DataFrame, col: str, ucol: str) -> dict:
    g = df[df[col].notna()]
    w, l, p = int((g[col] == "W").sum()), int((g[col] == "L").sum()), int((g[col] == "P").sum())
    dec = w + l
    u = float(g[ucol].sum())
    return {"w": w, "l": l, "p": p, "n": len(g), "pct": round(w / dec, 3) if dec else None,
            "units": round(u, 2), "roi": round(u / len(g), 3) if len(g) else None}


BASELINE = PROC / "record_baseline.json"     # git-managed: season totals restored by hand (see the file's `why`)


def baseline(season: int) -> dict | None:
    """The attested record through `through_week` for a season whose game rows were lost
    (2026: the ledger was overwritten on 2026-11-26). None for every other season."""
    try:
        return json.loads(BASELINE.read_text(encoding="utf-8")).get(str(int(season)))
    except Exception:
        return None


def _with_baseline(t: dict, b: dict) -> dict:
    """A tally of the games AFTER the baseline's last week plus the baseline's own W-L-P (ATS at JUICE)."""
    w, l, p = t["w"] + int(b["w"]), t["l"] + int(b["l"]), t["p"] + int(b.get("p", 0))
    u = (t.get("units") or 0.0) + int(b["w"]) * units(JUICE, True) + int(b["l"]) * units(JUICE, False)
    n = w + l + p
    return {"w": w, "l": l, "p": p, "n": n, "pct": round(w / (w + l), 3) if (w + l) else None,
            "units": round(u, 2), "roi": round(u / n, 3) if n else None}


def grade(season: int) -> dict:
    led = load()
    led = led[led["season"] == season] if len(led) else led
    sched = pd.read_parquet(RAW / "schedules.parquet",
                            columns=["game_id", "home_score", "away_score"]) if (RAW / "schedules.parquet").exists() \
        else pd.DataFrame(columns=["game_id", "home_score", "away_score"])
    sc = sched.set_index("game_id")
    games, now = [], datetime.now(timezone.utc)
    for _, r in led.sort_values(["week", "kickoff_utc"]).iterrows():
        r = r.to_dict()
        row = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}
        hs = sc["home_score"].get(r["game_id"]) if r["game_id"] in sc.index else None
        as_ = sc["away_score"].get(r["game_id"]) if r["game_id"] in sc.index else None
        if hs is not None and pd.notna(hs) and as_ is not None and pd.notna(as_):
            row.update(_grade_row(r, float(hs), float(as_)))
            row.update({"home_score": int(hs), "away_score": int(as_), "status": "final"})
        else:
            row.update({"ats": None, "ats_units": 0.0, "ou": None, "ou_units": 0.0,
                        "ml": None, "ml_units": 0.0, "home_score": None, "away_score": None})
            try:
                ko = datetime.fromisoformat(r["kickoff_utc"])
                row["status"] = "live" if now >= ko else "pending"
            except Exception:
                row["status"] = "pending"
        games.append(row)
    gdf = pd.DataFrame(games) if games else pd.DataFrame(columns=COLS + ["ats", "ou", "ml", "status"])
    fin = gdf[gdf["status"] == "final"] if len(gdf) else gdf

    def _sub(mask):
        return fin[mask] if len(fin) else fin

    summary = {}
    if len(fin):
        summary = {
            "ats_all": _tally(fin, "ats", "ats_units"),
            "ats_top": _tally(_sub(fin["pick_rank"].notna()), "ats", "ats_units"),
            # the five always include fillers when fewer than five games clear the edge floor;
            # a row with no tier predates the tier column and counted as an edge pick (it was)
            "ats_top_edge": _tally(_sub(fin["pick_rank"].notna() & (fin["pick_tier"].fillna("edge") == "edge")), "ats", "ats_units"),
            "ats_top_fill": _tally(_sub(fin["pick_rank"].notna() & (fin["pick_tier"] == "fill")), "ats", "ats_units"),
            "ou_all": _tally(fin, "ou", "ou_units"),
            "ou_conf": _tally(_sub(fin["total_prob"] >= TOTAL_CONF), "ou", "ou_units"),
            "ml_all": _tally(fin, "ml", "ml_units"),
            "ml_value": _tally(_sub((fin["ml_prob"] - fin["ml_implied"]) >= ML_VALUE), "ml", "ml_units"),
        }
    # RESTORED TOTALS: through the baseline's last week the two ATS records are the attested
    # ones; the rebuilt rows of those weeks stay visible below but are not what is counted
    base = baseline(season)
    if base and len(fin):
        after = fin[fin["week"] > int(base["through_week"])]
        summary["ats_all"] = _with_baseline(_tally(after, "ats", "ats_units"), base["ats_all"])
        summary["ats_top"] = _with_baseline(_tally(after[after["pick_rank"].notna()], "ats", "ats_units"), base["ats_top"])
        for k in ("ats_top_edge", "ats_top_fill"):        # the split is only known from the baseline week on
            summary[k] = _tally(after[after["pick_rank"].notna() & ((after["pick_tier"].fillna("edge") == "edge") == (k == "ats_top_edge"))], "ats", "ats_units")
        summary["baseline"] = {"through_week": int(base["through_week"]), "ats_top": base["ats_top"], "ats_all": base["ats_all"], "set": base.get("set"),
                               "late_all": base.get("late_all")}
    weeks = []
    if len(gdf):
        for wk, g in gdf.groupby("week"):
            f = g[g["status"] == "final"]
            bw = ((base or {}).get("weeks") or {}).get(str(int(wk)))      # the week's own record as the page showed it
            if bw:
                zero = {"w": 0, "l": 0, "p": 0, "units": 0.0}
                weeks.append({"week": int(wk), "games": len(g), "final": len(f), "rebuilt": True, "restored": True,
                              "ats": _with_baseline(dict(zero), bw["ats"]) if bw.get("ats") else None,   # None: that week's all-games record is not known
                              "ats_top": _with_baseline(dict(zero), bw["ats_top"]),
                              "ou": _tally(f, "ou", "ou_units") if len(f) else None,
                              "ml": _tally(f, "ml", "ml_units") if len(f) else None})
                continue
            weeks.append({"week": int(wk), "games": len(g), "final": len(f),
                          "rebuilt": bool(base and int(wk) <= int(base["through_week"])),
                          "ats": _tally(f, "ats", "ats_units") if len(f) else None,
                          "ats_top": _tally(f[f["pick_rank"].notna()], "ats", "ats_units") if len(f) else None,
                          "ou": _tally(f, "ou", "ou_units") if len(f) else None,
                          "ml": _tally(f, "ml", "ml_units") if len(f) else None})
    # Was the model wrong, or was the market wrong too? Mean absolute error of the locked
    # model number vs the closing line it was priced against, on the same games. A bad
    # week where the market missed by as much is variance; a bad week where the market
    # was close and the model was not is signal.
    accuracy = None
    if len(fin):
        f = fin[fin["pred_margin"].notna() & fin["vegas_spread"].notna()]
        ft = fin[fin["pred_total"].notna() & fin["vegas_total"].notna()]
        act_m = f["home_score"] - f["away_score"]
        act_t = ft["home_score"] + ft["away_score"]
        accuracy = {
            "n": int(len(f)),
            "margin_mae_model": round(float((act_m - f["pred_margin"]).abs().mean()), 2) if len(f) else None,
            "margin_mae_market": round(float((act_m - f["vegas_spread"]).abs().mean()), 2) if len(f) else None,
            "total_mae_model": round(float((act_t - ft["pred_total"]).abs().mean()), 2) if len(ft) else None,
            "total_mae_market": round(float((act_t - ft["vegas_total"]).abs().mean()), 2) if len(ft) else None,
            "avg_total_actual": round(float(act_t.mean()), 1) if len(ft) else None,
            "avg_total_model": round(float(ft["pred_total"].mean()), 1) if len(ft) else None,
            "avg_total_market": round(float(ft["vegas_total"].mean()), 1) if len(ft) else None,
            "winner_acc": round(float(((f["pred_margin"] > 0) == (act_m > 0)).mean()), 3) if len(f) else None,
            "market_winner_acc": round(float(((f["vegas_spread"] > 0) == (act_m > 0)).mean()), 3) if len(f) else None,
        }
    return {"season": season, "n_locked": len(gdf), "n_final": len(fin),
            "n_pending": int((gdf["status"] != "final").sum()) if len(gdf) else 0,
            "summary": summary, "weeks": weeks, "games": games, "accuracy": accuracy,
            "rules": {"juice": JUICE, "total_conf": TOTAL_CONF, "ml_value": ML_VALUE,
                      "breakeven_110": round(110 / 210, 3)}}
