r"""
fetch_espn_winrates.py  —  ESPN win rates (pass rush / run stop / pass block / run block)
=======================================================================================
ESPN Analytics publishes one article per season, updated weekly through the season, with
team-level PRWR / RSWR / PBWR / RBWR (plus league rank) and top-N player tables for each
metric by position group. They are tracking-data metrics (Next Gen Stats) and the only
public source for line play that is not a grade: a 2.5-second block-held / block-beaten
rate. No API exposes the tables (the article JSON replaces them with <inline> placeholders
and the HTML endpoint serves a bot challenge to non-browser clients), so the page is read
in the Browser pane and the text is parsed here, like the PFF pulls:

    in the Browser pane, on the season's article (2026:
    https://www.espn.com/nfl/story/_/id/49742016/2026-win-rates-team-player-rankings-pass-rush-run-stop-blocking
    2025: https://www.espn.com/nfl/story/_/id/46138675/2025-nfl-win-rates-top-teams-players-rankings-pass-run-block)
        document.body.innerText + "\n" + "#".repeat(160000)     // padding -> tool-results file
    then:
        python fetch_espn_winrates.py <capture.txt> --season 2026

Writes / appends (one row per team per through_week, a re-pull of the same week replaces it):
    data/raw/espn_winrates.parquet          season, through_week, as_of, team (nflverse code),
                                            prwr, rswr, pbwr, rbwr (0-1), *_rank (1-32)
    data/raw/espn_winrates_players.parquet  season, through_week, metric, group, rank, player,
                                            team, wins, plays, rate, dt_pct

through_week is read from the article's "Last updated: Through Week N games" line
(--through overrides it for an end-of-season article that no longer carries the line).
A season's final article is its end-of-season snapshot; weekly history exists only for the
weeks pulled while the season ran (or from Wayback Machine captures fed through --as-of).

FORMULA BREAK: ESPN changed the pass-block / pass-rush formulas for 2026 (league PBWR
~70% in 2025 -> ~50% in 2026; PRWR ~40% -> ~50%). Compare teams WITHIN a season (ranks, or
z-scores by season), never raw rates across the 2025/2026 line.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

RAW = Path(__file__).parent / "data" / "raw"
TEAM_OUT = RAW / "espn_winrates.parquet"
PLAYER_OUT = RAW / "espn_winrates_players.parquet"

# ESPN full names -> nflverse codes (what every other raw table keys on)
TEAMS = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}
# ESPN's player-table abbreviations that differ from nflverse
PLAYER_TEAM = {"AZ": "ARI", "LAR": "LA", "WSH": "WAS", "JAC": "JAX"}

# "Edge Pass Rush Win Rate Rankings" -> (metric, group)
HEADER = re.compile(r"^(Edge|DT|OT|IOL)\s+(Pass Rush|Pass Block|Run Stop|Run Block) Win Rate Rankings$")
METRIC = {"Pass Rush": "prwr", "Pass Block": "pbwr", "Run Stop": "rswr", "Run Block": "rbwr"}
CELL = re.compile(r"^(\d+)%\s*\((\d+)\)$")      # "52% (14)"


def _lines(path: Path) -> list:
    """The page text, one entry per non-empty line. Accepts the raw innerText or the
    tool-results JSON the Browser pane writes for a padded capture ([{"type":"text",
    "text": "<json-encoded string>"}])."""
    import json
    txt = path.read_text(encoding="utf-8", errors="replace")
    if txt.lstrip().startswith("["):
        # the capture is one element's text: a JSON string literal, possibly prefixed by a
        # "[javascript_tool:…] " tag (browser_batch) and followed by tab-context chatter
        texts = [it.get("text", "") for it in json.loads(txt) if isinstance(it, dict)]
        txt = max(texts, key=len)
        q = txt.find('"')
        txt = json.JSONDecoder().raw_decode(txt[q:])[0] if q >= 0 else txt
    txt = txt.split("\n####", 1)[0]               # strip the capture padding (and anything after)
    return [ln.strip() for ln in txt.split("\n") if ln.strip() and not ln.strip().startswith("#" * 20)]


def parse(lines: list, season: int, through: int | None, as_of: str | None):
    # ── stamp ────────────────────────────────────────────────────────
    wk, stamp = through, as_of
    for ln in lines:
        m = re.search(r"Last updated:\s*Through (?:all )?Week (\d+)", ln)     # "Through all Week 18 games" at season end
        if m:
            wk = wk or int(m.group(1))
            if stamp is None and "games," in ln:          # "…Week 8 games, Nov. 3 at 10 a.m. ET"
                stamp = ln.split("games,", 1)[1].strip().rstrip(".")
            break
    if wk is None:
        raise SystemExit("no 'Last updated: Through Week N' line found; pass --through")

    # ── player tables ────────────────────────────────────────────────
    players, i = [], 0
    while i < len(lines):
        h = HEADER.match(lines[i])
        if not h:
            i += 1
            continue
        group, metric = h.group(1), METRIC[h.group(2)]
        i += 1
        # header row is tab-separated: RANK NAME TEAM WINS PLAYS PRWR DT%
        if i < len(lines) and lines[i].upper().startswith("RANK"):
            i += 1
        while i < len(lines):
            cells = lines[i].split("\t")
            if len(cells) < 6 or not cells[0].isdigit():
                break
            rank, name, team, wins, plays, rate = cells[:6]
            dt = cells[6] if len(cells) > 6 else ""
            players.append({"season": season, "through_week": wk, "metric": metric, "group": group,
                            "rank": int(rank), "player": name, "team": PLAYER_TEAM.get(team, team),
                            "wins": int(wins), "plays": int(plays), "rate": int(rate.rstrip("%")) / 100.0,
                            "dt_pct": int(dt.rstrip("%")) / 100.0 if dt.rstrip("%").isdigit() else None})
            i += 1

    # ── team table ───────────────────────────────────────────────────
    teams = []
    for ln in lines:
        cells = ln.split("\t")
        if len(cells) == 5 and cells[0] in TEAMS:
            row = {"season": season, "through_week": wk, "as_of": stamp, "team": TEAMS[cells[0]]}
            for key, cell in zip(("prwr", "rswr", "pbwr", "rbwr"), cells[1:]):
                m = CELL.match(cell.strip())
                if not m:
                    raise SystemExit(f"unparsed cell {cell!r} for {cells[0]}")
                row[key] = int(m.group(1)) / 100.0
                row[f"{key}_rank"] = int(m.group(2))
            teams.append(row)
    if len(teams) != 32:
        raise SystemExit(f"team table: {len(teams)} rows parsed, expected 32")
    return pd.DataFrame(teams), pd.DataFrame(players)


def _upsert(path: Path, df: pd.DataFrame, keys: list):
    if path.exists():
        old = pd.read_parquet(path)
        drop = old.merge(df[keys].drop_duplicates(), on=keys, how="inner")
        if len(drop):
            old = old.merge(df[keys].drop_duplicates(), on=keys, how="left", indicator=True)
            old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        df = pd.concat([old, df], ignore_index=True)
    df = df.sort_values(keys).reset_index(drop=True)
    df.to_parquet(path, index=False)
    return len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", help="file holding the page's innerText (padded tool-results file is fine)")
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--through", type=int, help="override the 'Through Week N' stamp")
    ap.add_argument("--as-of", help="override the date stamp (e.g. a Wayback capture date)")
    a = ap.parse_args()
    teams, players = parse(_lines(Path(a.capture)), a.season, a.through, a.as_of)
    n_t = _upsert(TEAM_OUT, teams, ["season", "through_week", "team"])
    n_p = _upsert(PLAYER_OUT, players, ["season", "through_week", "metric", "group", "rank", "player"]) if len(players) else 0
    wk = int(teams["through_week"].iloc[0])
    print(f"{a.season} through week {wk} ({teams['as_of'].iloc[0]}): 32 teams, {len(players)} player rows")
    print(teams.sort_values("pbwr_rank")[["team", "prwr", "prwr_rank", "rswr", "rswr_rank", "pbwr", "pbwr_rank", "rbwr", "rbwr_rank"]]
          .head(6).to_string(index=False))
    print(f"saved -> {TEAM_OUT.name} ({n_t} rows), {PLAYER_OUT.name} ({n_p} rows)")


if __name__ == "__main__":
    main()
