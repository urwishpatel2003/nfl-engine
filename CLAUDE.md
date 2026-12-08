# CLAUDE.md

Operational guide for working in this repo. Read this first.

## What this is

An NFL game-prediction engine. It ingests nflverse data, builds player/team/coaching
quality models, and predicts game scores, spreads, totals, win probabilities, and game
script. A picks layer turns predictions into ATS bets; a backtest layer validates them;
a Flask dashboard visualizes them.

- Language: Python 3 (pandas / numpy / pyarrow / nfl_data_py)
- Data format: Parquet (raw + processed), some CSV rankings outputs
- No git, no tests, no CI as of this writing. Not a package — scripts are run directly.

## Pipeline (data flow)

```
fetch_data.py ──▶ data/raw/*.parquet ──▶ engine/ build steps ──▶ data/processed/*.parquet ──▶ predict ──▶ picks / backtest / dashboard
```

1. **Fetch** — `python fetch_data.py --seasons 2020 2021 2022 2023 2024 2025`
   Run LOCALLY (needs internet). Writes ~30 parquet files to `data/raw/`.
   Needs the fetch-only deps: `pip install -r requirements-fetch.txt` (kept separate
   from `requirements.txt` because `nfl_data_py` pins `pandas<2`, which conflicts with
   the engine's `pandas>=2`; the runtime never imports it).
   `--only pfr_rushing participation` runs single sources for their own season range.
   Line-play sources (for the OL/DL EPA work, `ml/line.py`): `pfr_rushing` (yards before /
   after contact per back-game, 2019+), `participation` (on-field player ids, pass-rusher
   count, pressure flag per play, nflverse release 2016-2025 — the NFL stopped publishing
   it, so a 404 for 2026 is expected), and ESPN's tracking-data win rates
   (`fetch_espn_winrates.py`: the season article is read in the Browser pane like the PFF
   pulls, team PRWR/RSWR/PBWR/RBWR + player tables into `data/raw/espn_winrates*.parquet`;
   ESPN changed the pass formulas for 2026, so only compare within a season).
   `python -m ml.line --build` turns them into `data/processed/line_metrics.parquet`: OL pass
   protection / run blocking and DL pass rush / run stop in POINTS per game (pressure rate ×
   0.68 EPA per pressure; yards before contact × 0.15 EPA per yard) plus a 22-man lineup
   plus-minus from participation. Backtested 2021-25 (`--backtest`): predicts margins
   (t≈+8), fully priced by the closing line (t≈+1.4), adds nothing to our own prediction
   (2026 replay MAE unchanged) — a rating/display layer, NOT a score term. Re-run the
   backtest before wiring any of it into predict. Shown via `line_table` / `_line_profile`
   in `dashboard/server.py`: the Trenches card on Team profile and Matchup, and the Pass
   pro / Run block / Pass rush / Run stop columns of League Stats (rolling = shrunk toward
   last season by g/(g+4) like every other column); `ml.refresh.rebuild_light` re-runs
   `ml.line.update_season` for the current season each week. `tps_table` on the same card
   (and the League Stats "Pass set" column) is PFF's TRUE PASS SET pass-block grade of the
   linemen who actually play, snap-weighted per T/G/C, ½ T + ⅓ G + ⅙ C — Ben Baldwin's
   table, reproduced cell for cell from `pff_season_pass_blocking.parquet` (2026-11-05).
   The roster-talent PFF units (`ml/squad._pff_unit_scores`, all six) are THE MEN WHO PLAY
   since 2026-11-05: each unit is the snap-weighted grade of its top-N players by season
   playing time (`_pff_snaps`, summed over the weekly pull's role tables), not the best N
   grades on the roster (which counted IR'd starters, then the injury layer charged for them
   again). Measured at wk8: rank corr 0.93 with the roster rule, moves up to 4.6 talent-rating
   points (TEN, DET, SF, LV up; GB, HOU, BAL, NE down — teams whose best-graded players do not
   play). Before any snaps exist it falls back to the roster rule.
2. **Build engine** (in order; orchestrated by `run_engine.py`):
   - `engine/composite.py` → `composite_scores.parquet` — 0-100 player scores per (season, week)
   - `engine/styles.py` → `team_styles.parquet` — team offensive/defensive style profiles from PBP
   - `engine/conditions.py` → `conditions.parquet` — weather/surface/rest/altitude/home-field modifiers
   - `coaching_metrics.py` → `coaching_scores.parquet` + `coaching_flags.csv` (optional, top-level standalone script)
3. **Predict** — `engine/predict.py` consumes the processed parquets + matchups to produce per-game predictions.
4. **Use** — `weekly_picks.py` (ATS picks), `backtest.py` / `backtest_picks.py` (validation), `dashboard/`.

## Common commands

```bash
# Full build for one or more seasons, then predict a week
python run_engine.py --season 2025 --week 1
python run_engine.py --seasons 2021 2022 2023 2024 2025 --week 18

# Single game
python run_engine.py --season 2025 --week 1 --home KC --away BAL

# Just re-predict (engine already built)
python engine/predict.py --season 2025 --week 1 --home KC --away BAL

# Weekly ATS picks (needs Vegas lines in schedules.parquet)
python weekly_picks.py --season 2025 --week 1 --top 5

# Backtest (walk-forward, out-of-sample is the honest one)
python backtest_picks.py --seasons 2023 2024 2025
python backtest.py --season 2024

# Dashboard
python dashboard/server.py        # http://localhost:5000

# Position rankings (standalone, write CSVs to data/processed/)
python qb_rankings.py --season 2025
python skill_rankings.py --season 2025 --pos WR
python ol_dl_st_rankings.py --season 2025 --pos OL
python st_rankings.py --season 2025
```

`run_engine.py` flags: `--skip-composite`, `--skip-styles`, `--skip-conditions` to reuse
already-built processed data.

## Key directories / files

- `engine/` — the model. `predict.py` is the heart (score formula, win prob, game script).
  `composite.py`, `styles.py`, `conditions.py`, `matchups.py` are the imported build modules.
  `coaching_metrics.py` and `update_styles_2025.py` live at top level (run as standalone scripts).
- `data/raw/` — fetched source parquets (pbp_YYYY, rosters, injuries, ngs_*, pfr_*, schedules, weather, …).
- `data/processed/` — built model outputs + predictions_{season}_wk##.parquet + rankings CSVs.
- `dashboard/` — Flask `server.py` + `dashboard.html`.
- `roster_update.py` — manages `depth_charts.parquet` / `rosters_weekly.parquet` lifecycle (trades, FA, weekly refresh).
- `fetch_data.py` — the only thing that touches the network; everything else is offline on cached parquets.

## The prediction formula (engine/predict.py)

Per team, starting from `LEAGUE_AVG_PTS = 24.8`, additively adjusted by:
- offensive quality (composite players, style-weighted by pass rate + OL flags), ×0.09/pt
- team off/def EPA (from styles), defensive quality suppression
- positional matchup edge (`matchups.py`), QB backup penalty, rest differential, ref-crew flag tendency, kicker (close games only)
- home-field points, then weather/surface scoring + pass/rush multipliers
- clipped to [6, 55]. Win prob = sigmoid on margin (σ=13.5), blended 75/25 with moneyline when available.

Most adjustments are hand-tuned magic numbers with inline rationale comments. When changing
weights, keep the comment explaining the *why* next to the number.

## ATS spread convention (do not get this wrong)

nflverse `spread_line` is **home perspective, POSITIVE = home favored** (verified
empirically: home wins ~67% of `spread_line > 0` games). Therefore:
- Home covers ATS iff `(home_score - away_score) > spread_line`.
- Vegas favors home iff `spread_line > 0`.
- Model home margin = `predicted_home_score - predicted_away_score`.
- Note `predict.py` reports `predicted_spread = away - home` (NEGATIVE = home favored) —
  the opposite sign of `spread_line`. Keep them straight.

This was inverted across the entire ATS/picks layer at one point, which faked an ~86%
backtest cover rate (true OOS rate is ~49%). `tests/test_spread_convention.py` guards it —
run `python tests/test_spread_convention.py` after touching any spread/cover logic.

**Cover probability = prediction + mirrored line residuals** (`ml/spreads.py`, `_resid`):
actual-minus-closing-line 2015+, mirrored, so P(cover) is exactly 50% at zero edge, the same
edge prices the same on either side, and the pick ALWAYS follows the edge sign. Until
2026-11-03 it recentred the raw home-margin history by its mean; raw margins are skewed (mean
+2.3, median +3.0), so a line sitting on the prediction read as a 52% HOME cover and every
game the model leaned away by < 0.6 pts was picked home (7 of 91 ledger picks, all home,
against the model's own edge), and the top-5 order (ranked by cover prob) tilted the other
way. Never recentre an unconditional margin distribution on a prediction.

**Pinned contest lines.** The owner's real picks go into the Circa Million contest, whose
spreads are fixed on Wednesday. `ml/line_overrides.py` pins a week's sheet
(`python -m ml.line_overrides --season 2026 --week 7 --source circa CHI:-3 NO:+3 …`, tokens
in the TEAM'S own perspective; the sheet lists the visitor first) into the git-managed
`data/processed/line_overrides.json`; `_finalize_slate` applies them over both the live
Odds-API line and nflverse (`line_source` "circa"), so the slate, top-5, ledger and social post
all grade against the contest numbers. The top five is the SATURDAY board: Thursday/pre-lock
games are not eligible (owner, 2026-10-23, after a one-day trial of including them;
`TOP5_INCLUDE_EARLY=1` lets them in), and `ml.ledger.unrank_early` strips any rank a frozen
early row carries. A single week can open its early games by weekday in `TOP5_EARLY_WEEKS`
(`dashboard/server.py`; Thanksgiving 2026, week 12: Thursday and Friday, owner 2026-11-24, the
Wednesday game stays out) — such a game locks ON ITS GAME DAY when it holds a rank (`ml.ledger.record(early_lock=…)`,
`game_locked` row flag, within `EARLY_LOCK_HOURS` 12 of kickoff — owner 2026-11-26: "lock todays games
before start time if on the board"; an unranked one stays live until its kickoff) and the live games
fill the rest; the entry expires with its week, add a new one only when the owner says so. A pick whose game is already final shows its result on the social post.

**Pinned availability.** The injury report and the roster release lag real transactions by a
day or more (Jackson's IR placement, 2026-11-03). `ml/availability.py` pins a player as
unavailable from a week on (`python -m ml.availability --season 2026 --week 9 --out
"Lamar Jackson:IR"`, `--show`, `--clear NAME`) into the git-managed
`data/processed/availability_overrides.json`; `ml.projections.reserve_ids` merges it, so every
layer that reads the reserve list (QB-out penalty, unit injury deltas, projections, panel) sees
it. The QB-out penalty (`injury_impact`) keys on the season's REGULAR starter
(`regular_qbs`: most starts from play-by-play), not the chart's QB1 — the chart promotes the
backup the day a starter goes on IR, which is when a chart-keyed rule charged nothing (Hurts →
McKee). Measured on the 2026 wk1-8 frozen ledger (scratchpad `wf_qb.py`): QB-change games
MAE 12.7 → 11.3, 14-13 → 17-10 ATS; swapping the QB inside the unit instead of the penalty
under-charges (the unit is mostly season-to-date performance).
The penalty is (regular's percentile − backup's) / 100 × a scale, and the scale is TWO-RATE since
2026-11-10: `QB_OUT_SCALE_FRESH` 10 for the team's first two games of the season without its
regular (`_BACKUP_GAMES`, counted from play-by-play starts), `QB_OUT_SCALE` 7 after that. Measured
on 391 backup starts of 2021-25 against a QB-blind expectation (scratchpad `qb_pen.py`): in those
first two games the flat 7 charged 1.8 pts where the closing line charged 2.6-2.9 and the result
5.1-5.5; from the third game on the line charges 0.7-0.9 against our 1.5 (the team's own results
carry the backup by then), so the late rate was NOT raised. 10/7 vs flat 7: MAE vs the line 3.261
→ 3.237, bias vs the result +0.34 → +0.04.
Since 2026-11-11 the charge also reads the TEAM AROUND HIM: charge = max(0, `QB_OUT_BASE` 1.0 +
`QB_OUT_EARLY` 1.5 in the first two games + `QB_OUT_GAP` 0.6 x the percentile-gap charge +
`QB_OUT_ENV` 8 x `team_pass_level`), the last being the team's EPA per dropback above the league
(this season blended with last by g/(g+K)). On the same 391 backup starts, with regular-quarterback
games as the control line (scratchpad `qb_env_control.py`, `qb_rule.py`): a change costs ~1.6 even
at zero rating gap, the gap is worth about half of what was charged, and each 0.10 of team passing
level adds ~0.7 (market 6.7 ± 1.9 per 1.0; result 8.6 ± 6.6). Old charge / market / result by
thirds of passing level: 2.95 / 4.15 / 3.94, 1.86 / 1.93 / 3.17, 1.48 / 1.28 / 0.93. Out-of-sample
gain is modest (MAE −0.057 ± 0.050 vs the market, −0.086 ± 0.050 vs the result). Splitting the
quarterback into clean-pocket efficiency and pressure rate did not beat the percentile gap; for
movers 2019-25 EPA per dropback follows the quarterback 0.39 and stays with the team 0.53.

**Trades.** A traded player moves in the model through three feeds, in this order of freshness:
the live nflverse DEPTH CHART (same-day; the roster rebuild and every quarterback rule read it),
the PFF roster pull (re-pull the four roster calls and run `pff_assemble.py` WITHOUT `--week`
after a deadline — the talent units then count him for his new team by his season snaps), and the
nflverse seasonal roster file (lagged several of the 2026-11-10 deals by a day or more). A REGULAR
QUARTERBACK WHO IS GONE COUNTS AS OUT (`injury_impact`, since 2026-11-11): the regular is the man
with the most starts in the team's play-by-play, and after a trade he is neither injured nor on
its chart — the Raiders were charged nothing for Cousins (nine starts, to the Vikings) until this
rule; the label reads "(QB, traded)". Check after wiring: Seahawks at Raiders went from SEA by 4.0
to SEA by 6.5 while the line went −3.5 → −6.5. Non-quarterbacks go through the missing-starters
term below (results half only, since the talent half moves at once). The 2026 deadline: Cousins LV→MIN, Brissett ARI→BAL, Simmons TEN→CHI,
Nelson IND→SEA, Buckner and Allen IND→SF, Downs IND→KC, Bates ATL→JAX, Davis PHI→JAX, Godchaux
NO→JAX, Hooker TEN→BUF, Harrison ARI→HOU, Jurgens PHI→BAL, Neuzil ATL→BAL, Henley LAC→DEN,
Cisco NYJ→DET, Porter PIT→DAL.

**Missing starters (`ml/matchup_context.lineup_absences`, component `lineup`, since 2026-11-11).**
Each non-quarterback's share of his unit's snaps over ALL the team's games this season (PFR snap
counts, zeros included so a long absence fades as the results absorb it; 0.25+ counts) is charged
when he is unavailable: an injured LINEMAN or DEFENDER at `ABSENT_PTS` 0.6 x share (skill players
keep the usage-based charge in `injury_impact`, already ~0.4 a starter); a player TRADED AWAY at
0.6 x `RESULTS_SHARE` 0.45 x share (only the results half still carries him); a player ACQUIRED
gets the mirror credit on the share he earned elsewhere, fading as his games with the new team
accumulate. Caps 4.0 charged / 1.5 credited per team. Evidence (scratchpad `absence*.py`):
2021-25, 687 games, per starter-equivalent missing the market takes −0.44 ± 0.06 off a
results-based expectation and the result −0.95 ± 0.29 (O-line −0.50, D-line −0.52, DBs −0.41,
LBs −0.34 vs the market); on our own 2026 board (71 games) we sat +0.81 ± 0.19 points per missing
starter ABOVE the closing line, +0.73 ± 0.23 on what was known before kickoff (80% of absences).
The old unit deltas were worth ~0.1 a starter. On those 71 games the charge moves us toward the
line (MAE vs closing 2.04 → 1.96); against results the gain is too small to see (−0.02 ± 0.05).
`ABSENT_PTS` was 0.4 (the market's figure) until 2026-11-12, when the owner raised it to 0.6 after the
Commanders-Giants card — between the market's 0.44 and our own board's 0.81 gap, NOT a new measurement;
week 10 then moves 0.6 on average, 2.4 at most (Colts). The frozen ledger decides whether it stays.
Players are matched BY ID since 2026-11-12 (`_snap_ids`: the roster file's PFR-id crosswalk, then names) —
the snap counts are PFR's spellings (Samuel Cosmi, Daxton Hill) and matching the depth chart on the
spelling hid 30 starters in week 10: two injured ones went uncharged (Gardner-Johnson, Mike Jackson)
and a namesake earned the Browns an arrival credit. A released starter is charged like a traded one.
Snap counts are part of the availability pull (`LIGHT_FILES`) and refresh-managed on the volume.
Own row in the Matchup breakdown with the names, 🧩 row on the slate card. Week 10 of 2026:
margins moved 0.42 on average, 1.5 at most (Colts: three defenders out, four starters traded).

## PFF week-to-week movement (a margin term 2026-11-10 to 11-30, now off)

`pff_trend.py` turns the dated snapshots in `data/processed/pff_history/` (team grades, roster
grades and, since the week 9 pull of 2026, the nine unit reports — copy `pff_season_*.parquet`
there as `…_2026_wkNN` after every pull) into `pff_trend_teams.parquet` / `pff_trend_players.parquet`
(git-ignored, ship with the deploy): how far each season-to-date grade moved since the previous
pull, the stretch in between recovered from two season grades and the playing time between them
(an approximation — team season grades are not a plain mean of game grades, so the recovered
number ranks movers and is never shown as a team grade), and a swing measure across snapshots.
Shown as the "Week-to-week movement" card on PFF vs Model (`payload["trend"]` in
`api_pff_compare`). `python pff_trend.py --test` regresses next week's actual-minus-closing-line
on the trend difference for every snapshot pair on disk: first run (2026-11-10, 25 games of weeks
8-9) slope +0.142 ± 0.092 pts per grade point (t +1.5), 17-8 backing the better trend. The
results-based version (last three games vs season) added nothing over 2021-25 (t +0.9).

**SWITCHED OFF on 2026-11-30 (`TREND_PTS = 0.0`, owner: "turn it off").** After week 12 the with/without tile
read 19-20 with the term against 22-17 without over 41 games, flipped picks 2-5, error worse with it; week 12
alone 3-9 with, 7-5 without (four flips, all lost). The table, the PFF-page card and the tile stay; the margin
term is zero. The history below is how it ran from 2026-11-10 to 11-30.

**It was WIRED IN, on the owner's call** (2026-11-10: "i want to wire it in ... make the wired in
numbers stand out"), not on established evidence. `ml/trend.py`: pts = clip(`TREND_PTS` 0.07 ×
(home trend − away trend), ±`TREND_CAP` 2.0 — 1.5 until 2026-11-24, when the owner raised it
after the Model record tile read 16-11 with / 15-12 without; the same day's tests (opponent-adjusted
trend, cover-margin over 20 seasons, see `docs/DATA_MAP.md`) pointed the other way and he was told),
overall-grade trend, added in `_predict_scheduled`
as the component `trend` (carried whole, split across the two scores so the total is untouched),
ONLY in the week right after the snapshot (a skipped pull switches it off) and 0 for a team with
no game in the stretch. 0.07 is half the measured slope on purpose. Week 10 of 2026: it moved 13
of 14 games, mean 0.9 pts, capped on 4, flipped 3 small-edge picks. It must stay VISIBLE: gold
📈 row on every slate card it touches (with "changed the pick" / "made it a play"), gold bar +
note in the Matchup breakdown ("without the trend the margin would be …"), gold marker in the
top-5 strip, a "Model pts" column on the PFF page. The standing check is on Model record
(`ledger_stats()["trend"]`): the frozen board re-graded with and without the component every
week. If that does not favour it over a real sample, set `TREND_PTS = 0.0`. The weekly pull now
ends with `python pff_trend.py` before `railway up`, or the term is silent that week.

## FTN DVOA (display + a small term, 2026-11-24)

The owner has an FTN subscription. `fetch_ftn_dvoa.py <capture> --season 2026` turns the member
rankings JSON (read in the Browser pane, snippet in its docstring; his sign-in) into
`data/processed/ftn_dvoa.parquet` + a dated copy in `ftn_dvoa_history/`. Licensed like PFF:
git-ignored, the current table ships inside the deploy (`.railwayignore`), the raw downloads
(`data/raw/ftn_dvoa/`, `ftn_dvoa_asof.csv` = DVOA as published after every week 2002-2026 from
FTN's archive page) stay on the laptop. Part of the weekly pull, with PFF, before `railway up`.
Shown as Off / Tot / Wtd DVOA and Def / ST DVOA columns on League Stats and the DVOA card on
Matchup (`ml/dvoa.table` / `profile`).

**In the model:** `W_DVOA` 1.0 x `z_dvoa` per team in the unit phase (`ml/matchup_engine`,
component `dvoa`, its own Matchup row): WEIGHTED DVOA blended with last season's final by
g/(g+K), z over the league, at the performance weight (results only, like sack and success).
It measures what our units measure (corr 0.92) — a second opinion, not new information. Priced
on DVOA exactly as published each week (scratchpad `dvoa/dvoa_test.py`, `dvoa_price.py`): the
screen frame 2021-25 weighted DVOA −0.025 ± 0.024 (5 of 5 seasons); the engine replica W 0.5
−0.013 ± 0.006, 1.0 −0.021 ± 0.011, 2.0 −0.028 ± 0.018 (5 of 5), 2026 −0.029 ± 0.031; moves
toward the closing line. NOT an edge: 2003-25 (5,967 games) 50.8% against the spread; defence
and special-teams DVOA added alone were worse. Week 12 pieces: 0.27 pts on average, 0.87 at
most. With/without tile on Model record (`ledger_stats()["dvoa"]`).

**It re-based the calibration override 0.9 -> 0.85.** The term widened the raw margin 6%
(measured ratio 0.752 -> 0.709); a fixed factor does not absorb that, so 0.85 on the new raw
margin is the SAME board width as the owner's 0.9 (verified: sd of the scaled part 5.35 before
and after). Any change to the raw margin's spread needs the same re-basing while the override
is on — compare `margin_measured` before and after.

## Unit-phase passing weights (2026-11-11)

`ml/matchup_engine._raw_project`: pass offence z at `W_PASS_OFF` 0.8, pass DEFENCE z at
`W_PASS_DEF` 0.4 (was 0.8), plus a new piece `sack` = `W_SACK` 0.4 x `z_off_sack` — the points
per pass play an offence loses to sacks, opponent-adjusted (`ml/adjust` kind "sack", blended by
`ml/current.adjusted_units`, scaled by the same performance weight as the other units; no
roster-talent counterpart). Its own row in the Matchup breakdown ("Sack avoidance") and its own
component in the ledger. Injury deltas on the pass defence keep 0.8. Measured on a week-by-week
replica of the RESULTS half of the units (scratchpad `unit_weights.py`, 1,359 games 2021-25,
leave-one-season-out, same two free numbers for every candidate): pass defence 0.4 −0.038 ±
0.011 MAE, sack term 0.4 −0.026 ± 0.012, both −0.060 ± 0.018 (better 2021-24, +0.009 in 2025);
2026 weeks 1-9 −0.022 ± 0.064. A free fit puts pass defence at 0.29x pass offence and the sacks
a DEFENCE gets at nothing; rush weights measured flat. The talent half of `z_def_pass` could not
be replayed, which is why the cut stops at 0.4 and not at the fitted optimum. Week 10 moved 0.16
pts on average, 0.5 at most. The idea came from PFF's weekly data review (all 23 charts read
2026-11-11; everything else in it is the same play-by-play we already use, and stripping
turnover / fourth-down / kicking luck out of results did NOT improve next-game prediction —
scratchpad `luck.py` — so the Scoring baseline stays on raw points).

## Defence follows results (`DEF_FOLLOW`, wired 2026-12-08)

Owner, after week 13 (4-10; Cowboys at Seahawks and Panthers at Vikings were toss-ups on the board against lines of
6.5 and 7, ranked 1 and 2, and finished 26 and 13): "I don't think the defense and offense units are being matched
properly ... Better defenses don't get the credit", then "Yes, wire it". What the checks showed (`docs/DATA_MAP.md`,
three rows of 2026-12-08): the unit phase IS matched, additively, and on five seasons the results half does not
under-credit elite defences (their opponents average 21 points; more defence weight inside the units is worse). The
gap is in the ROSTER-TALENT half: its rating of a defence agrees with that defence's results 0.65 across teams (offence
0.84), and per point of season scoring gap the line prices defence at 0.71 of offence, results at 0.75, the model at 0.49.

`ml/matchup_engine._def_follow`: the defence part of the roster rating (def_team + rush + cover, 0.34 of the blend)
moves toward results — z of points allowed + opponent-adjusted pass and rush EPA allowed, put on the talent part's own
spread — by the units' results weight g/(g+K), cap 0.8. Margin piece `defres` = 0.55 x 8.1 x (home shift − away shift),
inside the calibrated part; its own "Defence results" row in the Matchup breakdown; in `ml/market.STRENGTH_KEYS` and
`ml/calibrate._TALENT_KEYS` (the talent-weight dial and the override tile scale it with the roster piece). The rankings
pages still show the roster rating itself. No fitted number.
- Evidence (2026 replay weeks 2-12 + frozen week 13, 175 games, scratchpad `defup/deftal.py`): miss −0.059 ± 0.051,
  cover 85-86 against 81-88, 6 flips 5 won, 0.21 closer to the line. Under 1.2 standard errors, one season, NOT
  replayable before 2026 (no PFF history) — the owner was told; it would not have flipped either week-13 game
  (Seahawks −0.3 → +1.8, Vikings +0.3 → +2.8, still picks on the underdog).
- It NARROWS the raw margin 3.3% (measured ratio 0.7212 → 0.7456), so the calibration override was re-based
  0.85 → 0.88, same board width (sd 6.77 → 6.76 on the 175 games; 86-85, 7 flips 6 won with it). Switching the term
  off means re-basing back to 0.85.
- With/without tile on Model record (`ledger_stats()["defres"]`, gold, first graded games in week 14). If it does not
  favour the term over a real sample, set `DEF_FOLLOW = 0.0`.
- Tested the same day and NOT wired: a proportional matchup (points = offence x defence / league; the extra is
  (o_h·d_a − o_a·d_h)/league). On 2021-25 the line under-prices it (result − line +1.19 ± 0.47 per point; 0.5 x it
  −0.024 ± 0.010, 4 of 5 seasons, 650-596 against 639-607) but it is 2.4 standard errors, one of ~ten forms tried,
  and silent on the full 2026 model. Re-test with the screen before any use. Also null: leaving the largest edges out
  of the top five (top five by edge 47.4% on five seasons whichever way it is cut).

## Finding signals: the data map and the screen (2026-11-11)

The owner should not have to supply the modelling ideas ("all this data and we are just not making
use of it"). Two standing tools: `docs/DATA_MAP.md` — every source, what reads it, whether it
reaches a prediction, and the log of everything tested with its verdict (UPDATE IT when a source,
signal or test is added) — and `python screen_features.py`, which builds ~230 candidate team
statistics from full play-by-play (cached in the system temp folder, not the repo), the pressure
flags, FTN charting, NGS tracking and PFR charting, and adds each alone to the results inputs the
engine uses (`BASELINE` in the script — add a signal's screen name there when it is wired).
Walk-forward, leave-one-season-out. Bar: better by 2.5 standard errors and in 4+ seasons, or a
family that helps every season; then price it on an engine replica before wiring. First run: no
single candidate cleared the bar; the offence's success rates were the one family helping in
every season and became `W_PASS_SUCCESS` (0.6 x the offence's opponent-adjusted pass success
rate, its own "On-schedule passing" row; −0.036 ± 0.010 at 0.4 and a further −0.014 ± 0.005 at
0.6, all five seasons). Priced and left out: sack rate on top of sack EPA, defensive interception
rate, defensive success rate (worse). Nothing in the tracking / charting sources cleared.

## Reading the market (`ml/market.py`, a FIRST-HALF margin term, wired 2026-12-02)

Owner, after Cowboys-Seahawks and Panthers-Vikings came out as toss-ups against lines of 6.5: "read the lines and how
market is adjusting and adapt to it? That should be your approach towards efficiency not cut and paste somethings" —
i.e. learn from the market systematically instead of toggling single dials. `ml/market.py` builds each team's MARKET
rating from the closing lines of the weeks already played (half-life 3 weeks, last season's closing view as the prior;
`python -m ml.market` prints the table, `--test --replica … --replay …` re-runs the measurement). What it showed:
- blended into our number at 0.25 it helps in WEEKS 2-9 (−0.077 ± 0.031, 5 of 5 seasons; 2026 −0.097 ± 0.074) and does
  nothing or hurts from week 10 (−0.001 ± 0.036 weeks 10-13, +0.037 ± 0.024 weeks 14-18; 2026 weeks 10-12 +0.167 ± 0.110):
  early the earlier lines know more than our results, late our own number beats them. The record against the line
  does not move either way. So it would NOT have fixed the week-13 games that prompted it.
- the week's line MOVE is priced right (fading moves of 4+ points 372-330 over 2011-25) and a calibration that follows
  the market's recent width adds nothing (−0.001 ± 0.007). The market's extra information is in THIS week's line,
  which cannot be used and still leave a pick; the slate card's "Best est · model+market" row is that number.
- the rule the evidence supports is `weight(week)`: 0.25 through week 9, 0 after.

**Wired 2026-12-02 the way the PFF trend was** (the owner's confirmation is needed before the deploy; ask if this
checkout is ahead of the server). `_predict_scheduled` calls `game_market(home, away, season, week, components)` after
`_adjusted_prediction`: pts = clip(`MARKET_W` 0.25 x (market number − our strength number), ±`MARKET_CAP` 2.0), where
the market number is the two ratings + the market's home edge (none on a neutral field) and ours is the sum of the
strength pieces (`STRENGTH_KEYS`: roster, the units, DVOA, coaching, home field). Component `market`, carried whole,
split across the two scores so the total is untouched; injuries, missing starters, scheme, context stay on top.
It is 0 in week 1 (no lines yet) and from week 10, so it was SILENT from the day it was wired (week 13) and first
moves a live number in week 2 of 2027. On the 2026 replay the rule moves a weeks 2-9 game 0.67 on average, 1.83 at
most, none capped; miss −0.073 ± 0.054, 7 picks flip, record against the line 77-80 either way, distance to the
line 2.62 → 2.26. It must stay VISIBLE: gold ⚖️ row + note in the Matchup breakdown (the two ratings, the market's
number, ours, the margin without it), gold row on the slate card ("changed the pick" / "made it a play" via
`_price_without` in `_finalize_slate`), marker in the top-five strip, with/without tile on Model record
(`ledger_stats()["market"]`). If the tile does not favour it over a real sample, set `MARKET_W = 0.0`.
- It reads our number AFTER the calibration factor, so in weeks 2-9 it hands back a quarter of any re-scaling: the
  calibration override (or a different talent weight) moves the board only 0.75 as far there. `ml/calibrate`
  re-prices its ledger dials and the override tile with that damping (`_market_share`). The measured calibration
  itself reads the raw margin and is untouched, so the override needs NO re-basing for this term.
- A card frozen in the ledger shows the market piece FROZEN with it (`_overlay_locked`), never today's re-prediction:
  the rows of 2026 carry none. The replay carries it as `c_market` (as-of by construction: earlier weeks' lines only).
- `clear_caches()` calls `ml.market.clear()` on every pull (the schedule's lines move).
Same day, from the same two games: the model leans to the OFFENCE-first team about twice as hard as the line (per
point of tilt: model −0.24, line −0.10, result −0.12 ± 0.14), the excess sits in the roster-talent half; raising the
defence share of the talent weights does not remove it (rejected), a smaller talent share late in the season is
suggestive only (`TALENT_W` 0.40 in weeks 7-12: −0.063 ± 0.038) and stays the owner's dial. See `docs/DATA_MAP.md`.

## Calibration (report only)

**The results blend is two-part since 2026-11-10** (`ml/current.k_games()`): `K_GAMES` 4 for the
games of weeks 1-9, `K_GAMES_LATE` from week 10 — **2 since 2026-12-07**, 3 before that (this season's weight after
twelve games 86%, not 80%; owner, "Yes, wire it", after the week-13 review: on the unit replica of the results half,
weeks 10-18 of 2021-25, K 2 vs 3 is −0.029 ± 0.013, 4 of 5 seasons, K 1 −0.050 ± 0.027, cover record unchanged; 2026 alone
flat, +0.005 ± 0.058, and he was told 2.2 standard errors is under the screen's bar and the card's rule would not adopt it.
The measured calibration ratio moved 0.7249 → 0.7212, so the 0.85 override was not re-based; week 13 moved 0.2 points on
average, 0.5 at most. Tested the same day and NOT wired: more weight on defence — worse in 4 of 5 seasons, its flipped
picks 4-9 in the 2026 replay; see `docs/DATA_MAP.md`). The first step, on 2026-11-10, was 4 → 3 (this season's weight after nine games 75%, not
69%). Owner's call ("we are at halfway in the season... increase the weightage of teams doing well
this season and recently"), sized by the harness: weeks 10-18 of 2021-25, K 3 vs 4 is −0.019 ±
0.017, K 2 −0.015 ± 0.037, K 6 +0.070 ± 0.029; in weeks 1-9 K 3 costs +0.114 ± 0.027, hence a
late rule and not a new constant. A per-game recency decay (0.95) measured −0.033 ± 0.028, carried
by 2025 alone, and was not added — the PFF trend term is the recency lever. The card measures
each K on its own weeks (`K_GAMES`, `K_GAMES_LATE`) and home field against the rule as it runs.

`ml/calibrate.py` re-measures the blend dials every week inside the refresh (`rebuild_light`)
and on first open of `/api/calibration`: the results-blend K (`ml/current.K_GAMES`, w = g/(g+K))
and the flat home-field constant, walk-forward 2021 → the current season to date on the same
point-differential harness that set K, every candidate vs the setting in use on two blocks
(2021-25, this season). Log: `data/processed/calibration.parquet` (refresh-managed, git-ignored,
each machine keeps its own). The Model record page draws the table and the adoption-rule
verdict: a candidate "would be adopted" only if it beats the current setting by more than one
standard error on BOTH blocks in two consecutive weekly runs. The job NEVER moves a dial (owner,
2026-11-04: "build it with the adoption rule reporting only"); the owner changes `K_GAMES` by
hand when the card says so. Engine-level dials (QB-out penalty, PFF dial, roster prior) cannot
be replayed over past seasons and stay on the manual 2026 replay harness.

**The market calibration runs on the owner's override since 2026-11-23 (0.9; re-based to 0.85
on 2026-11-24 when the DVOA term widened the raw margin, and to 0.88 on 2026-12-08 when the
defence-follows-results piece narrowed it — same board width each time, see FTN DVOA and `DEF_FOLLOW`)**
(`ml/matchup_engine.CAL_MARGIN_OVERRIDE`; "wire it at 0.9 and deploy"). The factor (final = hfa +
cal x (talent + units), the rest carried whole) is normally MEASURED every refresh as market sd /
raw model sd over the season's priced games (0.77 that week), so the board's gaps are as wide as
the line's; the override makes them wider than the market's. For it: the Model record card
re-priced the 41 frozen rows of weeks 9-11 and every factor above 0.77 missed by less (0.9: -0.38
+- 0.13, 1.1: -0.66 +- 0.34); favourites beat the line by 3.3 +- 1.6 in weeks 7-10 and 2.9 +- 2.8
in week 11 even as the books widened (average line 4.9 -> 8.5; the model was as wide as the books
both times, so this is NOT the model lagging the market); over 20 seasons favourites-vs-line in
weeks 7-11 correlates +0.46 with weeks 12-18 (the seven hot seasons stayed +1.4, all seasons
+0.6). Against it: the 134-game replay is flat at 0.9 (+0.04 +- 0.07 miss; 63-66 -> 65-64; worse
in weeks 2-6, better in weeks 7-10), and 2025 was hot mid-season and reversed. 1.0-1.1 cleared the
card too; 0.9 is the cheap end. It applies only when a measured ratio exists (never over the
0.60 fallback). Every ledger row now stores `cal_measured` beside `cal`; `ledger_stats()["cal"]`
grades the board with and without the override (gold tile on Model record), the Matchup
breakdown names it and shows the margin at the measured factor, and the CAL_MARGIN table's
"current" is the override. If the tile does not favour it over a real sample, or favourites stop
beating the line, set it to None. Revisit before week 1 of next season regardless.

**Home field is 1.5** (`ml/squad.HFA`; `team_hfa` = that + a shrunken per-team deviation; the
harness reads the same constant). It was 2.0 until 2026-11-10, when the owner trimmed it by hand
after the week 1-9 review: the board's home margin sat +0.77 ± 0.27 above the line it was graded
on (home-side picks 31-38, away 22-18), the closing line itself carries ~1.6-1.8 of home edge, and
on the harness 1.5 is free on 2021-25 (+0.003 ± 0.013 vs 2.0) and better on 2026. ZERO was tested
and rejected: worse on 2021-25 (+0.10 ± 0.05), and a weak first-half home edge does not persist
into weeks 10-18 (corr −0.07, 1999-2025). The same review found NO scale problem: the board's
margins are as dispersed as the line's (sd ratio 0.97; `margin_calibration()` matches them by
construction), actual-on-ours slope 1.12 ± 0.24, and stretching or shrinking the gap only raises
MAE — the underdog tilt (56% of picks) is disagreement with the line (corr 0.85), not compression.

Two more dials are measured on the FROZEN LEDGER (since 2026-11-05 every pre-kickoff ledger row
carries the prediction's `components` as JSON + the calibration factor `cal`, written by
`_predict_scheduled` → `ml.ledger.record`): `TALENT_W` (0.55 roster-talent vs 0.45 units in
`ml/matchup_engine._raw_project`) and `CAL_MARGIN` (0.80). One block only, so they report from
`LEDGER_MIN_N` (40) graded rows and need `STREAK_LEDGER` (3) consecutive runs. The same card shows
two ledger STATISTICS: the home lean (actual − predicted margin; the board ran ~1 pt home-heavy
through wk8) and, for contest-graded weeks, the LINE MOVE — `market_spread` (the live book at the
Saturday lock) is now stored beside the pinned Circa `vegas_spread`, and the card reports the
cover rate of following the move and of our pick with/against it. Owner's direction (2026-11-05):
once a season of contest weeks confirms it, rank the Circa five by contest-line-vs-market with
the model as tiebreak and veto — not before.

## Updating every source (weekly, 2026-11-17)

`python -m ml.refresh --season 2026` only refreshes what the live number reads. The rest of
`data/raw` was written once by `fetch_data.py` and went stale: on 2026-11-17 tracking (NGS)
stopped at 2025, FTN charting had no 2026, player stats stopped at 2024. `python update_sources.py`
is the other half (no nfl_data_py; requests then curl): NGS x3, FTN, player / seasonal stats
(nflverse's renamed `stats_player` release mapped back to the old column names, offence rows
only), QBR, officials, combine, player ids — each keeps its columns and earlier seasons. NOT
`rosters_weekly`: its 2026 rows are the week-0 snapshot `roster_update.build_2026_roster` writes
from the live depth chart on every refresh, the roster the model reads. The full weekly round:
`ml.refresh` → `update_sources.py` → `python -m ml.weather --archive 2026` (replaces only the
seasons named, since the same day it wiped 2021-25 and had to be restored from git) → ESPN win
rates in the Browser pane (`fetch_espn_winrates.py`; the article's "Through Week N" stamp ran a
week behind on 2026-11-17, pass `--through`) → the PFF pull → `pff_trend.py` → the FTN DVOA pull
(`fetch_ftn_dvoa.py`) → `python backup_ledger.py` → `railway up`.

**A data update can switch a rule on.** `team_styles` reads FTN for play-action / motion /
blitzer rates; with no 2026 charting those were empty, so the two scheme rules built on them
(`ml/matchup_context._offense_vs_defense`) were silent for weeks 1-10 and would have come on
mid-season with the update (4 of 13 week-11 games, 0.5-0.8 each). Tested before letting them
(scratchpad `pa_rule.py`, 534 games 2022-25): play-action vs a blitzing front has the wrong sign
(market −0.22 ± 0.22, result −0.91 ± 1.00 where the rule adds +0.8; worse in all four seasons)
→ `PA_VS_BLITZ_PTS = 0.0`; motion vs man is in line with the market (+0.53 ± 0.31 vs +0.6) with
no measurable gain → kept at `MOTION_VS_MAN_PTS` 0.6. After any source update, diff the board's
components before and after (scratchpad `wk11_comp.py`) and account for every move.

## Self-diagnosis: the season replay (2026-11-18)

`python replay_season.py --season 2026 --weeks 2 10 --weekly-rosters <roster_weekly_2026.parquet>`
re-predicts every past week with TODAY'S code on that week's as-of inputs (a `pandas.read_parquet`
wrapper: play-by-play / snaps / PFR before the week, scores blanked, that week's injury report,
the depth chart of the Saturday before from the cumulative `depth_charts.parquet`, the weekly
roster's reserve list, the newest `pff_history` snapshot older than the week) and writes
`data/processed/replay_<season>.parquet` — one row per game with every component. ~2 minutes a
week, one process per week; never touches the ledger or the slate cache. `python diagnose.py`
reads it: the number vs the result and the line, whether our disagreement with the line carries
information, each component removed in turn and its fitted weight, team-level misses.
Not as-of (today's file): `team_styles`, coaching scores; the PFF unit reports only exist from
week 8, so earlier weeks are flagged `pff_leak`. ~134 games is a list of SUSPECTS — confirm on the
five-season harness before changing a number.

First run (134 games, weeks 2-10): model MAE 9.78 vs the closing line's 9.36 (+0.41 ± 0.26);
(result − line) on (model − line) slope −0.08 ± 0.34 and 64-64 against the spread — our
disagreement with the line is noise, as on every earlier measurement; home teams ran −1.9 ± 1.1
against BOTH model and line (a 2026 feature of results, not of the model). Roster talent and the
scoring baseline are sized right (the line prices them at x0.90 ± 0.11 and x0.86 ± 0.21). Team
misses are no wider than chance (4.6 vs 4.2). The one piece the model was better WITHOUT was
`scheme` (−0.096 ± 0.066 vs the result, −0.117 ± 0.064 vs the line): the mobile-quarterback rule
was then tested on 687 games of 2021-25, found empty and set to 0 (note at
`MOBILE_VS_POOR_CONTAIN_PTS`); the PFF coverage clash is the other half of that loss (slope
−3.3 ± 1.7 on 108 games) and was SWITCHED OFF by the owner on 2026-12-02 (`_COV_PTS_CAP = 0.0` in `ml/matchup_context.py`; "turn off the
coverage clash and deploy", after it took a point off Seattle in week 13's Cowboys-Seahawks). Week 13 moved 0.6 on
average, 1.0 at most; two unranked picks flipped (Bengals-Browns, Texans-Steelers), 49ers-Giants replaced
Jaguars-Bears at rank five. Scheme is carried whole, so the calibration override needs no re-basing. The
`pff_scheme_*` tables are still pulled; do not switch it back on unasked. Tested and
REJECTED the same day: keeping the regular quarterback in the talent rating while his absence is
charged (a suspected double count — the replay got worse, +0.049 ± 0.022) and fading the
quarterback charge with games missed (391 backup starts: the market takes MORE than the rule from
the third game on, not less). Open: the missing-starters term at 0.6 shows no gain at any size in
the replay and the line prices it at x0.14 ± 0.43.

**Replay flaw found 2026-11-23:** the weekly roster file only lists teams that PLAY, so
`_roster_asof` (a single-week slice) dropped the teams on a bye, their roster rating came back
empty, `calibration()` hit its try/except and weeks 5-10 ran at the 0.60 fallback instead of
~0.77. Fixed (each team's latest week; the driver now warns when a week sits on the fallback).
Rescaled to 0.77 the first run's conclusions hold: miss 9.73 vs the line's 9.36 (+0.37 ± 0.26),
disagreement slope +0.02 ± 0.33, 62-67, scheme still the one harmful piece (−0.104 ± 0.066),
result-on-model slope 0.96 ± 0.18. Replay rows carry `cal_measured` too.

## The server's records, and the ledger loss of 2026-11-26

`picks_ledger.parquet` (the season's frozen picks), `calibration.parquet`, `kalshi_exposure.jsonl` and
`social_posts.jsonl` exist ONLY on the Railway volume; the plan has no volume backups. On 2026-11-26 a
deploy shipped the laptop's ledger (it had gained a column, `game_locked`, from a local test) and
`dashboard/seed.py`'s schema-upgrade branch copied it over the volume's: eleven weeks of game-by-game
record were lost for good. What stands now:
- `seed.py` never replaces `_SERVER_RECORDS` from the image, and `.railwayignore` keeps the laptop's
  ledger, calibration log, slate cache and replay files out of the upload.
- `python backup_ledger.py` pulls the server's records into `data/backups/` (git-tracked). Run it in
  the weekly round BEFORE `railway up` and before any deploy that changes the ledger's columns.
- The volume is readable and writable from the laptop: `railway volume files -v nfl-engine-volume
  list|download|upload` (Git Bash: `MSYS_NO_PATHCONV=1`). Never test locally in a way that writes
  `data/processed/picks_ledger.parquet` and then assume it stays on the laptop.
- `data/processed/record_baseline.json` (git-managed) holds the season totals through week 11 as the
  page showed them (owner: top five 33-20-2, all games 86-71-5; trend and line-move tiles from his
  screenshots). `ml.ledger.grade` and `ml.calibrate.ledger_stats` count those plus every later week.
  The ledger rows of weeks 1-11 are REBUILT from laptop builds (column `recon`; about one pick in
  nine differs from what was frozen, week 6 was built after its games) and are shown as such on
  Model record — they are not what the totals were graded on. Do not re-derive the totals from them.

## One game, one number

Every page that predicts a SCHEDULED game (Schedule & Picks slate, Matchup page) goes through `_predict_scheduled` in `dashboard/server.py`: venue from the schedule row
(a listed Neutral site removes home field), travel/rest/weather deltas, total anchored to the
market line. Never call `_adjusted_prediction`/`project_game` directly for a game that is on
the schedule — in week 7 2026 the Matchup page did, treated Steelers–Saints in Paris as a Saints
home game, and leaned the opposite way to the board being graded. The Matchup page also shows
the board's own row (`_board_row`: its line source and, after the Saturday lock, the frozen
numbers). `python tests/test_matchup_slate_agree.py` (slow, builds the current week) fails if
any page disagrees with the slate; run it after touching prediction routing.

## Gotchas

- **Standalone build scripts**: `coaching_metrics.py` and `update_styles_2025.py` are run directly
  (`python coaching_metrics.py …`), not imported. They derive paths from `Path(__file__).parent`,
  so they MUST stay at the repo root (the `engine/` copies were broken and have been removed).
- **No future leakage**: composite uses `shift(1)` rolling means; `backtest_picks.py` rebuilds
  styles using only prior seasons. Preserve this when touching anything used in backtests.
- **Schema drift**: `predict.load_engine_data()` has defensive normalization for nflverse
  depth-chart schema changes (2026). Expect missing/renamed columns from upstream.
- **Fallbacks everywhere**: lookups fall back to most-recent-season when exact (team, season)
  isn't found. A prediction with sparse data still returns — it doesn't error.
- **Windows + OneDrive**: repo lives under a OneDrive path with spaces. Quote paths. Shell is
  PowerShell; a Bash tool is also available.
- **Laptop refresh and the work network**: python's connection is reset on the larger GitHub
  release files (play-by-play, depth charts, rosters), which silently left local data a week
  stale on 2026-11-10. `ml/refresh._fetch_first` now retries through the system `curl`; if local
  numbers look old, check `data/raw/depth_2026_current.parquet`'s `dt` and the max week in
  `pbp_<season>.parquet` before trusting a local build. The server is unaffected.
- **OneDrive file locks**: a write to a repo file can fail with `OSError: [Errno 22]` while
  OneDrive syncs it; retry after a second (patch scripts in the scratchpad do).

## Hosting & data refresh (Railway)

The Flask dashboard is deployed on Railway (`nfl-engine-production.up.railway.app`) via
gunicorn, and is reached publicly at the brand domain **www.halfbloodbettingprince.com**
(canonical; the bare apex redirects to www at Cloudflare's edge): CNAMEs to the Railway
custom-domain targets, Cloudflare SSL mode Full, added 2026-10-24 because the owner's work
network (Zscaler) blocks every `*.up.railway.app` hostname at the TLS handshake. Railway
issued the www certificate; the apex one hit a Let's Encrypt rate limit, which is why www is
canonical. `PUBLIC_BASE_URL` on the service points at www.
Two hard rules for anything that runs ON the server:

- **Never import `nfl_data_py` in the runtime path.** It pins `pandas<2`, which conflicts
  with the engine's pandas 3 and breaks the build. Runtime deps live in `requirements.txt`;
  the fetch-only libs (nfl_data_py/requests-for-fetch/tqdm) live in `requirements-fetch.txt`.
- **The server reads local parquet only.** The exceptions are `ml/refresh.py`, which
  downloads nflverse **release** parquets directly over HTTPS (pandas + requests, no
  nfl_data_py) for a *light* current-season refresh: injuries + PBP + schedules, then
  rebuilds `situational_stats` + `team_styles` (`python -m ml.refresh --season 2026`) —
  it does **not** rebuild composite/the full engine, that stays an offline `run_engine.py`
  job — and `ml/weather.py`, which every refresh (light and full) calls for the kickoff-window
  forecast of the week's outdoor games from Open-Meteo (free, no key) into
  `data/raw/weather_forecast.parquet` (refresh-managed, git-ignored). The schedule's own
  temp/wind are empty before kickoff, so `ml.context.game_context` reads that forecast (the
  slate card shows "Forecast: 52°F, wind 15 mph"), and `ml.projections.project_matchup`
  takes the same `game_weather(row)` dict to cut the passing lines
  (wind and rain multipliers measured on the 2021-25 archive, `python -m ml.weather --archive`).
  The board's total is market-anchored, so weather moves the box score, not the pick.

Refresh is exposed at `POST /api/refresh` (guarded by the `REFRESH_TOKEN` env var) +
`GET /api/refresh/status`, and can run on an in-process daily schedule (`REFRESH_DAILY=1`,
`REFRESH_HOUR`, `REFRESH_SEASON`). After a refresh the server clears its in-process caches
(`clear_caches()` in `dashboard/server.py`). Persistence uses a Railway **Volume** at
`/app/data`; `dashboard/seed.py` (run before gunicorn) seeds it from the build-time
`data_seed/` copy on first boot.

The dashboard (`dashboard/season2026.html`) is a hash-routed SPA: Rankings, Team profile
(`/api/team_profile`), Trends (`/api/team_trends`), Matchup (`/api/matchup_full`), Refresh.
**Player props were removed on 2026-11-23** (owner: "Remove player props completely from the
model"): `ml/props.py`, `ml/props_ledger.py`, `backtest_props.py`, `fetch_prop_history.py`, the
`/api/props*` routes, the Player Props and Props Record tabs, and the per-event Odds-API pull
(`ml/odds.py` now only reads game spreads and totals). The projected box score on the Matchup
page (`ml.projections.project_matchup`) is a different feature and stays. Everything is in git
history before that date; do not rebuild it unasked.

## Social posts (social/)

The weekly top-5 ATS picks go out as an image (1080×1350) and a vertical video (1080×1920,
~21 s) to YouTube Shorts, Instagram and X. `social/content.py` reads the FROZEN board
(`_slate` + `_overlay_locked`) and the season record; `social/render.py` draws with PIL and
encodes through the ffmpeg binary in the `imageio-ffmpeg` wheel (no system ffmpeg);
`social/publish.py` calls the official APIs with credentials from Railway variables
(`YT_*`, `IG_*`, `X_*`, see `docs/SOCIAL_SETUP.md`); `social/post.py` renders, publishes once
per platform per week (`data/processed/social_posts.jsonl`, refresh-managed on the volume) and
is called from the refresh job (`post_if_due`, needs `SOCIAL_AUTO=1`) once the Saturday lock has
passed. The rendered files are served publicly at `/social/<season>_wk<NN>/…` because Instagram
fetches media by URL. Manual: `POST /api/social/post?week=&dry=1&platforms=` (REFRESH_TOKEN),
`GET /api/social/status`; local: `python -m social.post --season 2026 --week 7 --dry-run`.

## Kalshi (Betting > Kalshi tab)

Ported from the tennis engine. Four modules under `ml/`, one boundary:
- `kalshi.py` reads the account and prices/sizes (RSA-PSS auth over `ts+METHOD+/trade-api/v2/path`,
  fee `ceil(0.07·C·P·(1−P))` per order, Kelly net of fees). Nothing in it can spend.
- `kalshi_match.py` maps a scheduled game to Kalshi's `KXNFLGAME` / `KXNFLSPREAD` / `KXNFLTOTAL`
  events. EXACT series only (dozens of sibling NFL series exist); both teams must sit in the
  same event on the game's date; Kalshi codes differ from nflverse (`LAR` vs `LA`, see `TEAM_CODES`).
- `kalshi_order.py` is the ONLY module that can place an order: one order per call, reachable only
  from `POST /api/kalshi/submit` with `confirm=true`. Re-reads the market first (closed / empty
  book / ask drifted > `KALSHI_MAX_PRICE_DRIFT` / kicked off → refuse). `client_order_id` is minted
  once per ticket and reused on retry. **Dry run unless `KALSHI_ARM=1`; demo API unless `KALSHI_LIVE=1`.**
- `risk.py` enforces `KALSHI_MAX_TICKET_PCT` (2%) and `KALSHI_MAX_DAILY_PCT` (20%) server-side; the
  exposure ledger `data/processed/kalshi_exposure.jsonl` is refresh-managed on the volume and git-ignored.

Tickets are priced from the MARKET-BLENDED probability (`_kalshi_probs` in `dashboard/server.py`),
not the raw model, because the raw model does not beat NFL markets out-of-sample. YES contracts
only (a bid on the team's own market/strike); at most one ticket per market type per game.
Kickoff comes from our schedule (`ml/ledger.kickoff_utc`), never from Kalshi's timestamps.
Credentials: `KALSHI_API_KEY_ID` + `KALSHI_PRIVATE_KEY` (PEM text) as Railway service variables —
never in the repo, never handled through chat. Tests: `tests/test_kalshi*.py` (script-style).

## Conventions

- Match the existing style: heavy docstrings at the top of each module describing inputs/outputs,
  section banners (`# ──── …`), and inline comments justifying every tuned constant.
- Scripts use `argparse` with `--season` / `--seasons` / `--week`. Outputs go to `data/processed/`.
- Paths are always derived from `Path(__file__).parent` — keep it relocatable.
