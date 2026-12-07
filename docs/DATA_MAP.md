# Data map — what we collect, what the model reads, what has been tested

Written 2026-11-11 after the owner's challenge: *"All this data and we are just not making use of
it. The model should understand what data feeds into what and how it can be combined."* Keep it
current: when a source is added, a signal wired or a test run, update the matching table.
`python screen_features.py` regenerates the screen at the bottom.

## 1. Sources that reach a game prediction

| Source (data/raw unless noted) | What it becomes | Where it enters |
|---|---|---|
| `pbp_<season>.parquet` (72 columns, 2019+) | opponent-adjusted pass / rush EPA per play on offence and defence; EPA lost to sacks; pass success rate; quarterback efficiency over five seasons; team passing level; who the regular quarterback is and how many games he has missed; pace and pass rate; field-goal make rate | `ml/adjust` → `ml/current` → `ml/matchup_engine.team_units` (the 45% results half); `ml/squad._qb_value_table`; `ml/projections` (QB charge) |
| `schedules.parquet` | scores (points for / against, K blend), closing and current lines, venue, rest, kickoff | results blend, per-team home field, the margin calibration (market scale), market-anchored total, picks and grading; the closing lines of the weeks already played → market ratings → the first-half `market` term (`ml/market.py`, weeks 2-9) |
| `injuries`, `depth_2026_current`, `rosters_2026`, `data/processed/availability_overrides.json` | who is out | quarterback charge, skill-player charges, unit injury deltas |
| `snap_counts` (current season, in the availability pull) | each player's share of his unit's snaps | missing-starters term `lineup`: 0.6 points per injured lineman / defender, results-half share for players traded away or acquired |
| `snap_counts`, `seasonal_stats`, `player_stats`, `rosters_seasonal`, `pfr_defense`, `pfr_passing` | player production and playing time | the stats side (20%) of the roster-talent units, depth-chart ratings, box-score projections |
| `data/processed/pff_grades*.parquet`, `pff_season_*.parquet` (licensed, local + deploy only) | PFF grades of the men who play, snap-weighted, blended toward last season | the PFF side (80%) of the roster-talent units (55% of the raw margin) |
| `data/processed/pff_scheme_*.parquet` | man / zone rates and receiver splits | coverage clash — OFF since 2026-12-02 (owner; `_COV_PTS_CAP` 0.0, was 0.5 points) |
| `data/processed/pff_trend_teams.parquet` | week-to-week PFF trend | `ml/trend`, at most 1.5 points, the week after a pull |
| `data/processed/coaching_scores.parquet` | multi-year coaching score | coaching unit |
| `weather_forecast.parquet` | kickoff forecast | the box score's passing lines (the total is market-anchored) |
| `data/processed/line_overrides.json` | pinned contest lines | what the picks are graded against |

## 2. Shown on the dashboard, not in the number

| Source | Shown as | Why it is not in the number |
|---|---|---|
| `pfr_rushing`, `participation`, `espn_winrates*`, `ftn_data` → `line_metrics.parquet` | Trenches card, League Stats line columns | predicts margins but is priced by the line and adds nothing to our prediction (`ml/line --backtest`) |
| PFF true-pass-set grades | Trenches card, "Pass set" column | same family, display |
| `pff_trend_players.parquet` | players trending up / down | recovered single-week grades are approximations |
| `situational_stats`, `team_styles` | profiles, trends, style labels | descriptive |

## 3. Collected, and read by nothing in the runtime model

| Source | Seasons | Screened? |
|---|---|---|
| `ngs_passing / rushing / receiving` (tracking: time to throw, aggressiveness, completion over expected, rush yards over expected, separation, cushion, YAC over expected) | 2021-25 | yes, `screen_features.py` (`o_/d_ngs_*`) |
| `ftn_data` (charting: play action, motion, screens, RPO, out of pocket, interception-worthy, catchable, contested, drops, QB-fault sacks, blitzers) | 2022-25 | yes (`*_rate`, `play_action_epa`, `motion_epa`), on the seasons it covers |
| `pfr_passing / rushing / defense / receiving` charting (bad throws, drops, hurries, hits, yards before / after contact, broken and missed tackles) | 2019/21-26 | yes (`o_/d_bad_throw_rate`, `yards_before_contact`, `missed_tackle_rate`, …) |
| `participation` pressure flag, time to throw, pass rushers, box count | 2016-25 (ended) | yes (`pressure_rate`, `clean_epa`, `blitz_*`, `box_count`) |
| `officials` | 2021-25 | no — crew effects are a penalty story, and penalty EPA tested as noise |
| `qbr` | 2021-23 | no — stale after 2023 |
| `kicking_stats` | 2021-24 | no — 57 rows; field goals are screened from play-by-play instead |
| `combine` | 2000-26 | no — draft-capital prior already used for young quarterbacks |
| `weather.parquet` archive | 2021-25 | used once, for the wind / rain pass multipliers |

## 4. What has been tested, and the verdict

| Idea | Evidence | Verdict |
|---|---|---|
| Home field 2.0 → 1.5 | board +0.77 ± 0.27 home vs the line; 1.5 free on 2021-25 | wired 2026-11-10 |
| Home field 0 | +0.10 ± 0.05 worse on 2021-25; weak first halves do not persist | rejected |
| Margin scale ("compression") | board sd / line sd 0.97 | no change |
| Results blend K = 3 from week 10 | −0.019 ± 0.017 on weeks 10-18 | wired 2026-11-10 (owner's call) |
| Per-game recency decay | −0.033 ± 0.028, one season | not wired |
| PFF week-to-week trend | t +1.5 on 25 games | wired 2026-11-10 on the owner's call; graded weekly with / without |
| Backup quarterback: more in the first two games | line 2.6-2.9 vs our 1.8 | wired 2026-11-10 |
| Backup quarterback: the team's passing level | +6.7 ± 1.9 pts per 1.0 EPA/dropback (market), calibration by thirds | wired 2026-11-11 (modest: MAE −0.06 to −0.09 ± 0.05) |
| Quarterback split into clean-pocket / pressure | no better than the percentile gap | not wired |
| A backup's own form this season | slope +2.3 ± 10.9 | not wired |
| Pass defence at half weight | −0.038 ± 0.011 | wired 2026-11-11 |
| Sack avoidance term | −0.026 ± 0.012 | wired 2026-11-11 |
| Offence pass success rate term | −0.036 ± 0.010 at 0.4, a further −0.014 ± 0.005 at 0.6, every season | wired 2026-11-11 at 0.6 |
| Offence sack RATE on top of sack EPA | −0.016 ± 0.011 | not wired |
| Defence interception rate | −0.007 ± 0.006 | not wired |
| Defence success rate allowed | +0.012 ± 0.007 worse | rejected |
| Rush weights up or down | flat | no change |
| Missing non-QB starters by snap share | market −0.44 ± 0.06 and result −0.95 ± 0.29 per starter (2021-25); our 2026 board +0.81 ± 0.19 above the line per missing starter | wired 2026-11-11 at 0.4, raised to 0.6 on 2026-11-12 by the owner (linemen, defenders; trades on the results half) |
| Missing receivers / backs: stars, and two out together (scratchpad `skill_absence.py`, 687 games 2021-25) | market takes −0.28 ± 0.13 per point the live rule charges and −1.66 ± 0.66 per 100% of targets missing (rule: 2.1); a 22%+ receiver out: market −0.63 ± 0.47 vs the rule's 0.60; two 12%+ receivers out together: extra −0.23 ± 0.40; square, biggest-vs-rest, concentration and EPA-per-target quality all null, every variant worse out of sample | left as is 2026-11-12 — the rule is right for a number one and generous for secondary receivers; no compounding |
| Scheme rules on FTN charting, silent all 2026 until the 2026-11-17 source update (scratchpad `pa_rule.py`, 534 games 2022-25) | play-action vs blitzing front: market −0.22 ± 0.22, result −0.91 ± 1.00 where the rule adds +0.8, worse in 4/4 seasons; motion vs man: market +0.53 ± 0.31 where the rule adds +0.6, no gain | play-action rule set to 0; motion rule kept |
| Season replay, every component removed in turn (`replay_season.py` + `diagnose.py`, 134 games of 2026 wk2-10) | disagreement with the line is noise (slope −0.08 ± 0.34, 64-64); roster / baseline sized right; scheme is the one piece the model is better without (−0.096 ± 0.066) | diagnosis tool, re-run each month |
| Mobile QB vs contain rule (scratchpad `mobile_rule.py`, 687 games 2021-25) | market −0.04 ± 0.19, result +0.42 ± 0.89 per point of the rule, MAE +0.008 ± 0.021; −0.066 ± 0.038 in the 2026 replay | set to 0 on 2026-11-18 |
| Regular QB kept in the talent rating while his absence is charged (suspected double count) | replay worse, +0.049 ± 0.022 vs the result | rejected, reverted |
| QB-out charge fading with games missed (391 backup starts) | market takes 1.6-2.3 from the third game on against the rule's 1.2-1.5; every fade worse vs the market | rejected |
| Market calibration above the measured ratio (Model record card on 41 frozen rows; scratchpad `follow_dial.py` on the 134-game replay; `fav_tilt.py` on favourites vs the line 2006-25) | ledger: 0.9 −0.38 ± 0.13, 1.1 −0.66 ± 0.34; replay: 0.9 +0.04 ± 0.07, 1.0 +0.13 ± 0.13 (worse wk2-6, better wk7-10); favourites run carries (corr +0.46, 20 seasons) | owner wired 0.9 on 2026-11-23 (`CAL_MARGIN_OVERRIDE`); with/without tile on Model record |
| PFF trend adjusted for the opponent (scratchpad `opp_trend.py`, 144 team-stretches / 46 next-week games of 2026; cover-margin check on 4,285 games 2006-25) | a team's step falls 0.77 ± 0.20 per grade point of opponent quality and rises 1.13 ± 0.10 per point of that game's margin-vs-line (r 0.69); opponent-adjusted trend +0.071 ± 0.074 vs raw +0.058 ± 0.072 (corr 0.95); with the scoreboard removed −0.053 ± 0.098; last week's cover margin alone: −0.0125 ± 0.0109 over 20 seasons, 48.5% | opponent adjustment not wired (no measurable gain); the trend is mostly last week's result vs the spread — owner told, his dial |
| FTN DVOA, as published after each week (owner subscribed 2026-11-24; `data/raw/ftn_dvoa/` + `ftn_dvoa_asof.csv`, licensed, git-ignored; scratchpad `dvoa/dvoa_test.py`) | 2003-25, 5,967 games: beats raw point differential (−0.066 ± 0.027) but vs the closing line slope +0.097 ± 0.053, 50.8% against the spread, no MAE gain blended into the line. Added to the engine's results inputs 2021-25 (1,359 games): weighted DVOA −0.025 ± 0.024 (5 of 5 seasons), total −0.021 ± 0.023, special teams +0.023 ± 0.015; DVOA alone ≈ our inputs (corr 0.92). 2026 replay: mixing 25% in −0.022 ± 0.086, 68-74 vs 69-70 | screen: no candidate clears the bar. Priced on the engine replica the same day (`dvoa/dvoa_price.py`): weighted DVOA W 1.0 −0.021 ± 0.011, 5 of 5 seasons, 2026 −0.029 ± 0.031 → WIRED as `W_DVOA` 1.0 (owner: "chase the 0.02"); calibration override re-based 0.9 → 0.85 to keep the board's width; display columns + Matchup card |
| Season retrack, 2026-12-01 (`replay_season.py` weeks 2-12 with today's code, 163 games; scratchpad `retrack/lag.py`, `lag2.py`, `hist.py`) | model MAE 9.38 vs the closing line 9.12 (+0.26 ± 0.25), 77-78; cover-on-edge slope +0.30 ± 0.28. Today's code vs the code live at each lock: −0.01 ± 0.22, 55 of 147 picks differ. By block the gaps were too WIDE in weeks 2-8 (result-on-model 0.77, 0.59; the measured factor better by 0.12-0.16) and too NARROW in weeks 9-12 (1.38; 0.95-1.05 better by 0.16-0.27) — the market's own pattern (result-on-line 0.70 / 1.13 / 1.48; 7+ favourites 6-19 then 14-2). 2010-25: result-on-line slope 0.97 in weeks 1-4, 1.12 ± 0.06 in weeks 13-18; a hot weeks 9-12 for favourites carries on (corr +0.43). Suspects: lines under 3 (model worse by 1.21 ± 0.55, 12-21), the injuries piece (sign right 56-69, −0.11 ± 0.13). Teams: too low on MIN, TB, BUF; too high on ATL, IND; team-level disagreement does not predict walk-forward (+0.15 ± 0.43). | no dial changed; the 0.85 override is about where late-season history lands (1.16x the line vs 1.12); start next season at the measured factor |
| Toss-up games (closing line under 3), the retrack's suspect, on the engine replica 2021-25 (scratchpad `retrack/tossup.py`: today's unit weights incl. success and DVOA, rebuilt from the repo's own play-by-play; 1,359 games, 325 toss-ups) | model − line miss +0.31 ± 0.16 in toss-ups vs +0.27 ± 0.11 (lines 3-6.5) and +0.57 ± 0.15 (6.5+); toss-ups minus the rest −0.09 ± 0.18, 166-158 against the spread, the same in all five seasons and in 2020. The replica reproduces 2026 (12-25, +0.88 ± 0.50), so the 2026 gap is in the results inputs and is one season. Made as wide as the engine (x1.16) nothing changes. | rejected — 2026 only; no rule for toss-ups |
| Style-dependent weights (owner, 2026-12-01: quarterback / passing units up for passing teams, backs / rushing up for running teams). Results half on the engine replica 2021-25 (scratchpad `retrack/style_units.py`, 1,359 games; each offence's passing and rushing z scaled by its neutral pass / run share over the league's); talent half on the 2026 replay (`retrack/asof_squad.py` + `style_talent.py`, 163 games; backs and receivers, pass block and run block split apart; defence scaled by the opponent's mix) | Results: +0.007 ± 0.003 at full strength, worse in 5 of 5 seasons, +0.015 ± 0.007 doubled; the REVERSED rule −0.005 ± 0.003 (5 of 5); free fit of the interaction −4.4 ± 3.1 (passing), −7.5 ± 5.4 (rushing) where the rule is +1. Talent: +0.006 ± 0.012 (today's units), +0.015 ± 0.012 (split units), backs x3 +0.007 ± 0.022; QB-talent x pass-share −11 ± 13, back-talent x run-share −22 ± 9. The lever is small: neutral pass share has an sd of 3-5 points across teams (54-69%), so the rule moves a margin 0.07-0.11 on average. A flat quarterback weight of 0.25-0.60 is also flat (±0.03). | rejected — weights stay fixed |
| Defence talent units vs PFF TEAM defence grade (2026-12-02, from the owner's Cowboys-Seahawks question: Dallas's defence units sit at z −0.44 where its team defence grade is z −1.58 — only one corner among its five most-played coverage men, no run-defence unit beyond `def_team` 0.05). 2026 replay, weeks 6-12, 100 games, as-of team-grade snapshots from `pff_history` (scratchpad `wk13/def_flatter.py`): the three defence units swapped for the team grade at the same weight and width | As-of corr of the units with the team grade 0.68-0.78 (offence 0.83-0.89); most flattered CHI, DAL, NO, JAX, CAR, DEN, most short-changed PIT, TB, ARI, NYJ. The LINE sides with the team grade (slope +1.14 ± 0.31 of a full swap; distance to the line −0.178 ± 0.090), the RESULT cannot tell (slope +0.78 ± 1.27; MAE −0.030 ± 0.093 full, −0.020 ± 0.047 half; weeks 9-12 +0.050). The same swap on OFFENCE has the wrong sign (result −2.38 ± 0.91). Moves a margin 0.9 sd; Cowboys-Seahawks by 0.8. Same day: Dallas sat +2.10 ± 0.43 above the line in all 11 replayed games (result −2.55 ± 3.21 vs the model, −0.45 vs the line; our side 5-5); week 13 lines are 2-8 points wider than the market's own weeks 1-12 ratings imply in 12 of 14 games and the board sits 2.0 short of the favourite on average (10 of 14 on the underdog, all five ranked) | not wired — closer to the market, no gain against results on 100 games; re-test when a second season of snapshots exists |
| Offence-first vs defence-first teams (2026-12-02, owner: Cowboys at Seahawks and Panthers at Vikings "out of whack"). Tilt = (defence gap − offence gap) in as-of points per game, both teams with 4+ games; what the model misses by regressed on it (scratchpad `wk13/def_weight.py`, `def_share.py`): 2021-25 engine replica of the results half (1,039 games) and the 2026 full-model replay (115) | Results half, five seasons: no tilt (result − model −0.007 ± 0.052 per point; line − model −0.023 ± 0.012). 2026 full model: the line sits +0.132 ± 0.028 per point toward the defence-first team (result +0.113 ± 0.118; weeks 2-8 +0.25 ± 0.17, weeks 9-12 −0.07 ± 0.17). The model leans to the offence-first team −0.236 ± 0.065 per point, the line −0.104 ± 0.058, the result −0.122 ± 0.137; the excess sits in the roster-talent piece (−0.137 ± 0.029; results pieces −0.075). Week 13's two extremes are those two games (tilt +21.0, +17.5 = 2.8 and 2.3 points against the line). Standing team gaps in the replay: MIN −3.37 ± 0.42 below the line in all ten games (result +4.6 ± 4.0 above the model), CAR +2.31 ± 1.08, DAL +2.10 ± 0.43. Defence share of the talent weights 0.34 → 0.42 / 0.50 / 0.58 at the same width: −0.006 ± 0.030 / −0.016 ± 0.061 / −0.008 ± 0.092, tilt barely moves (0.132 → 0.071) | defence share rejected; the lean is a 2026 talent-half feature, not a results-half one — a suspect, the market's view not yet the result's |
| Roster-talent share by part of the season (same day; `TALENT_W` 0.55, scratchpad `wk13/talent_w.py`, replay pieces re-mixed at the same width) | Weeks 2-6: 0.70 −0.013 ± 0.036, 0.40 +0.009 ± 0.036. Weeks 7-12 (86 games): 0.40 −0.063 ± 0.038 (line −0.085 ± 0.038), 0.25 −0.110 ± 0.075, 0.70 +0.089 ± 0.040; weeks 9-12 alone 0.40 −0.014 ± 0.049. Frozen-ledger card through week 12 (58 rows): 0.45 −0.027 ± 0.032, 0.35 −0.045 ± 0.063, 0.25 −0.048 ± 0.091. Joint fit weeks 7-12: the line prices the roster piece x−0.15 ± 0.21 and the results pieces x1.81 ± 0.22, the result x0.23 ± 1.04 and x2.35 ± 1.12 (weeks 2-6: line x0.88 / x0.52). Week 13 at 0.40 moves the two flagged games 0.5-0.7 | open — same direction on replay and ledger, under two standard errors; the Model record card (TALENT_W) keeps measuring it; owner's dial |
| Reading the market (owner, 2026-12-02: "read the lines and how market is adjusting and adapt to it"). `ml/market.py`: as-of team ratings from the closing lines of the weeks already played (half-life 3 weeks, last season's closing view as the prior), `python -m ml.market --test --replica … --replay …`. Three uses tested: (1) the rating blended into our number, (2) the week's MOVE (line − what the earlier lines implied) faded or followed, (3) a calibration factor that follows the market's recent WIDTH (scratchpad `wk13/market_ratings.py`, `mkt_blocks.py`, `width_adapt.py`) | Rating alone 2011-25 (3,664 games): 10.34 vs the week's line 10.04 (+0.31 ± 0.05). (1) 2021-25 replica at 0.25: weeks 2-9 −0.077 ± 0.031 (5 of 5 seasons; 0.50 −0.119 ± 0.061), weeks 10-13 −0.001 ± 0.036, weeks 14-18 +0.037 ± 0.024 (worse 4 of 5); 2026 full model: weeks 2-9 −0.097 ± 0.074, weeks 10-12 +0.167 ± 0.110; record against the line unchanged. (2) result − line on the move −0.017 ± 0.065; fading moves of 4+ 372-330 (53%), 1+ 1372-1295 (51%). (3) −0.001 ± 0.007 to −0.009 ± 0.016. Also: the week's lines always look about 2 points wider on the favourite's side than such a rating implies (weeks 3-11 +1.6, weeks 12-18 +2.0 — selection and lag); week 13 of 2026 was +3.3. Favourites beat the line by +0.71 ± 0.33 in weeks 12-18 of 2011-25 | (1) clears the bar as a FIRST-HALF term only (`weight(week)`: 0.25 through week 9, 0 after) — WIRED 2026-12-02 as the component `market` in `_predict_scheduled` (carried whole, cap 2.0, total untouched; gold Matchup row, slate row, top-five marker, with/without tile `ledger_stats()["market"]`); silent for the rest of 2026 by its own rule, first live in week 2 of 2027; on the 2026 replay the rule moves a weeks 2-9 game 0.67 on average (1.83 at most), miss −0.073 ± 0.054, record against the line unchanged (77-80), 7 picks flip. (2) and (3) rejected |
| Why the Vikings sit below the line (2026-12-07, after week 13 went 4-9; Panthers +7 lost by 13 with the board at Vikings by 0.3). 2026 replay weeks 2-12 + the frozen week-13 rows (176 games), per-team ratings of every component against the line's and the result's; the 2021-25 results-half replica for standing gaps (scratchpad `wk13/min1.py`-`min5.py`) | MIN below the line in all 11 games, −3.63 ± 0.46 (result +5.4 ± 3.7 above the model, +1.7 ± 3.6 above the line). Rated 18th by the model (−1.3), 14th by the line (+1.4), 10th by results (+4.3). It is the league's most defence-first team: points allowed 1st (15.9), adjusted pass-defence EPA 1st, offence 27th in points. Talent half: PFF grades the defence ordinary (team coverage 52.7, team defence 67.0; our coverage unit 56.4, rank 23 — PFF's own team grade agrees, so not our unit's construction). Results half: four offence terms against two defence terms at lower weight nets to about zero (units −0.13) for a team +3.5 a game. Availability −0.6 a game. Not the talent share: at the same width MIN's gap is −3.64 at `TALENT_W` 0.55, −3.38 at 0.40, −2.72 at 0. Talent share with week 13 added: 0.40 −0.046 ± 0.025 all, weeks 7-13 −0.084 ± 0.035 (0.30: −0.129 ± 0.057), weeks 2-6 flat, cover record 81-89 either way. Standing gaps on five seasons (192 team-seasons): gap through week 9 persists (corr +0.33 with week 10+), but for the 27 teams the replica had 2+ below the line the later result did not side with the line (result − model −0.17 ± 0.92, result − line −0.54 ± 0.81). MIN under the same defensive staff: points allowed 13th / 5th / 7th / 1st in 2023-26, and beat the closing line itself +3.8, +1.9, +2.5 a game in 2024-26 | no change — a results-versus-grades disagreement on one defence; history gives no reason to move a standing gap toward the line late in the season; the late talent share stays the owner's dial (ledger card decides) |
| Stripping turnover / 4th-down / kicking luck from results | +0.005 ± 0.031 | rejected |
| Momentum (last three games vs season) | t +0.9 | rejected |
| Penalty EPA | t −0.34 | rejected |
| Situational factors (division, travel, rest, weather, desperation) | only wind on totals is stable | rejected |
| Trenches (line-play EPA, win rates) | priced by the line | display only |
| Season-only model (drop last season) | 54% vs 59% ATS, MAE +0.26 | rejected |

## 5. The screen — every statistic we can build, against today's inputs

`python screen_features.py` (walk-forward 2021 → last completed season, leave-one-season-out;
each candidate added alone to the results inputs the engine uses). Last run: **228 candidates,
0 clear the bar** (better by 2.5 standard errors and in 4+ seasons). The most helpful:

| Candidate | Δ error ± se | z | seasons better | coefficient t |
|---|---|---|---|---|
| `o_sack_rate` | -0.088 ± 0.041 | -2.2 | 4 | -4.3 |
| `o_short_yardage_conv` | -0.013 ± 0.007 | -1.9 | 5 | -0.6 |
| `d_turnover_rate` | -0.042 ± 0.025 | -1.7 | 4 | +2.7 |
| `o_early_down_success` | -0.014 ± 0.009 | -1.6 | 5 | +0.9 |
| `d_int_rate` | -0.051 ± 0.032 | -1.6 | 4 | +3.4 |
| `d_created_reception_rate` (partial seasons) | -0.044 ± 0.031 | -1.4 | 4 | +3.3 |
| `o_fourth_go_rate` | -0.009 ± 0.007 | -1.3 | 5 | +0.6 |
| `o_ngs_yac_over_expected` (partial seasons) | -0.037 ± 0.030 | -1.3 | 4 | +3.1 |
| `o_clean_epa` | -0.027 ± 0.021 | -1.2 | 4 | +2.2 |
| `d_turnover_epa` | -0.026 ± 0.021 | -1.2 | 4 | -2.2 |
| `d_pass_rate` | -0.009 ± 0.007 | -1.2 | 3 | -0.7 |
| `o_pressured_epa` | -0.037 ± 0.033 | -1.1 | 4 | -3.4 |
| `d_ngs_ryoe` (partial seasons) | -0.011 ± 0.011 | -0.9 | 3 | -1.1 |
| `o_ftn_pass_rushers` (partial seasons) | -0.004 ± 0.004 | -0.9 | 3 | -0.4 |

Read `o_` as the team's offence and `d_` as what its defence allowed. With this many candidates
about three reach |z| > 2 by luck, so a single row is a lead, not a finding: price it on the
engine replica first (the pass-success term is the worked example), then on the frozen ledger.

## 6. How a signal gets into the model

1. **Screen** — `screen_features.py`: does it add anything beyond today's inputs, in every season?
2. **Engine replica** — a week-by-week copy of the unit it would change (scratchpad
   `unit_weights.py` pattern): size the weight, check each season, check the current season.
3. **Wire it visibly** — its own component in `_raw_project`, its own row in the Matchup breakdown,
   stored in the ledger components.
4. **Keep grading it** — the frozen ledger re-prices the pieces every week (Model record page).
