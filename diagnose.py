"""
diagnose.py — where the model's error comes from, read off a replay
====================================================================
Reads data/processed/replay_<season>.parquet (python replay_season.py: today's model on each
past week's as-of inputs — one row per game, the margin, its components, the closing line, the
result) and answers, in order:

  A. how good is the number?            MAE vs the result and vs the closing line, bias, spread
  B. is our disagreement information?   (result − line) on (model − line); the best blend of
                                        model and line; the cover record by size of edge
  C. which pieces earn their place?     each component removed in turn (paired MAE change vs the
                                        result and vs the line) and its fitted weight in a joint
                                        regression of the result on all pieces (1.0 = sized right,
                                        0 = noise, negative = points the wrong way)
  D. who do we keep getting wrong?      mean miss per team, from that team's side
  E. where?                             big favourites, home / away, early / late weeks

    python diagnose.py                    # the current season's replay
    python diagnose.py --season 2026 --min-week 6

Everything is home-positive: pred_margin, components, spread_line (nflverse: positive = home
favoured) and actual = home − away. A replay of one season is ~140 games: a component needs to
be wrong by a lot to show at that size, so C is a list of suspects to test on the five-season
harness, not a verdict. Standard errors are printed for that reason; read them.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).parent / "data" / "processed"


def _se(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def _ols(X, y):
    X = np.column_stack([np.ones(len(y))] + list(X))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    cov = res.var(ddof=X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov))


def _ats(d: pd.DataFrame, pred="pred_margin") -> str:
    edge = d[pred] - d["spread_line"]
    res = d["actual"] - d["spread_line"]
    win = int(((edge * res) > 0).sum()); loss = int(((edge * res) < 0).sum())
    return f"{win}-{loss}" + (f" ({win / (win + loss):.0%})" if win + loss else "")


def main():
    ap = argparse.ArgumentParser(description="Diagnose the model from a season replay")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--min-week", type=int, default=0)
    a = ap.parse_args()
    d = pd.read_parquet(PROC / f"replay_{a.season}.parquet")
    d = d[d["actual"].notna() & d["spread_line"].notna() & d["pred_margin"].notna() & (d["week"] >= a.min_week)].reset_index(drop=True)
    comps = [c for c in d.columns if c.startswith("c_") and d[c].abs().sum() > 0]
    y, p, l = d["actual"].values, d["pred_margin"].values, d["spread_line"].values
    print(f"{len(d)} games, weeks {int(d.week.min())}-{int(d.week.max())} of {a.season}"
          f"  (components sum to the margin within {np.abs(d[comps].sum(axis=1) - p).max():.2f})")

    print("\nA. THE NUMBER")
    print(f"   MAE vs the result: model {np.abs(y - p).mean():.2f}   closing line {np.abs(y - l).mean():.2f}"
          f"   (model − line, paired: {(np.abs(y - p) - np.abs(y - l)).mean():+.2f} ± {_se(np.abs(y - p) - np.abs(y - l)):.2f})")
    print(f"   model vs the line: mean distance {np.abs(p - l).mean():.2f}, correlation {np.corrcoef(p, l)[0, 1]:.2f}, "
          f"spread of margins model {p.std():.1f} / line {l.std():.1f}")
    print(f"   bias, result − model (home side): {(y - p).mean():+.2f} ± {_se(y - p):.2f};   model − line: {(p - l).mean():+.2f} ± {_se(p - l):.2f}")
    b, se = _ols([p], y)
    print(f"   result on model: slope {b[1]:.2f} ± {se[1]:.2f} (1.00 = the gaps are the right size)")

    print("\nB. IS OUR DISAGREEMENT WITH THE LINE INFORMATION?")
    b, se = _ols([p - l], y - l)
    print(f"   (result − line) on (model − line): slope {b[1]:+.2f} ± {se[1]:.2f}   (0 = noise, 1 = fully right)")
    grid = np.linspace(0, 1, 11)
    mae = [np.abs(y - (l + g * (p - l))).mean() for g in grid]
    print("   MAE of line + w × (model − line):  " + "  ".join(f"w={g:.1f}: {m:.2f}" for g, m in zip(grid[::2], mae[::2])) + f"   best w = {grid[int(np.argmin(mae))]:.1f}")
    edge = np.abs(p - l)
    print(f"   cover record following the model: all {_ats(d)}; edge under 1.5 {_ats(d[edge < 1.5])}; 1.5 to 3 {_ats(d[(edge >= 1.5) & (edge < 3)])}; 3 or more {_ats(d[edge >= 3])}")
    side = np.where(p - l > 0, "home", "away"); fav = np.where((p - l) * l > 0, "favourite", "underdog")
    print(f"   by side picked: home {_ats(d[side == 'home'])}, away {_ats(d[side == 'away'])}; favourite {_ats(d[fav == 'favourite'])}, underdog {_ats(d[fav == 'underdog'])}")

    print("\nC. WHICH PIECES EARN THEIR PLACE  (removed one at a time; negative = the model is BETTER without it)")
    bj, sej = _ols([d[c].values for c in comps], y)
    rows = []
    for i, c in enumerate(comps):
        v = d[c].values
        q = p - v
        dr = np.abs(y - q) - np.abs(y - p)             # > 0: removing it hurts (it helps)
        dl = np.abs(l - q) - np.abs(l - p)
        rows.append((c[2:], np.abs(v).mean(), dr.mean(), _se(dr), dl.mean(), _se(dl), bj[i + 1], sej[i + 1], _ats(d.assign(q=q), "q")))
    print(f"   {'piece':10} {'avg size':>8}  {'helps vs result':>18}  {'helps vs line':>16}  {'fitted weight':>15}  cover record without it")
    for r in sorted(rows, key=lambda r: r[2]):
        print(f"   {r[0]:10} {r[1]:>8.2f}  {r[2]:>+8.3f} ± {r[3]:.3f}  {r[4]:>+7.3f} ± {r[5]:.3f}  {r[6]:>+7.2f} ± {r[7]:.2f}  {r[8]}")
    print(f"   all pieces in: {_ats(d)}")

    print("\nD. WHO DO WE KEEP GETTING WRONG  (result − model from the team's side; positive = we under-rate them)")
    t = pd.concat([pd.DataFrame({"team": d["home"], "miss": y - p, "vs_line": y - l}),
                   pd.DataFrame({"team": d["away"], "miss": -(y - p), "vs_line": -(y - l)})])
    g = t.groupby("team").agg(n=("miss", "size"), miss=("miss", "mean"), se=("miss", _se), vs_line=("vs_line", "mean"))
    g["t"] = g["miss"] / g["se"]
    g = g.sort_values("miss")
    f = lambda x: "   ".join(f"{k} {r.miss:+.1f} (line {r.vs_line:+.1f})" for k, r in x.iterrows())
    print("   over-rated:  " + f(g.head(6)))
    print("   under-rated: " + f(g.tail(6).iloc[::-1]))
    print(f"   spread of team misses {g['miss'].std():.1f} pts where chance alone gives about {np.sqrt(np.mean(g['se'] ** 2)):.1f};"
          f" the line's own {g['vs_line'].std():.1f}")

    print("\nE. WHERE")
    for lab, m in (("line 7 or more", np.abs(l) >= 7), ("line under 3", np.abs(l) < 3),
                   ("weeks up to 5", d.week.values <= 5), ("weeks 6 on", d.week.values >= 6)):
        x = d[m]
        if len(x) >= 8:
            yy, pp, ll = x["actual"].values, x["pred_margin"].values, x["spread_line"].values
            print(f"   {lab:15} n={len(x):3d}  MAE model {np.abs(yy - pp).mean():.2f} / line {np.abs(yy - ll).mean():.2f}   cover {_ats(x)}"
                  f"   favourite's margin: result {np.mean(yy * np.sign(ll)):+.1f}, model {np.mean(pp * np.sign(ll)):+.1f}, line {np.mean(np.abs(ll)):+.1f}")


if __name__ == "__main__":
    main()
