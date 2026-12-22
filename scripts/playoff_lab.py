"""Playoff Lab: how does the Game Picks model do in January?

The rules were set before looking. The live model runs as it is, on playoff games
it was never fitted on, and something changes for the playoffs only if it lowers
squared error with a 95% range that excludes zero.

  1. The live code, 2019-2025: every playoff game predicted with that regular
     season plus the one before it, the QB who started, and the step-down penalty.
  2. Would counting the playoff games already played help the later rounds?
  3. The same structure on every playoff game since 2006, for the things 89 games
     can't settle: is home field still worth 2 points, are the margins the right size?

Local-only (not run in CI): python scripts/playoff_lab.py
Writes data/lab/playoff_lab.json. Part 3 reuses special_teams_lab.py's cache.
"""

import json
import os

import numpy as np
import polars as pl

import betting_scan as bs
import special_teams_lab as st
from factor_lab import LONG_SCHEDULES
from shared import load_cache

SEASONS = range(2019, bs.UPCOMING_SEASON)
BOOT = 10000
rng = np.random.default_rng(7)


def interval(values):
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(0, len(values), (BOOT, len(values)))].mean(axis=1)
    return [round(float(x), 2) for x in (values.mean(), *np.percentile(means, [2.5, 97.5]))]


def live_code():
    """Every 2019-2025 playoff game through betting_scan's own functions."""
    schedules, team_stats = load_cache("schedules"), load_cache("team_stats")
    q = bs.qb_quality(load_cache("player_stats_weekly"))
    _, primary = bs.qb_starts(schedules)
    regular = bs.team_game_efficiency(team_stats, schedules)
    playoffs = bs.team_game_efficiency(team_stats.filter(pl.col("season_type") == "POST").with_columns(pl.lit("REG").alias("season_type")), schedules)
    rows = []
    for season in SEASONS:
        s = bs.playoffs_as_weeks(schedules, season)
        games = schedules.filter((pl.col("season") == season) & (pl.col("game_type") != "REG")).drop_nulls(["result", "spread_line"])
        with_playoffs = pl.concat([regular, playoffs.filter(pl.col("season") == season)])
        for week in sorted(games["week"].unique().to_list()):
            slate = games.filter(pl.col("week") == week)
            starters = {r[f"{side}_team"]: r[f"{side}_qb_id"] for r in slate.iter_rows(named=True) for side in ("home", "away")}
            gaps = bs.qb_gaps_for_week(starters, season, primary, q)
            usual, past = bs.usual_qb_by_team(s, season, week), bs.starters_so_far(s, season, week)

            def penalty(team):
                qb, first = starters[team], usual.get(team)
                stepped_down = qb and first and qb != first and q(qb, season) < q(first, season)
                return bs.QB_OUT_PENALTY if stepped_down and bs.games_without(first, past.get(team, [])) < bs.QB_OUT_GAMES else 0.0

            plain, fuller = (bs.blend(bs.rating_inputs_asof(e, season, week), gaps) for e in (regular, with_playoffs))
            for r in slate.iter_rows(named=True):
                home, away, neutral = r["home_team"], r["away_team"], r["location"] == "Neutral"
                swing = penalty(away) - penalty(home)
                rows.append({
                    "season": season, "round": r["game_type"], "neutral": neutral, "result": r["result"], "spread": r["spread_line"], "swing": swing,
                    "model": round(bs.base_margin(plain, home, away, neutral) + swing, 1), "fuller": round(bs.base_margin(fuller, home, away, neutral) + swing, 1),
                })
    return rows


def record(right):
    return {"correct": int(sum(right)), "graded": len(right), "accuracy": round(sum(right) / len(right), 3)}


def summary(model, spread, result):
    picked = [(m > s) == (y > s) for m, s, y in zip(model, spread, result) if m != s and y != s]
    return {
        "games": len(result),
        "correlation": round(float(np.corrcoef(model, result)[0, 1]), 3), "market_correlation": round(float(np.corrcoef(spread, result)[0, 1]), 3),
        "avg_miss": round(float(np.abs(model - result).mean()), 1), "market_avg_miss": round(float(np.abs(spread - result).mean()), 1),
        "outright": record([(m > 0) == (y > 0) for m, y in zip(model, result) if m and y]),
        "favorite_outright": record([(s > 0) == (y > 0) for s, y in zip(spread, result) if s and y]),
        "ats": record(picked),
    }


def main():
    rows = live_code()
    col = lambda name, keep=lambda r: True: np.array([r[name] for r in rows if keep(r)], dtype=float)
    out = {"live_code": {"seasons": [SEASONS[0], SEASONS[-1]], **summary(col("model"), col("spread"), col("result"))}}
    later = lambda r: r["round"] != "WC"
    out["counting_playoff_games"] = {
        "games": int(len(col("model", later))),
        "squared_error_change": interval((col("fuller", later) - col("result", later)) ** 2 - (col("model", later) - col("result", later)) ** 2),
    }

    games = pl.read_parquet(LONG_SCHEDULES).filter(pl.col("result").is_not_null()).sort("season", "week", "game_id")
    X = st.game_rows(st.team_weeks(), games)
    used = games.filter((pl.col("season") >= st.FIRST) & pl.col("spread_line").is_not_null())
    X = X[(used["game_type"] != "REG").to_numpy()]
    model, home, result, spread = bs.MARGIN_SCALE * X[:, 0] + bs.PD_WEIGHT * X[:, 1] + bs.HOME_FIELD_ADJ * X[:, 2], X[:, 2] == 1, X[:, 4], X[:, 5]
    out["since_2006"] = summary(model, spread, result)
    out["home_teams_vs_model"] = interval((result - model)[home])  # points beyond what the model gives them
    out["home_teams_vs_spread"] = interval((result - spread)[home])
    pairs = np.column_stack([model, result])
    slopes = [np.polyfit(*pairs[rng.integers(0, len(pairs), len(pairs))].T, 1)[0] for _ in range(2000)]
    out["points_per_projected_point"] = [round(float(x), 2) for x in (np.polyfit(model, result, 1)[0], *np.percentile(slopes, [2.5, 97.5]))]

    with open(os.path.join(bs.BASE_DIR, "data", "lab", "playoff_lab.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))
    return rows


if __name__ == "__main__":
    main()
