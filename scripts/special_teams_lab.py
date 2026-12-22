"""Special Teams Lab: does special teams belong in the Game Picks rating?

The rule was set before looking: it goes in only if it improves out-of-sample
predictions over 2006-2026 with a 95% range that excludes zero, and points the
same way in both eras (2006-2018 had never been looked at for this).

Each team's special teams EPA per game is blended with last season's the way the
rating blends everything else, then added to the live model's structure: EPA gap,
point differential, home field. Weights are fit leave-one-season-out. The new-QB
shift is left out, since QB history doesn't go back that far. The second half
asks whether Vegas already prices it.

Result (December 2026): not added. Squared error moved -0.33 [-0.80, +0.14] over
5,320 games and it helped in 11 of 21 seasons. Vegas does lean slightly under it,
by 0.45 points per point of special teams [0.15, 0.75], in both eras, but the
better special teams side covered 51.0% of the time, short of the 52.4% break-even.

Local-only (not run in CI): python scripts/special_teams_lab.py
The first run downloads 22 seasons of play-by-play and keeps a small summary.
"""

import os

import numpy as np
import polars as pl

import betting_scan as bs
import factor_lab as fl
from shared import CACHE_DIR, TEAM_CODE_ALIASES

FIRST, LAST = 2006, bs.UPCOMING_SEASON
CACHE = os.path.join(CACHE_DIR, "special_teams_team_games.parquet")
RHO_ST, K_ST = 0.2, 8  # last season's share, and the games of this season that outweigh it
BOOT = 4000
rng = np.random.default_rng(3)
canon = lambda t: TEAM_CODE_ALIASES.get(t, t)


def summarize(pbp):
    """Per team-week: offensive and defensive EPA and plays, special teams EPA."""
    plays = pbp.filter((pl.col("season_type") == "REG") & pl.col("epa").is_not_null() & pl.col("posteam").is_not_null() & pl.col("defteam").is_not_null())
    scrimmage, special = plays.filter(pl.col("play_type").is_in(["pass", "run"])), plays.filter(pl.col("special") == 1)
    side = lambda df, by, name, sign=1: df.group_by("season", "week", pl.col(by).alias("team")).agg((sign * pl.col("epa").sum()).alias(name), pl.len().alias(f"{name}_n"))
    out = side(scrimmage, "posteam", "off")
    for other in (side(scrimmage, "defteam", "def"), side(special, "posteam", "st_for"), side(special, "defteam", "st_against", -1)):
        out = out.join(other, on=["season", "week", "team"], how="left")
    return out.with_columns((pl.col("st_for").fill_null(0) + pl.col("st_against").fill_null(0)).alias("st")).select("season", "week", "team", "off", "off_n", "def", "def_n", "st")


def team_weeks():
    if not os.path.exists(CACHE):
        import nflreadpy as nfl
        pl.concat([summarize(nfl.load_pbp(seasons=[s])) for s in range(FIRST - 1, LAST + 1)], how="vertical_relaxed").write_parquet(CACHE)
    table = {}
    for r in pl.read_parquet(CACHE).iter_rows(named=True):
        table.setdefault((r["season"], canon(r["team"])), {})[r["week"]] = r
    return table


def game_rows(table, games):
    """One row per game: EPA gap, differential gap, home, special teams gap."""
    for r in games.iter_rows(named=True):
        for team, margin in ((r["home_team"], r["result"]), (r["away_team"], -r["result"])):
            week = table.get((r["season"], canon(team)), {}).get(r["week"])
            if week:
                week["pd"] = float(margin)
    league = {}

    def average(season, week, key):
        if (season, week, key) not in league:
            rows = [x for (s, _), weeks in table.items() if s == season for w, x in weeks.items() if w < week]
            league[season, week, key] = sum(x[key] for x in rows) / max(sum(x[f"{key}_n"] for x in rows), 1)
        return league[season, week, key]

    def rating(season, week, team):
        now = [x for w, x in table.get((season, team), {}).items() if w < week]
        last = list(table.get((season - 1, team), {}).values())
        out = {}
        for key, rho in (("off", bs.RHO_OFF), ("def", bs.RHO_DEF)):
            rate = lambda rows, s, w: sum(x[key] for x in rows) / sum(x[f"{key}_n"] for x in rows) - average(s, w, key) if rows else 0.0
            share = (n := sum(x[f"{key}_n"] for x in now)) / (n + bs.K_PLAYS)
            out[key] = share * rate(now, season, week) + (1 - share) * rho * rate(last, season - 1, 99)
        for key, rho, k in (("pd", bs.RHO_PD, bs.K_GAMES), ("st", RHO_ST, K_ST)):
            mean = lambda rows: float(np.mean([x[key] for x in rows if key in x] or [0.0]))
            share = len(now) / (len(now) + k)
            out[key] = share * mean(now) + (1 - share) * rho * mean(last)
        return out

    rows = []
    for r in games.filter((pl.col("season") >= FIRST) & pl.col("spread_line").is_not_null()).iter_rows(named=True):
        h, a = (rating(r["season"], r["week"], canon(r[f"{side}_team"])) for side in ("home", "away"))
        rows.append((h["off"] - a["off"] + a["def"] - h["def"], h["pd"] - a["pd"], r["location"] != "Neutral", h["st"] - a["st"], r["result"], r["spread_line"], r["season"]))
    return np.array(rows, dtype=float)


def leave_one_season_out(X, y, season):
    pred = np.zeros(len(y))
    for s in np.unique(season):
        train = season != s
        pred[~train] = X[~train] @ np.linalg.lstsq(X[train], y[train], rcond=None)[0]
    return pred


def interval(draws):
    return "[{:+.2f}, {:+.2f}]".format(*np.percentile(draws, [2.5, 97.5]))


def main():
    games = fl.long_schedules().filter((pl.col("game_type") == "REG") & pl.col("result").is_not_null()).sort("season", "week", "game_id")
    R = game_rows(team_weeks(), games)
    y, spread, season, st = R[:, 4], R[:, 5], R[:, 6], R[:, 3]
    without, with_st = leave_one_season_out(R[:, :3], y, season), leave_one_season_out(R[:, :4], y, season)
    change = (with_st - y) ** 2 - (without - y) ** 2
    miss = y - spread
    for name, m in ((f"{FIRST}-2018", season <= 2018), (f"2019-{LAST}", season >= 2019), ("all", season > 0)):
        c, x, e = change[m], st[m], miss[m] - miss[m].mean()
        picks = [rng.integers(0, m.sum(), m.sum()) for _ in range(BOOT)]
        covered = ((x > 0) == (miss[m] > 0))[miss[m] != 0]
        print(f"{name} ({m.sum()} games)\n  in the rating: squared error {c.mean():+.2f} {interval([c[i].mean() for i in picks])}"
              f"\n  against Vegas: {x @ e / (x @ x):+.2f} points past the spread per point {interval([x[i] @ e[i] / (x[i] @ x[i]) for i in picks])}, better side covered {covered.mean():.1%}")
    seasons = np.unique(season)
    print(f"helped in {sum(change[season == s].mean() < 0 for s in seasons)} of {len(seasons)} seasons")


if __name__ == "__main__":
    main()
