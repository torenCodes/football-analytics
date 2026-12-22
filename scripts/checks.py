"""Checks that run before anything is published.

Each scan workflow runs this between the scan and the commit. A failed check
fails the run, so nothing is committed, GitHub emails about it, and the site
keeps its last good data. football-checks.yml runs all of them on every push.

Most of these are here because they'd have caught a real bug in 2026: the
defense sign flip (Weeks 1-2), games and teams dropping out of frozen weeks
(Weeks 3-15), last week's FantasyPros ranks under this week's heading, and
traded players listed twice.

  python scripts/checks.py               everything
  python scripts/checks.py code picks    just those groups (code, picks, fantasy, site)
"""

import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import polars as pl

import betting_scan as bs
import fantasy_scan as fs
from fp_ranks import covers_week
from shared import CACHE_DIR, load_cache

SEASON = bs.UPCOMING_SEASON
PAGES = ("index.html", "fantasy.html", "betting.html", "data.html")
problems = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'}  {what}")
    if not ok:
        problems.append(what)


def read(*parts):
    with open(os.path.join(bs.BASE_DIR, *parts), encoding="utf-8") as f:
        return json.load(f)


def published(path):
    """The version of a file that's live now, or None if it's new."""
    rel = os.path.relpath(path, bs.BASE_DIR).replace(os.sep, "/")
    got = subprocess.run(["git", "-C", bs.BASE_DIR, "show", f"HEAD:{rel}"], capture_output=True, text=True, encoding="utf-8")
    return json.loads(got.stdout) if got.returncode == 0 else None


def season_games():
    """This season's games, playoffs included."""
    if os.path.exists(os.path.join(CACHE_DIR, "schedules.parquet")):
        schedules = load_cache("schedules")
    else:
        import nflreadpy as nfl
        schedules = nfl.load_schedules(seasons=[SEASON])
    return schedules.filter(pl.col("season") == SEASON)


def scan_day(data):
    """The UTC date the scan ran, which decides what it had locked. Today's date
    would raise a false alarm when a scan runs just before midnight."""
    return data["meta"]["generated_at"][:10]


def teams_in(games):
    return set(games["home_team"].to_list()) | set(games["away_team"].to_list())


def sentences(text):
    return len(re.split(r"(?<!vs\.)(?<=[.!?])\s+(?=[A-Z])", text))


def check_code():
    """The rules themselves, on made-up teams."""
    even = {"cur_off": 0.0, "cur_off_plays": 500, "cur_def": 0.0, "cur_def_plays": 500, "prior_off": 0.0, "prior_def": 0.0, "cur_pd": 0.0, "cur_games": 8, "prior_pd": 0.0}
    home_by = lambda **change: bs.base_margin(bs.blend({"HOME": {**even, **change}, "AWAY": even}), "HOME", "AWAY", True)
    check(home_by() == 0, "two identical teams on a neutral field are even")
    check(home_by(cur_off=0.1) > 0, "a better offense helps its own team")
    check(home_by(cur_def=-0.1) > 0, "a better defense (fewer points allowed) helps its own team")
    check(home_by(cur_pd=5.0) > 0, "a better point differential helps its own team")
    check(bs.ats_pick(5.0, 3.0) == "home" and bs.ats_pick(1.0, 3.0) == "away" and bs.ats_pick(3.0, 3.0) is None, "the pick is the side of the spread the model's margin lands on")

    row = lambda team, score: {"player_id": team, "team": team, "start_score": score, "market_rank": None}
    kept = {x["team"]: x["start_score"] for x in fs.merge_frozen_rows([row("A", 1), row("B", 1)], [row("B", 2)], {"A"})}
    check(kept == {"A": 1, "B": 2}, "a team that has played keeps its frozen ranking; the rest update")
    check(covers_week([("JAC", "KC")], {"JAX": "KC"}) and not covers_week([("JAC", "KC")], {"JAX": "BUF"}), "FantasyPros ranks for another week aren't taken for this week's")


def check_picks():
    games, board = season_games(), read("data", "betting", "game_board.json")
    today = scan_day(board)
    cards = board.get("games") or []
    left = games.filter(pl.col("home_score").is_null())
    if cards:
        due = set(left.filter(pl.col("week") == board["week"])["game_id"].to_list())
        check(due <= {g["game_id"] for g in cards}, f"every unplayed Week {board['week']} game is on the board")
        rounds = set(games.filter(pl.col("week") == board["week"])["game_type"].to_list())
        check({bs.PLAYOFF_ROUNDS.get(x) for x in rounds} == {board.get("round")}, f"the board is labeled {board.get('round') or 'regular season'}")
    else:
        check(left.filter(pl.col("gameday") > today).is_empty(), "the board is only empty when no games are scheduled")
    check(all(g["model_margin_home"] is not None for g in cards), "every game has a projection")
    check(all(sentences(g["storyline"]) <= 3 for g in cards), "no write-up runs past three sentences")

    for path in sorted(glob.glob(os.path.join(bs.ARCHIVE_DIR, f"{SEASON}-w*.json"))):
        now = read(path)
        week, by_id = now["week"], {g["game_id"]: g for g in now["games"]}
        locked = set(games.filter((pl.col("week") == week) & (pl.col("gameday") <= today))["game_id"].to_list())
        gone = locked - set(by_id)
        changed = [g["game_id"] for g in (published(path) or {}).get("games", []) if g["game_id"] in locked & set(by_id)
                   and any(g[k] != by_id[g["game_id"]][k] for k in ("model_margin_home", "our_pick", "market"))]
        if gone or changed or week == board.get("week"):
            check(not gone, f"Week {week}: no locked game has dropped out {sorted(gone) or ''}")
            check(not changed, f"Week {week}: no locked pick has changed {changed or ''}")
        if week == board.get("week"):
            pairs = [(g["model_margin_home"], g["market"]["spread_home"]) for g in now["games"] if g["model_margin_home"] is not None and (g.get("market") or {}).get("spread_home") is not None]
            if len(pairs) >= 8:
                model, vegas = np.array(pairs, dtype=float).T
                corr, gap = np.corrcoef(model, vegas)[0, 1], np.abs(model - vegas).max()
                # Both at once is what the sign flip looked like (0.3 and 24 points). Healthy weeks have
                # run 0.67 to 0.93 and under 9, but one alone could happen, say when starters rest in Week 18.
                check(corr >= 0.5 or gap <= 15, f"the model roughly agrees with Vegas (correlation {corr:.2f}, biggest gap {gap:.1f})")
            elif pairs:  # a playoff round is too few games for a correlation
                gap = max(abs(m - v) for m, v in pairs)
                check(gap <= 15, f"the model roughly agrees with Vegas (biggest gap {gap:.1f})")

    record = read("data", "betting", "accountability.json")
    for name, part in (("season", record), ("playoff", record.get("playoffs"))):
        if part:
            check(sum(w["ats"]["graded"] for w in part["weeks"]) == part["ats"]["graded"], f"the {name} record is the sum of its weeks")
            check(all(bool(w.get("round")) == (name == "playoff") for w in part["weeks"]), f"the {name} record holds only {name} games")


def check_fantasy():
    games, rankings = season_games().filter(pl.col("game_type") == "REG"), read("data", "fantasy", "weekly_rankings.json")
    today = scan_day(rankings)
    if not rankings.get("available"):
        check(games.filter(pl.col("home_score").is_null()).is_empty(), "weekly rankings are only missing once the regular season is over")
        check(read("data", "fantasy", "perfect_team.json")["ppr"]["season"] == SEASON, "the season wrap-up covers this season")
        return
    week, rows = rankings["ppr"]["week"], rankings["ppr"]["rankings_by_position"]
    opponents = {r["home_team"]: r["away_team"] for r in games.filter(pl.col("week") == week).iter_rows(named=True)}
    opponents.update({away: home for home, away in opponents.items()})
    check(all(len(rows[pos]) >= 10 for pos in fs.ROSTER_POS), "every position has at least ten players ranked")
    check(all(opponents.get(x["team"]) == x["opponent"] for v in rows.values() for x in v), f"every opponent matches the Week {week} schedule")
    ranked = sum(x["market_rank"] is not None for v in rows.values() for x in v)
    check(ranked > 0 if rankings.get("fp_ranks_ready") else ranked == 0, f"FP Rank is {'filled in' if rankings.get('fp_ranks_ready') else 'blank until the new ranks are out'}")

    for path in sorted(glob.glob(os.path.join(fs.ARCHIVE_DIR, f"{SEASON}-w*-weekly-rankings.json"))):
        now = read(path)
        if now["week"] < 9:  # before Week 9 only the published top of each list was kept
            continue
        flat = {(x["player_id"], pos): x for pos, v in now["rankings"]["ppr"].items() for x in v}
        locked = teams_in(games.filter((pl.col("week") == now["week"]) & (pl.col("gameday") <= today)))
        gone = locked - {x["team"] for x in flat.values()}
        before = {(x["player_id"], pos): x for pos, v in ((published(path) or {}).get("rankings", {}).get("ppr") or {}).items() for x in v if x["team"] in locked}
        changed = [x["name"] for k, x in before.items() if k not in flat or flat[k]["start_score"] != x["start_score"]]
        if gone or changed or now["week"] == week:
            check(not gone, f"Week {now['week']}: no locked team has dropped out {sorted(gone) or ''}")
            check(not changed, f"Week {now['week']}: no locked Start Score has changed {changed[:5] or ''}")

    board = read("data", "fantasy", "draft_board.json")
    twice = sorted({x["name"] for fmt in ("ppr", "standard") for v in board[fmt]["rankings_by_position"].values() for x in v
                    if [y["player_id"] for y in v].count(x["player_id"]) > 1})
    check(not twice, f"nobody is on the Draft Board twice {twice or ''}")

    waiver = read("data", "fantasy", "waiver_wire.json")
    if waiver.get("available"):
        ids = [x["player_id"] for v in waiver["by_position"]["ppr"].values() for x in v]
        check(len(ids) == len(set(ids)), "nobody is on the waiver list twice")


def check_site():
    html = {}
    for page in PAGES:
        with open(os.path.join(bs.BASE_DIR, page), encoding="utf-8") as f:
            html[page] = f.read()
    ids = {page: set(re.findall(r'\bid="([^"]+)"', text)) for page, text in html.items()}
    broken = [f"{page} -> {link}" for page, text in html.items() for link in re.findall(r'href="([^"]*#[^"]+)"', text)
              if not link.startswith("http") and link.split("#")[1] not in ids.get(link.split("#")[0] or page, set())]
    check(not broken, f"every in-site link lands somewhere {broken or ''}")
    check(all(f'property="og:{tag}"' in text for text in html.values() for tag in ("title", "description", "image", "url")), "every page has a title, description and image for sharing")
    check(os.path.exists(os.path.join(bs.BASE_DIR, "images", "share.png")), "the share image exists")


GROUPS = {"code": check_code, "picks": check_picks, "fantasy": check_fantasy, "site": check_site}

if __name__ == "__main__":
    for name in sys.argv[1:] or GROUPS:
        print(name)
        GROUPS[name]()
    if problems:
        sys.exit(f"\n{len(problems)} check(s) failed, so nothing should be published:\n  - " + "\n  - ".join(problems))
    print("\nAll checks passed.")
