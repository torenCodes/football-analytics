"""One-time repair: put the missing teams back into 2026's frozen Weekly Rankings.

From Week 9 through Week 15, archive_weekly_rankings was handed only the week's
unplayed games, so a team's frozen rows were dropped once its game was final:
Thursday's teams on the Friday scans, everyone but Monday's on a Monday scan.
Weeks 13 and 15 were down to 2 teams, and the report card graded those.

Git still has them. This takes each missing team's rows from the last version
committed before its kickoff -- pre-kickoff numbers only, so nothing here is
hindsight -- and adds them back. Rows still in the file are left alone, and a
player who changed teams mid-week keeps the one he has. Week 9's
Thursday game was played before the first archive was committed, so those two
teams come from the published weekly_rankings.json instead. Idempotent.

Local-only: python scripts/restore_weekly_rankings.py
"""

import json
import os
import subprocess
from datetime import datetime, timedelta, timezone

import polars as pl

import fantasy_scan as fs
from shared import load_cache

FIRST_WEEK, LAST_WEEK = 9, 15
FORMATS = ("ppr", "standard")


def git(*args):
    return subprocess.run(["git", "-C", fs.BASE_DIR, *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def versions(rel):
    """Every committed version of a file, newest first: [(commit, time, contents)]."""
    out = []
    for line in git("log", "--format=%H %cI", "--", rel).strip().split("\n"):
        commit, when = line.split()
        out.append((commit, datetime.fromisoformat(when), json.loads(git("show", f"{commit}:{rel}"))))
    return out


def kickoff_utc(gameday, gametime):
    """nflverse times are US Eastern, and every week repaired here is after Nov 1 (EST)."""
    return datetime.fromisoformat(f"{gameday}T{gametime}").replace(tzinfo=timezone.utc) + timedelta(hours=5)


def team_rows(rankings, team):
    return {fmt: {pos: [{k: x.get(k) for k in fs.WEEKLY_ARCHIVE_FIELDS} for x in rankings[fmt].get(pos, []) if x["team"] == team]
                  for pos in fs.ROSTER_POS} for fmt in FORMATS}


def main():
    schedules = load_cache("schedules").filter((pl.col("season") == fs.UPCOMING_SEASON) & (pl.col("game_type") == "REG"))
    published = None
    for week in range(FIRST_WEEK, LAST_WEEK + 1):
        path = fs.weekly_archive_path(fs.UPCOMING_SEASON, week)
        with open(path, encoding="utf-8") as f:
            archive = json.load(f)
        have = {x["team"] for rows in archive["rankings"]["ppr"].values() for x in rows}
        kickoffs = {r[f"{side}_team"]: kickoff_utc(r["gameday"], r["gametime"])
                    for r in schedules.filter(pl.col("week") == week).iter_rows(named=True) for side in ("home", "away")}
        missing = sorted(set(kickoffs) - have)
        if not missing:
            print(f"Week {week}: all {len(kickoffs)} teams present")
            continue
        history = [(c, t, v["rankings"]) for c, t, v in versions(os.path.relpath(path, fs.BASE_DIR).replace(os.sep, "/"))]
        restored = archive.setdefault("restored_from", {})
        for team in missing:
            found = next(((c, team_rows(r, team)) for c, t, r in history if t < kickoffs[team] and any(team_rows(r, team)["ppr"].values())), None)
            if found is None:
                if published is None:
                    published = [(c, t, v) for c, t, v in versions("data/fantasy/weekly_rankings.json") if v.get("available")]
                found = next(((c, team_rows({fmt: v[fmt]["rankings_by_position"] for fmt in FORMATS}, team)) for c, t, v in published
                              if t < kickoffs[team] and v["ppr"]["week"] == week), None)
            if found is None or not any(found[1]["ppr"].values()):
                print(f"  Week {week} {team}: no pre-kickoff version in git")
                continue
            commit, rows = found
            restored[team] = commit[:8]
            for fmt in FORMATS:
                for pos in fs.ROSTER_POS:
                    there = {x["player_id"] for x in archive["rankings"][fmt][pos]}
                    archive["rankings"][fmt][pos] += [x for x in rows[fmt][pos] if x["player_id"] not in there]
        with open(path, "w") as f:
            json.dump(archive, f, indent=1)
        print(f"Week {week}: had {len(have)} of {len(kickoffs)} teams, restored {len(restored)}")


if __name__ == "__main__":
    main()
