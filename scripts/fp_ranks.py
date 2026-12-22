"""Is FantasyPros' weekly feed on this week yet -- and if so, get it on the site.

The feed keeps last week's rankings until the new ones are out, then switches
every position at once. In Weeks 9-15 of 2026 that landed anywhere from Tuesday
4am to Wednesday 7:30am ET, and GitHub starts scheduled scans hours late, so a
scan can easily run too early and leave the FP Rank column blank.

Run as a script (football-rank-check.yml), this checks every CHECK_EVERY
until the ranks are out, then starts both scans and stays until the site has
them. It exits at once when the site already does. Standard library only, so
the workflow has nothing to install; shared.py uses covers_week for the scans.
"""

import csv
import io
import json
import subprocess
import sys
import time
import urllib.request

FEED = "https://github.com/dynastyprocess/data/raw/master/files/fp_latest_weekly.csv"  # what nflreadpy loads
RANKINGS = "data/fantasy/weekly_rankings.json"
SCANS = ("football-fantasy-scan.yml", "football-betting-scan.yml")
TEAM_CODES = {"JAC": "JAX", "LAR": "LA"}  # FantasyPros' codes that differ from nflverse's

CHECK_EVERY = 10 * 60
WAIT_FOR_SCAN = 30 * 60  # before starting the scans again, if the site still has no ranks
MAX_WAIT = 5 * 60 * 60   # the next scheduled check takes over from here


def covers_week(feed, opponents):
    """Whether the feed's rankings are for this week. feed: (team, opponent)
    per ranked player; opponents: {team: opponent} this week. Judged on the
    whole feed, since a few players have no opponent listed."""
    listed = [(TEAM_CODES.get(t, t), TEAM_CODES.get(o, o)) for t, o in feed if t and o and o != "NA"]
    return bool(listed) and sum(opponents.get(t) == o for t, o in listed) / len(listed) > 0.5


def load_feed():
    with urllib.request.urlopen(FEED, timeout=60) as r:
        rows = csv.DictReader(io.StringIO(r.read().decode("utf-8")))
        return [(x["team"], x["player_opponent_id"]) for x in rows if x["page_pos"] in ("QB", "RB", "WR", "TE", "K", "DST")]


def site_rankings():
    subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", "main"], check=True)
    return json.loads(subprocess.run(["git", "show", f"FETCH_HEAD:{RANKINGS}"], capture_output=True, text=True, encoding="utf-8", check=True).stdout)


def main():
    start, scans_started = time.monotonic(), None
    while True:
        try:
            site = site_rankings()
            if not site.get("available"):
                return print("No weekly rankings on the site right now. Nothing to do.")
            week = site["ppr"]["week"]
            if site.get("fp_ranks_ready"):
                return print(f"The site has FantasyPros' Week {week} ranks. Done.")
            opponents = {x["team"]: x["opponent"] for rows in site["ppr"]["rankings_by_position"].values() for x in rows}
            if not covers_week(load_feed(), opponents):
                print(f"{time.strftime('%a %H:%M')} UTC: Week {week} ranks aren't out yet.", flush=True)
            elif scans_started is None or time.monotonic() - scans_started > WAIT_FOR_SCAN:
                print(f"{time.strftime('%a %H:%M')} UTC: Week {week} ranks are out. Starting both scans.", flush=True)
                for scan in SCANS:
                    subprocess.run(["gh", "workflow", "run", scan, "--ref", "main"], check=True)
                scans_started = time.monotonic()
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as e:
            print(f"Check failed ({e!r}). Trying again.", flush=True)
        if time.monotonic() - start + CHECK_EVERY > MAX_WAIT:
            break
        time.sleep(CHECK_EVERY)
    if scans_started is not None:
        sys.exit("The ranks are out, but the site still doesn't have them. Check the scan runs.")
    print("Still not out. The next scheduled check takes over.")


if __name__ == "__main__":
    main()
