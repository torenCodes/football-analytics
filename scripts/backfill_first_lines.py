"""One-time: fill data/betting/first_lines.json from git history.

betting_scan.py saves each game's first line from Week 16 of 2026 on. Every
earlier board is still in git, so this reads them oldest first and keeps the
first line each game had, with the model's margin at that moment. Weeks 1-2 are
left out: those margins came from the defense sign bug. Never overwrites a line
that's already saved.

Local-only: python scripts/backfill_first_lines.py
"""

import json
import subprocess

import betting_scan as bs

BOARD = "data/betting/game_board.json"
SKIP = {week for _, week in bs.SIGN_BUG_WEEKS}


def git(*args):
    return subprocess.run(["git", "-C", bs.BASE_DIR, *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def main():
    lines, found = bs.load_first_lines(), {}
    for entry in git("log", "--reverse", "--format=%H %cI", "--", BOARD).strip().split("\n"):
        commit, when = entry.split()
        board = json.loads(git("show", f"{commit}:{BOARD}"))
        for g in board.get("games") or []:
            spread, margin = (g.get("market") or {}).get("spread_home"), g.get("model_margin_home")
            if spread is None or margin is None or g["week"] in SKIP or g["gameday"] <= when[:10]:
                continue
            found.setdefault(g["game_id"], {"spread_home": spread, "model_margin_home": margin, "saved_at": when})
    with open(bs.FIRST_LINES, "w") as f:
        json.dump(bs.json_safe({**found, **lines}), f, indent=1)
    print(f"{len(found)} games found in git, {len(lines)} already saved")


if __name__ == "__main__":
    main()
