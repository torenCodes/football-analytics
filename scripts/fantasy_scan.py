"""Fantasy dashboard scan: "Perfect Team" retrospective, 2026 Draft Board,
and 2026 Dream Team (realistic snake-draft simulation).

Reads from data_cache/ (populated by ingest_historical.py) and writes
data/fantasy/perfect_team.json, draft_board.json, and dream_team.json. All
three score every player under BOTH PPR and Standard rules -- the frontend
toggles between the two client-side from one fetch.

Covers QB/RB/WR/TE (individual players), K (individual players, distance-
tiered scoring), and DST (team defense/special teams, scored from team-level
defensive stats + points allowed -- there's no individual "player" for a
team defense, so it's identified as "<TEAM>_DST").

Run standalone, re-run anytime (weekly via GitHub Actions once the season
is live) to refresh.
"""

import glob
import json
import os
from datetime import datetime, timezone

import polars as pl

from shared import (
    DEFENSIVE_LINE_POS,
    REF_DIR,
    build_coach_continuity,
    build_current_team_lookup,
    build_oline_continuity,
    fantasypros_top_qbs,
    json_safe,
    kickoff_utc,
    live_qb_starters,
    load_cache,
    load_fantasypros_week,
    ordinal,
    qb_conflict_text,
    qb_source_conflicts,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "data", "fantasy")
ARCHIVE_DIR = os.path.join(OUT_DIR, "archive")

RETRO_SEASON = 2025  # most recently completed season -> "Perfect Team" + draft baseline
UPCOMING_SEASON = 2026
ROSTER_POS = ["QB", "RB", "WR", "TE", "K", "DST"]
SKILL_POS = ["QB", "RB", "WR", "TE"]  # positions where O-line continuity is a meaningful adjustment
RECENCY_WEIGHT = 0.5  # blend weight given to last-6-games PPG vs full-season PPG in the draft baseline
CONTINUITY_ADJ_WEIGHT = 1.5  # points added/removed per 1.0 of (continuity_pct - 0.6)
SAME_HC_BONUS, NEW_HC_PENALTY = 0.2, -0.5
SAME_COORDINATOR_BONUS, NEW_COORDINATOR_PENALTY = 0.2, -0.5  # same weight as HC -- the OC/DC is who actually calls the scheme a player has to relearn
MIN_GAMES_FOR_DRAFT_BOARD = 4  # a 1-2 game PPG sample isn't a signal -- exclude rather than rank on noise
MIN_GAMES_FOR_WEEKLY_RANKINGS = 1  # deliberately looser than the Draft Board's 4 -- this needs to be
# useful starting Week 2, not Week 5; games_this_season is shown alongside the score so a thin sample
# is visibly a thin sample rather than silently blended away
MATCHUP_POS = SKILL_POS + ["K"]  # positions the defense-vs-position matchup signal is computed for --
# DST is excluded (see build_dst_weekly's opponent_team comment); its matchup is the opponent's Vegas total
MIN_GAMES_FOR_DEFENSE_SAMPLE = 3  # below this, fall back to the defense's full-prior-season number --
# a hard switch chosen by judgment, not fitted (betting_scan.py's game model now blends prior and
# current season gradually by plays played; a 3-game points-allowed-to-position total is a small,
# high-variance sample either way -- an acceptable, explicitly-flagged judgment call)
TYPICAL_TEAM_TOTAL = 22.5  # the league's usual Vegas implied points -- team_total is measured from here
# The Start Score is a fitted projection: every input's weight comes from scripts/fantasy_lab.py
# (least squares per position on 2021-2025 player-weeks, reference/start_score_weights.json). Tested and
# left out, because they added nothing on held-out seasons: facing a former team or coach, and a
# receiver's QB being out. Those were hand-set nudges through Week 8 of 2026.
MIN_GAMES_FOR_WAIVER_WIRE = 1  # a single monster game is often exactly what should trigger a waiver
# pickup in the first place -- requiring 2+ games would leave this section completely empty for the
# first two weeks of the season, missing the exact window a hot pickup is most available. games is
# still shown alongside ppg (same "visible sample size, not a hidden blend" convention as Weekly
# Rankings) so a 1-game outlier reads as exactly that, not a false guarantee.
# Rough draftable depth per position in a standard 12-team league (2 QB/5 RB/6 WR/2 TE/1 K/1 DST per
# roster, some slack for FLEX/bench) -- a player ranked deeper than this on the frozen preseason board,
# or missing from it entirely (rookies, anyone with too little 2025 usage to be ranked at all), is a
# reasonable proxy for "probably sitting on waivers in most leagues." Real per-league ownership data
# doesn't exist for free, so this is a proxy, not a fact -- same "model, not gospel" honesty as everywhere
# else on the site.
WAIVER_DRAFTABLE_DEPTH = {"QB": 24, "RB": 60, "WR": 72, "TE": 24, "K": 14, "DST": 14}

MAX_ROSTERED_TO_STREAM = 50.0  # a streaming defense has to actually be out there: rostered in half of leagues or fewer
STREAMING_LAB = os.path.join(BASE_DIR, "data", "lab", "streaming_lab.json")
# How far next year's Draft Board leans on FantasyPros consensus, in rank space. scripts/fantasy_lab.py:
# consensus out-predicted a stats-only board in 29 of 30 position-seasons over 2021-2025, and 75/25 scores
# within 0.03 of pure consensus at every position while keeping a real signal for where the numbers disagree.
CONSENSUS_WEIGHT = 0.75

UNIFIED_COLS = ["player_id", "player_display_name", "position", "team", "week", "season", "season_type", "fpts_ppr", "fpts_standard", "opponent_team"]


def build_skill_weekly(raw_stats):
    """QB/RB/WR/TE fpts_ppr/fpts_standard, in the unified schema shared with K/DST."""
    zero = pl.lit(0.0)
    df = raw_stats.filter(pl.col("position").is_in(SKILL_POS))

    def col(name):
        return pl.col(name).fill_null(0.0) if name in df.columns else zero

    base = (
        col("passing_yards") * 0.04
        + col("passing_tds") * 4
        - col("passing_interceptions") * 2
        + col("rushing_yards") * 0.1
        + col("rushing_tds") * 6
        + col("receiving_yards") * 0.1
        + col("receiving_tds") * 6
        - col("rushing_fumbles_lost") * 2
        - col("receiving_fumbles_lost") * 2
        + (col("passing_2pt_conversions") + col("rushing_2pt_conversions") + col("receiving_2pt_conversions")) * 2
    )
    df = df.with_columns((base + col("receptions") * 1.0).alias("fpts_ppr"), base.alias("fpts_standard"))
    return df.select(UNIFIED_COLS)


def build_kicker_weekly(raw_stats):
    """Distance-tiered kicker scoring: 3pts (<40yd), 4pts (40-49), 5pts (50+),
    1pt/PAT, -1/missed FG. A standard, commonly-used convention -- not the
    only one platforms use, but a defensible, documented v1."""
    zero = pl.lit(0.0)
    k = raw_stats.filter(pl.col("position") == "K")

    def col(name):
        return pl.col(name).fill_null(0.0) if name in k.columns else zero

    fg_low = col("fg_made_0_19") + col("fg_made_20_29") + col("fg_made_30_39")
    fg_mid = col("fg_made_40_49")
    fg_high = col("fg_made_50_59") + col("fg_made_60_")
    pts = fg_low * 3 + fg_mid * 4 + fg_high * 5 + col("pat_made") * 1 - col("fg_missed") * 1

    k = k.with_columns(pts.alias("fpts_ppr"), pts.alias("fpts_standard"))
    return k.select(UNIFIED_COLS)


# (max points allowed inclusive, fantasy points) -- standard D/ST points-allowed
# scale used by most default platform scoring. Anything above the last tier
# (35+) scores -4.
PA_TIERS = [(0, 10), (6, 7), (13, 4), (20, 1), (27, 0), (34, -1)]


def _points_allowed_score(points_allowed_col):
    expr = pl.lit(-4)
    for max_pa, score in reversed(PA_TIERS):
        expr = pl.when(points_allowed_col <= max_pa).then(score).otherwise(expr)
    return expr


def build_dst_weekly(team_stats, schedules):
    """Team defense/special teams scoring: 1/sack, 2/INT, 2/fumble recovery,
    2/safety, 6/defensive or return TD, plus the points-allowed tiers above.
    There's no individual player_id for a team defense -- identified as
    "<TEAM>_DST" so it can flow through the same pipeline as every other
    position."""
    ts = team_stats.select(
        [
            "season", "week", "season_type", "team", "game_id",
            "def_sacks", "def_interceptions", "fumble_recovery_opp", "def_safeties", "def_tds", "special_teams_tds",
        ]
    )
    sched = schedules.select(["game_id", "home_team", "away_team", "home_score", "away_score"])
    ts = ts.join(sched, on="game_id", how="inner")
    ts = ts.with_columns(
        pl.when(pl.col("team") == pl.col("home_team")).then(pl.col("away_score")).otherwise(pl.col("home_score")).alias("points_allowed")
    )

    def col(name):
        return pl.col(name).fill_null(0.0)

    def_td = col("def_tds") + col("special_teams_tds")
    pts = (
        col("def_sacks") * 1
        + col("def_interceptions") * 2
        + col("fumble_recovery_opp") * 2
        + col("def_safeties") * 2
        + def_td * 6
        + _points_allowed_score(pl.col("points_allowed"))
    )
    ts = ts.with_columns(
        pts.alias("fpts_ppr"),
        pts.alias("fpts_standard"),
        (pl.col("team") + "_DST").alias("player_id"),
        (pl.col("team") + " D/ST").alias("player_display_name"),
        pl.lit("DST").alias("position"),
        # DST rows are excluded from the weekly-rankings matchup-difficulty
        # computation (that needs an inverted offense-strength model, not
        # built for v1) -- null here rather than deriving it, since points_allowed
        # above already captures DST's own matchup in a DST-appropriate way.
        pl.lit(None, dtype=pl.String).alias("opponent_team"),
    )
    return ts.select(UNIFIED_COLS)


def _normalize_name(s):
    return "".join(ch for ch in s.lower() if ch.isalnum()) if s else s


def load_coordinator_continuity():
    """The one hand-maintained reference table on the site -- nflverse only
    tracks head coaches, not coordinators. See the file's own _comment for
    sourcing and staleness caveats."""
    with open(os.path.join(REF_DIR, "coordinators_2026.json"), encoding="utf-8") as f:
        return json.load(f)


def load_market_consensus(raw_stats, teams):
    """FantasyPros consensus expert rankings (redraft, positional) via
    nflreadpy/ffverse. QB/RB/WR/TE join to gsis_id through the ff_playerids
    crosswalk; kickers aren't in that crosswalk at all (checked -- zero rows),
    so they're matched by normalized full name instead; DST has no player
    identity at all, so it's matched by team full name -> team_abbr. Treated
    as one PPR-convention market baseline (FantasyPros' default) applied to
    both scoring formats -- a fully format-split public consensus isn't
    available for free, and this is honestly labeled as such rather than
    overclaiming precision."""
    import nflreadpy as nfl

    rankings = nfl.load_ff_rankings(type="draft")
    positional = rankings.filter(
        pl.col("page_type").is_in(["redraft-qb", "redraft-rb", "redraft-wr", "redraft-te", "redraft-k", "redraft-dst"])
    )
    if positional.is_empty():
        return {}
    latest_date = positional["scrape_date"].max()
    positional = positional.filter(pl.col("scrape_date") == latest_date)

    result = {}

    skill = positional.filter(pl.col("page_type").is_in(["redraft-qb", "redraft-rb", "redraft-wr", "redraft-te"]))
    ids = nfl.load_ff_playerids().select(["fantasypros_id", "gsis_id"]).drop_nulls()
    joined = skill.join(ids, left_on="id", right_on="fantasypros_id", how="inner")
    for row in joined.select(["gsis_id", "ecr", "pos"]).iter_rows(named=True):
        result[row["gsis_id"]] = {"market_rank": row["ecr"], "market_position": row["pos"]}

    k_rank = positional.filter(pl.col("page_type") == "redraft-k")
    k_name_to_rank = {_normalize_name(r["player"]): r["ecr"] for r in k_rank.iter_rows(named=True)}
    k_players = raw_stats.filter(pl.col("position") == "K").select(["player_id", "player_display_name"]).unique()
    for r in k_players.iter_rows(named=True):
        rank = k_name_to_rank.get(_normalize_name(r["player_display_name"]))
        if rank is not None:
            result[r["player_id"]] = {"market_rank": rank, "market_position": "K"}

    dst_rank = positional.filter(pl.col("page_type") == "redraft-dst")
    team_name_to_abbr = dict(zip(teams["team_name"].to_list(), teams["team_abbr"].to_list()))
    for r in dst_rank.iter_rows(named=True):
        abbr = team_name_to_abbr.get(r["player"])
        if abbr:
            result[f"{abbr}_DST"] = {"market_rank": r["ecr"], "market_position": "DST"}

    return result


def optimal_lineup(players):
    """players: list of dicts with player_id/name/position/points. Picks the
    highest-scoring 1QB/2RB/2WR/1TE/1FLEX/1K/1DST -- greedy-by-position is
    optimal here since there's no shared cap across slots. Also fills a
    6-man bench from the best remaining skill-position players (mirrors the
    Dream Team's bench: best-available depth regardless of position, not
    backup K/DST -- nobody rosters a second kicker)."""
    by_pos = {p: sorted((x for x in players if x["position"] == p), key=lambda x: -x["points"]) for p in ROSTER_POS}
    lineup = {}
    used_ids = set()

    def take(pos, n):
        picks = by_pos[pos][:n]
        used_ids.update(p["player_id"] for p in picks)
        return picks

    lineup["QB"] = take("QB", 1)
    lineup["RB"] = take("RB", 2)
    lineup["WR"] = take("WR", 2)
    lineup["TE"] = take("TE", 1)
    flex_pool = sorted(
        (x for pos in ("RB", "WR", "TE") for x in by_pos[pos] if x["player_id"] not in used_ids),
        key=lambda x: -x["points"],
    )
    lineup["FLEX"] = flex_pool[:1]
    used_ids.update(p["player_id"] for p in lineup["FLEX"])  # previously missed -- let the FLEX pick double as a bench pick too
    lineup["K"] = take("K", 1)
    lineup["DST"] = take("DST", 1)
    total = sum(p["points"] for slot in lineup.values() for p in slot)

    # Best-remaining-points, not pure position-blind: without a cap, QBs
    # (who score more raw points per game than bench-caliber RB/WR/TE) fill
    # every bench slot -- mathematically the "best remaining scorers," but
    # not what any real fantasy bench looks like. One reserve QB and one
    # reserve TE is realistic; RB/WR (where real rosters carry the most
    # depth) fill the rest.
    bench_position_cap = {"QB": 1, "TE": 1}
    bench_pool = sorted(
        (x for pos in SKILL_POS for x in by_pos[pos] if x["player_id"] not in used_ids),
        key=lambda x: -x["points"],
    )
    bench = []
    bench_pos_count = {}
    for p in bench_pool:
        cap = bench_position_cap.get(p["position"])
        if cap is not None and bench_pos_count.get(p["position"], 0) >= cap:
            continue
        bench.append(p)
        bench_pos_count[p["position"]] = bench_pos_count.get(p["position"], 0) + 1
        if len(bench) == 6:
            break
    return lineup, total, bench


def compute_perfect_team(stats, season):
    """The best lineup a whole season could have given you, and each position's top
    10. A traded player's games all count, under the team he finished with."""
    reg = stats.filter((pl.col("season") == season) & (pl.col("season_type") == "REG") & pl.col("position").is_in(ROSTER_POS))
    agg = reg.sort("week").group_by(["player_id", "player_display_name", "position"]).agg(
        pl.col("team").last(),
        pl.col("fpts_ppr").sum().alias("total_ppr"),
        pl.col("fpts_standard").sum().alias("total_standard"),
        pl.col("week").n_unique().alias("games"),
    )

    out = {}
    for fmt, points_col in (("ppr", "total_ppr"), ("standard", "total_standard")):
        rows = agg.select(["player_id", "player_display_name", "position", "team", points_col, "games"]).sort(points_col, descending=True)
        leaders = {}
        for pos in ROSTER_POS:
            leaders[pos] = [
                {
                    "player_id": r["player_id"],
                    "name": r["player_display_name"],
                    "team": r["team"],
                    "points": round(r[points_col], 1),
                    "games": r["games"],
                    "ppg": round(r[points_col] / max(r["games"], 1), 1),
                }
                for r in rows.filter(pl.col("position") == pos).head(10).iter_rows(named=True)
            ]

        players = [
            {"player_id": r["player_id"], "name": r["player_display_name"], "team": r["team"], "position": r["position"], "points": r[points_col]}
            for r in rows.iter_rows(named=True)
        ]
        lineup, total, bench = optimal_lineup(players)
        out[fmt] = {
            "season": season,
            "leaders_by_position": leaders,
            "perfect_lineup": {
                slot: [{"player_id": p["player_id"], "name": p["name"], "team": p["team"], "points": round(p["points"], 1)} for p in picks]
                for slot, picks in lineup.items()
            },
            "perfect_lineup_total_points": round(total, 1),
            "bench": [
                {"player_id": p["player_id"], "name": p["name"], "team": p["team"], "position": p["position"], "points": round(p["points"], 1)}
                for p in bench
            ],
        }
    return out


def compute_team_of_week(stats, week):
    """The actual highest-scoring lineup for ONE already-played 2026 week --
    same shape and greedy-optimal logic as compute_perfect_team, just scoped
    to a single week instead of summed across a whole season. Returns None
    if that week has no stat rows yet (not played, or stats not synced)."""
    wk = stats.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("week") == week) & (pl.col("season_type") == "REG") & pl.col("position").is_in(ROSTER_POS))
    if wk.is_empty():
        return None
    agg = wk.group_by(["player_id", "player_display_name", "position", "team"]).agg(
        pl.col("fpts_ppr").sum().alias("total_ppr"),
        pl.col("fpts_standard").sum().alias("total_standard"),
    )

    out = {}
    for fmt, points_col in (("ppr", "total_ppr"), ("standard", "total_standard")):
        rows = agg.select(["player_id", "player_display_name", "position", "team", points_col])
        players = [
            {"player_id": r["player_id"], "name": r["player_display_name"], "team": r["team"], "position": r["position"], "points": r[points_col]}
            for r in rows.iter_rows(named=True)
        ]
        lineup, total, bench = optimal_lineup(players)
        out[fmt] = {
            "season": UPCOMING_SEASON,
            "week": week,
            "perfect_lineup": {
                slot: [{"player_id": p["player_id"], "name": p["name"], "team": p["team"], "points": round(p["points"], 1)} for p in picks]
                for slot, picks in lineup.items()
            },
            "perfect_lineup_total_points": round(total, 1),
            "bench": [
                {"player_id": p["player_id"], "name": p["name"], "team": p["team"], "position": p["position"], "points": round(p["points"], 1)}
                for p in bench
            ],
        }
    return out


def archive_team_of_week(stats, schedules):
    """Recompute + overwrite every completed 2026 week's Team of the Week
    unconditionally (unlike the betting picks archive, this is a
    retrospective stat aggregation, not a locked-in-advance prediction, so
    there's no hindsight-bias risk in refreshing it -- it should self-correct
    if nflverse issues a late stat correction)."""
    completed_weeks = (
        schedules.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("game_type") == "REG") & pl.col("result").is_not_null())
        ["week"].unique().sort().to_list()
    )
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    written = []
    for week in completed_weeks:
        team_of_week = compute_team_of_week(stats, week)
        if team_of_week is None:
            continue
        path = os.path.join(ARCHIVE_DIR, f"{UPCOMING_SEASON}-w{week:02d}-team-of-week.json")
        with open(path, "w") as f:
            json.dump(json_safe(team_of_week), f, indent=2)
        written.append(week)
    return written


def _season_started(schedules):
    """Whether any 2026 regular-season game has reached its kickoff date
    yet, by calendar day rather than by whether a score has posted -- same
    guard convention as betting_scan.py's archive_current_week."""
    today = datetime.now(timezone.utc).date().isoformat()
    reg = schedules.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("game_type") == "REG"))
    if reg.is_empty():
        return False
    return bool((reg["gameday"] <= today).any())


def freeze_preseason_board_if_needed(draft_board, dream_team, schedules):
    """One-time snapshot of the preseason Draft Board/Dream Team, taken the
    first run after Week 1 kicks off. Existence-checked so each file is
    only ever written once per season -- draft_board.json/dream_team.json
    keep regenerating weekly after this (their own computation is
    untouched), but this frozen copy is what the pivoted frontend reads as
    "what we said before the season started"."""
    if not _season_started(schedules):
        return False
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    board_path = os.path.join(ARCHIVE_DIR, f"{UPCOMING_SEASON}-preseason-draft-board.json")
    team_path = os.path.join(ARCHIVE_DIR, f"{UPCOMING_SEASON}-preseason-dream-team.json")
    wrote_any = False
    if not os.path.exists(board_path):
        with open(board_path, "w") as f:
            json.dump(json_safe(draft_board), f, indent=2)
        wrote_any = True
    if not os.path.exists(team_path):
        with open(team_path, "w") as f:
            json.dump(json_safe(dream_team), f, indent=2)
        wrote_any = True
    if wrote_any:
        print("  Froze preseason Draft Board + Dream Team snapshot at the Week 1 boundary.")
    return wrote_any


def _spearman(xs, ys):
    """Rank correlation (ties broken by position, fine for ranks and points at this size)."""
    n = len(xs)
    if n < 5:
        return None
    rank = lambda v: {i: r for r, i in enumerate(sorted(range(n), key=lambda i: v[i]))}
    rx, ry = rank(xs), rank(ys)
    mean = (n - 1) / 2
    sxy = sum((rx[i] - mean) * (ry[i] - mean) for i in range(n))
    sxx = sum((rx[i] - mean) ** 2 for i in range(n))
    return round(sxy / sxx, 3)


def compute_draft_board_accountability(stats, schedules):
    """Preseason Draft Board rank vs. actual 2026 season-to-date PPG rank,
    per position. Mirrors the site's existing market_gap convention
    (market_rank - our_rank, fantasy_scan.py's compute_draft_board) but
    pointed at "us-then vs. reality-now" instead of "us vs. the market."
    Negative rank_error = we underrated them (a steal); positive = we
    overrated them (a bust). Guarded by MIN_GAMES_FOR_DRAFT_BOARD, the same
    noisy-small-sample guard the Draft Board itself already uses."""
    board_path = os.path.join(ARCHIVE_DIR, f"{UPCOMING_SEASON}-preseason-draft-board.json")
    if not os.path.exists(board_path):
        return {"available": False, "note": "Accountability grading unlocks once the 2026 preseason Draft Board has been frozen at Week 1 kickoff."}
    with open(board_path, encoding="utf-8") as f:
        preseason_board = json.load(f)

    reg = stats.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("season_type") == "REG") & pl.col("position").is_in(ROSTER_POS))
    if reg.is_empty():
        return {"available": False, "note": "Accountability grading unlocks once 2026 games have been played."}
    agg = reg.group_by(["player_id", "player_display_name", "position"]).agg(
        pl.col("fpts_ppr").sum().alias("total_ppr"),
        pl.col("fpts_standard").sum().alias("total_standard"),
        pl.col("week").n_unique().alias("games"),
    )

    out = {}
    for fmt, points_col in (("ppr", "total_ppr"), ("standard", "total_standard")):
        preseason_rank_by_id, market_rank_by_id = {}, {}
        for pos, rows in preseason_board[fmt]["rankings_by_position"].items():
            for row in rows:
                preseason_rank_by_id[row["player_id"]] = row["our_rank"]
                market_rank_by_id[row["player_id"]] = row.get("market_rank")

        by_pos = {}
        for pos in ROSTER_POS:
            pos_rows = (
                agg.filter((pl.col("position") == pos) & (pl.col("games") >= MIN_GAMES_FOR_DRAFT_BOARD))
                .with_columns((pl.col(points_col) / pl.col("games")).alias("ppg"))
                .sort("ppg", descending=True)
            )
            graded = []
            for actual_rank, r in enumerate(pos_rows.iter_rows(named=True), start=1):
                preseason_rank = preseason_rank_by_id.get(r["player_id"])
                if preseason_rank is None:
                    continue
                graded.append(
                    {
                        "player_id": r["player_id"],
                        "name": r["player_display_name"],
                        "preseason_rank": preseason_rank,
                        "actual_rank": actual_rank,
                        "rank_error": actual_rank - preseason_rank,
                        "games": r["games"],
                        "ppg": round(r["ppg"], 1),
                    }
                )
            graded.sort(key=lambda g: g["rank_error"])
            n = len(graded)
            both = [g for g in graded if market_rank_by_id.get(g["player_id"]) is not None]
            consensus = {
                "players": len(both),
                "ours_rho": _spearman([g["preseason_rank"] for g in both], [g["actual_rank"] for g in both]),
                "market_rho": _spearman([market_rank_by_id[g["player_id"]] for g in both], [g["actual_rank"] for g in both]),
            }
            by_pos[pos] = {
                "players_graded": n,
                "mean_abs_rank_error": round(sum(abs(g["rank_error"]) for g in graded) / n, 1) if n else None,
                "hit_rate_within_5": round(sum(1 for g in graded if abs(g["rank_error"]) <= 5) / n, 3) if n else None,
                "vs_consensus": consensus,
                "biggest_steals": graded[:5],
                "biggest_busts": graded[-5:][::-1],
            }
        out[fmt] = by_pos
    return {"available": True, "season": UPCOMING_SEASON, "by_format": out}


def build_waiver_wire_explain(row):
    """Short prose readout, same spirit as build_draft_board_explain and
    build_weekly_ranking_explain -- surfaced as this row's tooltip."""
    if row["preseason_rank"] is None:
        expectation = "wasn't on our preseason board at all"
    else:
        expectation = f"we had them {ordinal(row['preseason_rank'])} at the position entering the season"
    game_word = "game" if row["games"] == 1 else "games"
    return f"Likely available on waivers in most leagues — {expectation}, and they're averaging {row['ppg']:.1f} ppg over {row['games']} {game_word} since."


def compute_waiver_wire(stats, schedules, current_team):
    """Likely-undrafted players (probably sitting on waivers in most
    leagues) who are outperforming that expectation -- the inverse of
    compute_draft_board_accountability's "steals" list, which explicitly
    SKIPS any player with no preseason rank (`if preseason_rank is None:
    continue`) since it's grading rank accuracy, not surfacing waiver
    adds. This is the mirror image: it only wants exactly the players
    that filter throws away, plus anyone ranked deeper than a realistic
    draftable cutoff (WAIVER_DRAFTABLE_DEPTH). A traded player's games count
    together, under the team he's on now."""
    board_path = os.path.join(ARCHIVE_DIR, f"{UPCOMING_SEASON}-preseason-draft-board.json")
    if not os.path.exists(board_path):
        return {"available": False, "note": "Waiver wire tracking unlocks once the 2026 preseason Draft Board has been frozen at Week 1 kickoff."}
    with open(board_path, encoding="utf-8") as f:
        preseason_board = json.load(f)

    reg = stats.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("season_type") == "REG") & pl.col("position").is_in(ROSTER_POS))
    if reg.is_empty():
        return {"available": False, "note": "Waiver wire tracking unlocks once 2026 games have been played."}
    agg = reg.sort("week").group_by(["player_id", "player_display_name", "position"]).agg(
        pl.col("team").last(),
        pl.col("fpts_ppr").sum().alias("total_ppr"),
        pl.col("fpts_standard").sum().alias("total_standard"),
        pl.col("week").n_unique().alias("games"),
    )

    out = {}
    for fmt, points_col in (("ppr", "total_ppr"), ("standard", "total_standard")):
        preseason_rank_by_id = {}
        for pos, rows in preseason_board[fmt]["rankings_by_position"].items():
            for row in rows:
                preseason_rank_by_id[row["player_id"]] = row["our_rank"]

        by_pos = {}
        for pos in ROSTER_POS:
            depth = WAIVER_DRAFTABLE_DEPTH.get(pos, 24)
            pos_rows = (
                agg.filter((pl.col("position") == pos) & (pl.col("games") >= MIN_GAMES_FOR_WAIVER_WIRE))
                .with_columns((pl.col(points_col) / pl.col("games")).alias("ppg"))
                .sort("ppg", descending=True)
            )
            candidates = []
            for r in pos_rows.iter_rows(named=True):
                preseason_rank = preseason_rank_by_id.get(r["player_id"])
                if preseason_rank is not None and preseason_rank <= depth:
                    continue  # ranked within realistic draftable depth -- not a waiver-wire story
                candidates.append(
                    {
                        "player_id": r["player_id"],
                        "name": r["player_display_name"],
                        "team": current_team.get(r["player_id"], r["team"]),
                        "preseason_rank": preseason_rank,
                        "games": r["games"],
                        "ppg": round(r["ppg"], 1),
                    }
                )
            for c in candidates:
                c["explain"] = build_waiver_wire_explain(c)
            by_pos[pos] = candidates[:15]
        out[fmt] = by_pos
    return {"available": True, "season": UPCOMING_SEASON, "by_position": out}


def compute_season_state(schedules):
    """Single source of truth for the frontend: has the season started, and
    what's the latest week with completed games? Lets fantasy.html branch
    between the preseason layout and the in-season pivot without
    re-deriving this from multiple JSON files client-side."""
    started = _season_started(schedules)
    current_week, over = None, False
    if started:
        reg = schedules.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("game_type") == "REG"))
        played = reg.filter(pl.col("result").is_not_null())
        current_week = int(played["week"].max()) if not played.is_empty() else int(reg["week"].min())
        over = len(played) == len(reg)  # the fantasy season: playoff games don't count
    return {"season": UPCOMING_SEASON, "season_started": started, "season_over": over, "current_week": current_week}


def build_draft_board_explain(row):
    """A short prose readout of *why* this player's Edge Score/rank landed
    where it did -- same spirit as betting_scan.py's build_storyline, but
    surfaced as this row's tooltip rather than a visible table column,
    since the Draft Board's table-layout:fixed columns have no room left
    for prose without reopening past column-alignment bugs."""
    name = row["name"]
    line_label = "D-line" if row["line_continuity_type"] == "dline" else "O-line"
    role = row["coordinator_role"] or "OC"
    sentences = []

    pct = row["line_continuity_pct"]
    if pct is not None:
        pct_r = round(pct * 100)
        if pct_r >= 80:
            sentences.append(f"{line_label} continuity is elite ({pct_r}%), a real tailwind here.")
        elif pct_r <= 40:
            sentences.append(f"{line_label} continuity is shaky ({pct_r}%), a drag on the Edge Score this early.")

    if row["same_head_coach"] is False:
        sentences.append("Playing under a new head coach this season adds scheme uncertainty.")

    if row["same_coordinator"] is False and row["coordinator_name"]:
        sentences.append(f"New {role} ({row['coordinator_name']}) means a new scheme to learn too.")
    elif row["same_coordinator"] is True and row["coordinator_name"]:
        sentences.append(f"Same {role} ({row['coordinator_name']}) returning, so scheme continuity holds.")

    gap = row["market_gap"]
    if gap is not None and gap >= 5:
        sentences.append(f"We have {name} {round(gap)} spots higher than market consensus — a value the market hasn't priced in yet.")
    elif gap is not None and gap <= -5:
        sentences.append(f"The market ranks {name} {round(abs(gap))} spots higher than we do — our model is more cautious here.")

    if not sentences and row["coordinator_name"]:
        sentences.append(f"{role}: {row['coordinator_name']}.")

    return " ".join(sentences)


def compute_draft_board(stats, oline_continuity, dline_continuity, coach_continuity, coordinator_continuity, market, current_team):
    reg = stats.filter((pl.col("season") == RETRO_SEASON) & (pl.col("season_type") == "REG") & pl.col("position").is_in(ROSTER_POS))

    # One row per player, so a traded player's whole season counts (grouping by
    # team listed Joe Flacco twice, each time with half his games).
    season_agg = reg.sort("week").group_by(["player_id", "player_display_name", "position"]).agg(
        pl.col("team").last(),
        pl.col("fpts_ppr").sum().alias("season_ppr"),
        pl.col("fpts_standard").sum().alias("season_standard"),
        pl.col("week").n_unique().alias("games"),
    )

    last6 = (
        reg.sort("week")
        .group_by("player_id")
        .tail(6)
        .group_by("player_id")
        .agg(
            pl.col("fpts_ppr").sum().alias("last6_ppr_total"),
            pl.col("fpts_standard").sum().alias("last6_standard_total"),
            pl.col("week").n_unique().alias("last6_games"),
        )
    )

    merged = season_agg.join(last6, on="player_id", how="left")

    board = {}
    for fmt, season_col, last6_col in (("ppr", "season_ppr", "last6_ppr_total"), ("standard", "season_standard", "last6_standard_total")):
        rows = []
        for r in merged.iter_rows(named=True):
            games = max(r["games"], 1)
            season_ppg = r[season_col] / games
            last6_games = r["last6_games"] or 0
            last6_ppg = (r[last6_col] / last6_games) if last6_games else season_ppg
            baseline_ppg = RECENCY_WEIGHT * last6_ppg + (1 - RECENCY_WEIGHT) * season_ppg

            position = r["position"]
            # This board ranks players for the 2026 draft, so team should
            # reflect where they'll actually play in 2026 -- not wherever
            # they racked up their 2025 stats (r["team"]), which goes stale
            # the moment a player is traded or signs elsewhere. DST rows
            # aren't real gsis_ids so they always miss this lookup and fall
            # back to their (accurate) team-as-player_id team.
            team = current_team.get(r["player_id"], r["team"])
            is_skill = position in SKILL_POS
            is_dst = position == "DST"
            # Skill positions care about O-line continuity (pass protection/
            # run blocking in front of them); a DST's own fantasy output
            # tracks its D-line continuity instead (pass rush/run defense
            # personnel) -- same signal, mirrored to the other side of the
            # ball, not the same stat relabeled.
            line = oline_continuity.get(team) if is_skill else (dline_continuity.get(team) if is_dst else None)
            coach = coach_continuity.get(team)
            continuity_pct = line["continuity_pct"] if line else None
            same_coach = coach["same_coach"] if coach else None

            # Same split as O-line/D-line: skill positions track the offensive
            # coordinator (who calls their plays), DST tracks the defensive
            # coordinator. Display-only for now -- not folded into edge_score,
            # since this is hand-maintained data rather than pipeline-derived
            # like everything else feeding the ranking.
            coord = coordinator_continuity.get(team, {})
            if is_skill:
                same_coordinator, coordinator_name, coordinator_role = coord.get("same_oc"), coord.get("oc"), "OC"
            elif is_dst:
                same_coordinator, coordinator_name, coordinator_role = coord.get("same_dc"), coord.get("dc"), "DC"
            else:
                same_coordinator, coordinator_name, coordinator_role = None, None, None

            adjustment = 0.0
            if continuity_pct is not None:
                adjustment += CONTINUITY_ADJ_WEIGHT * (continuity_pct - 0.6)
            if same_coach is False:
                adjustment += NEW_HC_PENALTY
            elif same_coach is True:
                adjustment += SAME_HC_BONUS
            if same_coordinator is False:
                adjustment += NEW_COORDINATOR_PENALTY
            elif same_coordinator is True:
                adjustment += SAME_COORDINATOR_BONUS

            edge_score = round(baseline_ppg + adjustment, 2)
            market_info = market.get(r["player_id"], {})

            rows.append(
                {
                    "player_id": r["player_id"],
                    "name": r["player_display_name"],
                    "position": position,
                    "team": team,
                    "baseline_ppg": round(baseline_ppg, 2),
                    "season_ppg": round(season_ppg, 2),
                    "last6_ppg": round(last6_ppg, 2),
                    "games_played_2025": r["games"],
                    "line_continuity_pct": continuity_pct,
                    "line_continuity_type": "oline" if is_skill else ("dline" if is_dst else None),
                    "same_head_coach": same_coach,
                    "same_coordinator": same_coordinator,
                    "coordinator_name": coordinator_name,
                    "coordinator_role": coordinator_role,
                    "edge_score": edge_score,
                    "market_rank": market_info.get("market_rank"),
                }
            )

        by_pos = {}
        for pos in ROSTER_POS:
            pos_rows = sorted(
                (x for x in rows if x["position"] == pos and x["games_played_2025"] >= MIN_GAMES_FOR_DRAFT_BOARD),
                key=lambda x: -x["edge_score"],
            )
            # The gap stays "consensus vs. our numbers alone" -- it's where the two disagree.
            # The final order leans on consensus; the point scale stays ours, so the Dream
            # Team's VOR math still reads in fantasy points.
            scores = [x["edge_score"] for x in pos_rows]
            for i, x in enumerate(pos_rows, start=1):
                x["model_rank"] = i
                x["market_gap"] = round(x["market_rank"] - i, 1) if x["market_rank"] is not None else None
                x["explain"] = build_draft_board_explain(x)
            blended = lambda x: (1 - CONSENSUS_WEIGHT) * x["model_rank"] + CONSENSUS_WEIGHT * (x["market_rank"] if x["market_rank"] is not None else x["model_rank"])
            pos_rows.sort(key=blended)
            for i, x in enumerate(pos_rows, start=1):
                x["our_rank"] = i
                x["edge_score"] = scores[i - 1]
            by_pos[pos] = pos_rows[:50]
        board[fmt] = {"season_baseline": RETRO_SEASON, "draft_season": UPCOMING_SEASON, "rankings_by_position": by_pos}
    return board


# ---- 2026 Dream Team: realistic snake-draft simulation ----
# Precomputes every (league size x draft slot) combination the frontend's
# selectors offer, so picking a new league size/slot is an instant lookup
# into already-computed data -- same pattern as the PPR/Standard toggle --
# rather than re-running the simulation live (and duplicating this logic
# in JS).

LEAGUE_SIZES = [10, 12]
STARTERS = [("QB", 1), ("RB", 2), ("WR", 2), ("TE", 1)]
FLEX_ELIGIBLE = ["RB", "WR", "TE"]
BENCH_SIZE = 6
SKILL_PICKS_NEEDED = sum(n for _, n in STARTERS) + 1 + BENCH_SIZE  # 6 fixed starters + 1 FLEX + 6 bench = 13


def snake_pick_numbers(num_teams, draft_slot, num_rounds):
    """Overall pick number for a given draft slot, each round of a snake draft."""
    picks = []
    for rnd in range(1, num_rounds + 1):
        picks.append((rnd - 1) * num_teams + draft_slot if rnd % 2 == 1 else rnd * num_teams - draft_slot + 1)
    return picks


def build_big_board(ranked, league_teams):
    """VOR = edge score minus the edge score of the last starter-worthy
    player at that position league-wide -- replacement level scales with
    league size (e.g. RB replacement is RB20 in a 10-team league, RB24 in
    a 12-team league, since it's "2 starters x every team")."""
    big_board = []
    for pos, starters_per_team in STARTERS:
        players = ranked.get(pos, [])
        if not players:
            continue
        replacement_rank = starters_per_team * league_teams
        idx = min(replacement_rank - 1, len(players) - 1)
        replacement_score = players[idx]["edge_score"]
        for p in players:
            big_board.append({**p, "vor": round(p["edge_score"] - replacement_score, 2)})
    big_board.sort(key=lambda x: -x["vor"])
    for i, p in enumerate(big_board, start=1):
        p["overall_vor_rank"] = i
    return big_board


def simulate_draft(big_board, ranked, league_teams, draft_slot):
    """Pick-by-pick simulation, not just "take whoever's at our exact VOR
    rank": every pick from 1 to our last skill pick has to be resolved in
    order, because a player only reaches OUR slot if no one before us (in
    a chalk best-player-available draft) took him first. Other teams' picks
    are pure best-VOR-available (we have no visibility into their needs).
    OUR picks prefer the best-available player at a position we still need
    for our required starters -- a real drafter reaches for need over
    letting a starting slot go unfilled -- falling back to pure BPA once
    starters are set (bench picks). K/DST are conventionally punted to the
    final two picks since real drafts essentially never take them earlier
    regardless of raw VOR (replacement-level kickers/defenses sit on
    waivers all season, so there's no real cost to waiting)."""
    pick_numbers = snake_pick_numbers(league_teams, draft_slot, num_rounds=SKILL_PICKS_NEEDED + 2)
    skill_pick_numbers = pick_numbers[:SKILL_PICKS_NEEDED]
    our_picks = set(skill_pick_numbers)
    last_skill_pick = skill_pick_numbers[-1]

    taken = set()
    starters = {pos: [] for pos, _ in STARTERS}
    starters["FLEX"] = []
    bench = []
    required = dict(STARTERS)
    required["FLEX"] = 1
    need = dict(required)
    reach_notes = []
    base_positions = [pos for pos, _ in STARTERS]

    def best_available(position_filter=None):
        for p in big_board:
            if p["player_id"] in taken:
                continue
            if position_filter and p["position"] not in position_filter:
                continue
            return p
        return None

    for overall_pick in range(1, last_skill_pick + 1):
        if overall_pick in our_picks:
            # Fill the fixed positional slots (QB/RB/WR/TE) before FLEX, and
            # FLEX before bench -- a real drafter locks in required starters
            # first, then takes the best remaining RB/WR/TE for the flex
            # spot, same priority order as everything else here.
            base_needed = [pos for pos in base_positions if need.get(pos, 0) > 0]
            if base_needed:
                needed_positions = base_needed
            elif need.get("FLEX", 0) > 0:
                needed_positions = FLEX_ELIGIBLE
            else:
                needed_positions = None
            pick = best_available(needed_positions) if needed_positions else best_available()
            if pick is None:
                continue
            taken.add(pick["player_id"])
            pick = {**pick, "drafted_at_pick": overall_pick}
            if need.get(pick["position"], 0) > 0:
                starters[pick["position"]].append(pick)
                need[pick["position"]] -= 1
            elif need.get("FLEX", 0) > 0 and pick["position"] in FLEX_ELIGIBLE:
                starters["FLEX"].append(pick)
                need["FLEX"] -= 1
            else:
                bench.append(pick)
        else:
            pick = best_available()
            if pick is not None:
                taken.add(pick["player_id"])

    for pos, remaining in need.items():
        if remaining > 0:
            filled = required[pos] - remaining
            reach_notes.append(
                f"Only {filled} of {required[pos]} {pos} slot(s) filled by pick {last_skill_pick} — "
                "every remaining option at the position was already off the board."
            )

    bench.sort(key=lambda x: -x["vor"])

    k_list, dst_list = ranked.get("K", []), ranked.get("DST", [])
    top_k, top_dst = (k_list[0] if k_list else None), (dst_list[0] if dst_list else None)

    def simplify(p):
        return {
            "player_id": p["player_id"],
            "name": p["name"],
            "team": p["team"],
            "position": p["position"],
            "edge_score": p["edge_score"],
            "vor": p.get("vor"),
            "overall_vor_rank": p.get("overall_vor_rank"),
            "drafted_at_pick": p.get("drafted_at_pick"),
        }

    replacement_ranks = {pos: n * league_teams for pos, n in STARTERS}
    methodology = (
        f"Simulates a {league_teams}-team snake draft from pick {draft_slot}. Every pick — ours and the "
        f"other {league_teams - 1} teams' — is modeled as best-player-available by Value Over Replacement "
        "(VOR): edge score minus the edge score of the last starter-worthy player at that position "
        f"league-wide (QB{replacement_ranks['QB']}/RB{replacement_ranks['RB']}/WR{replacement_ranks['WR']}/"
        f"TE{replacement_ranks['TE']} for a {league_teams}-team, 1QB/2RB/2WR/1TE/1FLEX-starter league; FLEX "
        "draws from whichever RB/WR/TE has the best remaining VOR once the fixed slots are filled). That "
        f"determines our exact pick numbers: {', '.join(str(p) for p in skill_pick_numbers)} for skill "
        f"positions, with K and DST punted to the final two picks ({pick_numbers[-2]}, {pick_numbers[-1]}) "
        "since real drafts essentially never take them earlier regardless of raw VOR."
    )

    return {
        "pick_numbers": pick_numbers,
        "methodology": methodology,
        "roster": {
            "QB": [simplify(p) for p in starters["QB"]],
            "RB": [simplify(p) for p in starters["RB"]],
            "WR": [simplify(p) for p in starters["WR"]],
            "TE": [simplify(p) for p in starters["TE"]],
            "FLEX": [simplify(p) for p in starters["FLEX"]],
            "K": [simplify(top_k)] if top_k else [],
            "DST": [simplify(top_dst)] if top_dst else [],
            "BENCH": [simplify(p) for p in bench],
        },
        "notes": reach_notes,
    }


def compute_dream_team(draft_board):
    scenarios = {}
    for league_teams in LEAGUE_SIZES:
        scenarios[str(league_teams)] = {str(slot): {} for slot in range(1, league_teams + 1)}
        for fmt in ("ppr", "standard"):
            ranked = draft_board[fmt]["rankings_by_position"]
            big_board = build_big_board(ranked, league_teams)
            for draft_slot in range(1, league_teams + 1):
                scenarios[str(league_teams)][str(draft_slot)][fmt] = simulate_draft(big_board, ranked, league_teams, draft_slot)

    return {
        "league_sizes": LEAGUE_SIZES,
        "roster_requirements": {**{pos: n for pos, n in STARTERS}, "FLEX": 1, "K": 1, "DST": 1, "BENCH": BENCH_SIZE},
        "scenarios": scenarios,
    }


# ---- Weekly start/sit rankings: the in-season successor to the Draft Board,
# recomputed every run against the upcoming matchup instead of frozen once.


def _defense_vs_position(stats, season):
    """Points allowed per game, by defense and offensive position, for ONE
    season -- excludes DST rows (see build_dst_weekly's opponent_team
    comment) and is never blended across seasons, which would dilute the
    signal with years-old scoring environments. Returns (by_team_pos,
    league_avg): by_team_pos maps (team, position) -> {ppr_ppg,
    standard_ppg, games}, league_avg maps position -> {ppr_ppg,
    standard_ppg} -- the SAME-season league baseline a defense's own number
    should be diffed against, so a thin current-season sample is never
    compared to a different season's scoring environment."""
    df = stats.filter(
        (pl.col("season") == season)
        & (pl.col("season_type") == "REG")
        & pl.col("position").is_in(MATCHUP_POS)
        & pl.col("opponent_team").is_not_null()
    )
    if df.is_empty():
        return {}, {}
    agg = df.group_by(["opponent_team", "position"]).agg(
        pl.col("fpts_ppr").sum().alias("ppr_total"),
        pl.col("fpts_standard").sum().alias("standard_total"),
        pl.col("week").n_unique().alias("games"),
    )
    by_team_pos = {}
    for r in agg.iter_rows(named=True):
        games = max(r["games"], 1)
        by_team_pos[(r["opponent_team"], r["position"])] = {
            "ppr_ppg": r["ppr_total"] / games,
            "standard_ppg": r["standard_total"] / games,
            "games": r["games"],
        }
    league = agg.group_by("position").agg(
        (pl.col("ppr_total").sum() / pl.col("games").sum()).alias("ppr_ppg"),
        (pl.col("standard_total").sum() / pl.col("games").sum()).alias("standard_ppg"),
    )
    league_avg = {r["position"]: {"ppr_ppg": r["ppr_ppg"], "standard_ppg": r["standard_ppg"]} for r in league.iter_rows(named=True)}
    return by_team_pos, league_avg


def build_weekly_ranking_explain(row, conflict=None):
    """Short prose readout of why this player's Start Score landed where it
    did -- same explainable spirit as build_draft_board_explain and
    betting_scan.py's build_storyline, surfaced as this row's tooltip.
    conflict: his team's entry from qb_source_conflicts, if its starter is unclear."""
    sentences = [f"Averaging {row['recent_ppg']:.1f} ppg over {row['games_this_season']} game(s) this season."]
    if row["implied_points"] is not None:
        sentences.append(f"Vegas has {row['team']} at about {row['implied_points']:.0f} points against {row['opponent']}.")
    if row["matchup_adj"] is not None:
        if row["matchup_adj"] >= 1.0:
            sentences.append(f"That's a favorable spot for {row['position']}s, worth about +{row['matchup_adj']:.1f}.")
        elif row["matchup_adj"] <= -1.0:
            sentences.append(f"That's a tough spot for {row['position']}s, worth about {row['matchup_adj']:.1f}.")
    status = row["injury_status"]
    if status == "Reserve":
        sentences.append("On a reserve list, so not expected to play.")
    elif status == "Backup":
        sentences.append(f"Not {row['team']}'s expected starter this week.")
    elif status == "Uncertain":
        sentences.append(f"{qb_conflict_text(row['team'], conflict)} Ranked as if {conflict['starter']} starts.")
    elif status:
        sentences.append(f"Listed {status} on the official injury report.")
    return " ".join(sentences)


def load_start_score_weights():
    with open(os.path.join(REF_DIR, "start_score_weights.json"), encoding="utf-8") as f:
        return json.load(f)


def compute_weekly_rankings(stats, usage, schedules, injuries, current_team, rosters, depth_charts, market_weekly=None, fantasypros_qbs=None):
    """Forward-looking start/sit rankings for the upcoming week -- the
    in-season successor to the Draft Board. The Start Score is a projection of
    the week's fantasy points: recent form (with a couple of games' worth of
    last season mixed in), the team's Vegas implied points, the opposing
    defense, recent targets and carries, and whether the player is expected to
    play, each weighted by a fit on past seasons (scripts/fantasy_lab.py)."""
    upcoming = schedules.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("game_type") == "REG") & pl.col("home_score").is_null())
    if upcoming.is_empty():
        return {"available": False, "note": f"The {UPCOMING_SEASON} fantasy season is over."}
    next_week = int(upcoming["week"].min())
    week_games = upcoming.filter(pl.col("week") == next_week)

    opponent_by_team, implied_by_team = {}, {}
    for r in week_games.iter_rows(named=True):
        opponent_by_team[r["home_team"]] = r["away_team"]
        opponent_by_team[r["away_team"]] = r["home_team"]
        if r["total_line"] is not None and r["spread_line"] is not None:
            implied_by_team[r["home_team"]] = (r["total_line"] + r["spread_line"]) / 2
            implied_by_team[r["away_team"]] = (r["total_line"] - r["spread_line"]) / 2

    # Soft, data-driven gate rather than _season_started(): a mid-week
    # workflow_dispatch re-run (e.g. Thursday night after only one Week-1
    # game) would already have _season_started()==True by calendar day,
    # but there's still nothing completed to build a recent-form baseline
    # from -- report unavailable rather than compute on an empty pool.
    completed = stats.filter(
        (pl.col("season") == UPCOMING_SEASON) & (pl.col("season_type") == "REG") & (pl.col("week") < next_week) & pl.col("position").is_in(ROSTER_POS)
    )
    if completed.is_empty():
        return {"available": False, "note": "Weekly rankings unlock once at least one 2026 game has been played."}

    season_agg = completed.group_by(["player_id", "player_display_name", "position"]).agg(
        pl.col("fpts_ppr").sum().alias("season_ppr"),
        pl.col("fpts_standard").sum().alias("season_standard"),
        pl.col("week").n_unique().alias("games"),
    )
    last6 = (
        completed.sort("week")
        .group_by("player_id")
        .tail(6)
        .group_by("player_id")
        .agg(
            pl.col("fpts_ppr").sum().alias("last6_ppr_total"),
            pl.col("fpts_standard").sum().alias("last6_standard_total"),
            pl.col("week").n_unique().alias("last6_games"),
        )
    )
    merged = season_agg.join(last6, on="player_id", how="left")

    prior_season = stats.filter((pl.col("season") == RETRO_SEASON) & (pl.col("season_type") == "REG")).group_by("player_id").agg(
        pl.col("fpts_ppr").mean().alias("ppr"), pl.col("fpts_standard").mean().alias("standard")
    )
    prior_ppg = {r["player_id"]: r for r in prior_season.iter_rows(named=True)}

    recent_use = (
        usage.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("season_type") == "REG") & (pl.col("week") < next_week))
        .sort("week").group_by("player_id").agg(pl.col("targets").tail(6).mean(), pl.col("carries").tail(6).mean())
    )
    usage_by_player = {r["player_id"]: r for r in recent_use.iter_rows(named=True)}

    current_by_team_pos, league_avg_current = _defense_vs_position(stats, UPCOMING_SEASON)
    fallback_by_team_pos, league_avg_fallback = _defense_vs_position(stats, RETRO_SEASON)
    games_played_by_defense = {}
    for (team, _pos), row in current_by_team_pos.items():
        games_played_by_defense[team] = max(games_played_by_defense.get(team, 0), row["games"])

    def defense_edge(team, position, fmt):
        """Points this defense allows the position above league average, and whose numbers those are."""
        key = f"{fmt}_ppg"
        if games_played_by_defense.get(team, 0) >= MIN_GAMES_FOR_DEFENSE_SAMPLE and (team, position) in current_by_team_pos:
            return current_by_team_pos[(team, position)][key] - league_avg_current.get(position, {}).get(key, 0.0), "current_season"
        if (team, position) in fallback_by_team_pos:
            return fallback_by_team_pos[(team, position)][key] - league_avg_fallback.get(position, {}).get(key, 0.0), "prior_season_fallback"
        return None, None

    injury_by_player = {}
    if injuries is not None and not injuries.is_empty():
        wk_injuries = injuries.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("week") == next_week))
        if not wk_injuries.is_empty():
            injury_by_player = dict(zip(wk_injuries["gsis_id"].to_list(), wk_injuries["report_status"].to_list()))

    # The weekly report drops players once they go on a reserve list, so a starter
    # on IR would otherwise rank on his old numbers with no flag at all.
    snap = rosters.filter((pl.col("season") == UPCOMING_SEASON) & pl.col("gsis_id").is_not_null())
    latest = snap.group_by("gsis_id").agg(pl.col("week").max().alias("week"))
    on_reserve = set(snap.join(latest, on=["gsis_id", "week"], how="inner").filter(pl.col("status") == "RES")["gsis_id"].to_list())
    # The same starters Game Picks expects, so the two pages can't name different QBs.
    starters = live_qb_starters(schedules, depth_charts, UPCOMING_SEASON, next_week)
    qb_conflicts = qb_source_conflicts(schedules, depth_charts, UPCOMING_SEASON, next_week, fantasypros_qbs)

    weights = load_start_score_weights()
    prior_games = weights["prior_games"]

    def build_rows(fmt, season_col, last6_col):
        rows = []
        for r in merged.iter_rows(named=True):
            position = r["position"]
            pid = r["player_id"]
            # DST player_ids ("<TEAM>_DST") aren't real gsis_ids so they
            # always miss current_team -- recover the team directly, same
            # reasoning as compute_draft_board's team-resolution comment.
            team = pid.removesuffix("_DST") if position == "DST" else current_team.get(pid)
            if team is None or team not in opponent_by_team:
                continue  # unresolved current team, or this team has a bye this week

            opponent = opponent_by_team[team]
            games = max(r["games"], 1)
            season_ppg = r[season_col] / games
            last6_games = r["last6_games"] or 0
            last6_ppg = (r[last6_col] / last6_games) if last6_games else season_ppg
            recent_ppg = RECENCY_WEIGHT * last6_ppg + (1 - RECENCY_WEIGHT) * season_ppg
            prior = prior_ppg.get(pid, {}).get(fmt)
            form = recent_ppg if prior is None else (games * recent_ppg + prior_games * prior) / (games + prior_games)

            defense, matchup_source = defense_edge(opponent, position, fmt) if position in MATCHUP_POS else (None, None)
            implied = implied_by_team.get(team)
            if position == "DST":
                opp_implied = implied_by_team.get(opponent)
                team_total = -(opp_implied - TYPICAL_TEAM_TOTAL) if opp_implied is not None else 0.0
            else:
                team_total = implied - TYPICAL_TEAM_TOTAL if implied is not None else 0.0

            status = injury_by_player.get(pid)
            if status not in ("Questionable", "Doubtful", "Out"):
                status = None
            not_starter = position == "QB" and bool(starters.get(team)) and starters[team] != pid
            if status is None and pid in on_reserve:
                status = "Reserve"
            elif status is None and not_starter:
                status = "Backup"
            # The fit's not_starter means "someone else takes the snaps": a QB ruled out counts, even
            # while the depth chart still lists him.
            not_starter = not_starter or (position == "QB" and status in ("Out", "Reserve"))
            use = usage_by_player.get(pid, {})
            inputs = {
                "form": form,
                "team_total": team_total,
                "matchup": defense or 0.0,
                "targets": use.get("targets") or 0.0,
                "carries": use.get("carries") or 0.0,
                "questionable": float(status == "Questionable"),
                "doubtful": float(status == "Doubtful"),
                "out": float(status == "Out"),
                "reserve": float(status == "Reserve"),
                "not_starter": float(not_starter),
            }
            w = weights[fmt][position]
            score = w["intercept"] + sum(w.get(k, 0.0) * v for k, v in inputs.items())
            spot = w.get("team_total", 0.0) * team_total + w.get("matchup", 0.0) * inputs["matchup"]

            row = {
                "player_id": pid,
                "name": r["player_display_name"],
                "position": position,
                "team": team,
                "opponent": opponent,
                "start_score": round(score, 2),
                "recent_ppg": round(recent_ppg, 2),
                "games_this_season": r["games"],
                "matchup_adj": round(spot, 2),
                "matchup_source": matchup_source,
                "implied_points": round(implied, 1) if implied is not None else None,
                "injury_status": status,
                "inputs": {k: round(v, 2) for k, v in inputs.items() if k in w and v},
                "market_rank": (market_weekly or {}).get(pid, {}).get("rank"),
                "rostered_pct": (market_weekly or {}).get(pid, {}).get("rostered"),
            }
            # A label only, set after the score: the sources disagree on who starts.
            conflict = qb_conflicts.get(team) if position == "QB" else None
            if conflict and pid in (conflict["starter_id"], conflict["other_id"]) and status in (None, "Backup"):
                row["injury_status"] = "Uncertain"
            row["explain"] = build_weekly_ranking_explain(row, conflict)
            rows.append(row)
        return rows

    board, frozen, explorer = {}, {}, {}
    for fmt, season_col, last6_col in (("ppr", "season_ppr", "last6_ppr_total"), ("standard", "season_standard", "last6_standard_total")):
        rows = build_rows(fmt, season_col, last6_col)
        if fmt == "ppr":
            explorer = {pos: sorted(({"name": x["name"], "team": x["team"], "opponent": x["opponent"], "score": x["start_score"], "status": x["injury_status"], "inputs": x["inputs"]}
                                     for x in rows if x["position"] == pos), key=lambda x: -x["score"])[:40] for pos in ROSTER_POS}
        for x in rows:
            del x["inputs"]
        by_pos, all_by_pos = {}, {}
        for pos in ROSTER_POS:
            pos_rows = sorted(
                (x for x in rows if x["position"] == pos and x["games_this_season"] >= MIN_GAMES_FOR_WEEKLY_RANKINGS),
                key=lambda x: -x["start_score"],
            )
            for i, x in enumerate(pos_rows, start=1):
                x["rank"] = i
            # A QB who might start stays on the page however low the backup score puts him.
            by_pos[pos] = pos_rows[:50] + [x for x in pos_rows[50:] if x["injury_status"] == "Uncertain"]
            all_by_pos[pos] = pos_rows
        board[fmt] = {"week": next_week, "rankings_by_position": by_pos}
        frozen[fmt] = all_by_pos

    return {
        "available": True, "season": UPCOMING_SEASON, **board,
        "defense_streaming": defense_streaming(frozen["ppr"]["DST"], implied_by_team, next_week),
        "_all_rows": frozen,
        # Every game of the week, played or not: the archive has to know Thursday's teams have started.
        "_week_games": schedules.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("game_type") == "REG") & (pl.col("week") == next_week)),
        "_explorer": {"season": UPCOMING_SEASON, "week": next_week, "weights": weights["ppr"], "players": explorer},
    }


def streaming_picks(rows):
    """Available defenses, best Start Score first. A defense whose roster share
    isn't known counts as available rather than being dropped."""
    return [x for x in rows if x.get("rostered_pct") is None or x["rostered_pct"] <= MAX_ROSTERED_TO_STREAM]


def defense_streaming(rows, implied_by_team, week):
    """The week's best widely available defenses. A defense's Start Score is
    entirely its opponent's Vegas total, so this is the lowest-total pick the
    streaming test backs (scripts/streaming_lab.py)."""
    picks = []
    for x in streaming_picks(rows)[:3]:
        picks.append({
            "team": x["team"], "opponent": x["opponent"], "start_score": x["start_score"], "market_rank": x.get("market_rank"),
            "rostered_pct": x.get("rostered_pct"), "opponent_total": implied_by_team.get(x["opponent"]),
        })
    backtest = None
    if os.path.exists(STREAMING_LAB):
        with open(STREAMING_LAB, encoding="utf-8") as f:
            backtest = json.load(f)
    return {"week": week, "max_rostered": MAX_ROSTERED_TO_STREAM, "picks": picks, "backtest": backtest}


# ---- Weekly receipts: every week's rankings frozen before kickoff, graded after.

WEEKLY_ARCHIVE_FIELDS = ["player_id", "name", "position", "team", "opponent", "start_score", "recent_ppg", "matchup_adj", "injury_status", "market_rank", "rostered_pct"]
RECEIPT_POOL = {"QB": 24, "RB": 36, "WR": 48, "TE": 18, "K": 18, "DST": 18}  # roughly the startable pool in a 12-team league
START_SCORE_VERSION = "v2"  # v1 (through Week 8 of 2026) was hand-set; v2 is fitted by scripts/fantasy_lab.py


def weekly_archive_path(season, week):
    return os.path.join(ARCHIVE_DIR, f"{season}-w{week:02d}-weekly-rankings.json")


def merge_frozen_rows(old_rows, new_rows, started_teams, awaiting_kickoff=frozenset()):
    """A player's row stays open until his team's kickoff date, then never
    changes: rows for teams that have started come from what was frozen, the
    rest from the newest rankings. One row per player: someone who changes teams
    after his old one played keeps the frozen row.
    awaiting_kickoff: locked teams that haven't kicked off. If FantasyPros' ranks
    weren't out when one locked (a Thursday team locks at 7pm ET Wednesday), they
    can still be added -- the ranks only, never our own numbers."""
    kept = [x for x in old_rows if x["team"] in started_teams]
    has_ranks = {x["team"] for x in kept if x.get("market_rank") is not None}
    late = {x["player_id"]: x["market_rank"] for x in new_rows if x["team"] in awaiting_kickoff and x["team"] not in has_ranks and x.get("market_rank") is not None}
    kept = [{**x, "market_rank": late[x["player_id"]]} if x["player_id"] in late else x for x in kept]
    frozen = {x["player_id"] for x in kept}
    return kept + [{k: x.get(k) for k in WEEKLY_ARCHIVE_FIELDS} for x in new_rows if x["team"] not in started_teams and x["player_id"] not in frozen]


def archive_weekly_rankings(weekly_rankings):
    """Freeze the week's rankings, team by team, so the report card grades what
    was actually published. Same calendar-day rule as betting_scan's archive.
    _week_games has to include the games already played: when it listed only
    unplayed ones, a team's frozen rows were dropped as soon as its game was
    final (Weeks 9-15, put back by restore_weekly_rankings.py)."""
    if not weekly_rankings.get("available"):
        return
    week = weekly_rankings["ppr"]["week"]
    week_games = weekly_rankings["_week_games"]
    now = datetime.now(timezone.utc)
    started, awaiting_kickoff = set(), set()
    for r in week_games.iter_rows(named=True):
        if r["gameday"] <= now.date().isoformat():
            started.update((r["home_team"], r["away_team"]))
            if r["gametime"] and now < kickoff_utc(r["gameday"], r["gametime"]):
                awaiting_kickoff.update((r["home_team"], r["away_team"]))
    path = weekly_archive_path(UPCOMING_SEASON, week)
    existing = None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            existing = json.load(f)
    payload = {"season": UPCOMING_SEASON, "week": week, "start_score_version": (existing or {}).get("start_score_version", START_SCORE_VERSION),
               "locked_at": datetime.now(timezone.utc).isoformat(), "rankings": {}}
    for fmt in ("ppr", "standard"):
        payload["rankings"][fmt] = {}
        for pos in ROSTER_POS:
            old = (existing or {}).get("rankings", {}).get(fmt, {}).get(pos, [])
            payload["rankings"][fmt][pos] = merge_frozen_rows(old, weekly_rankings["_all_rows"][fmt][pos], started, awaiting_kickoff)
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(json_safe(payload), f, indent=1)
    print(f"  Froze week {week} rankings ({len(started)} teams already locked).")


def _head_to_head(order, points):
    """Across every pair of players, how often the one ranked higher outscored
    the other. 50% is a coin flip. Ties in either list don't count."""
    right = total = 0
    n = len(order)
    for i in range(n):
        for j in range(i + 1, n):
            if order[i] == order[j] or points[i] == points[j]:
                continue
            total += 1
            right += (order[i] > order[j]) == (points[i] > points[j])
    return round(right / total, 3) if total else None


def compute_weekly_accountability(stats, schedules):
    """Each frozen week's rankings against what happened: the Start Score, plain
    recent PPG and the FantasyPros weekly consensus, on the same players. A
    player whose team played but who didn't scores zero -- that's what starting
    him would have cost, and it's the only way injury news can earn credit."""
    paths = sorted(glob.glob(os.path.join(ARCHIVE_DIR, f"{UPCOMING_SEASON}-w*-weekly-rankings.json")))
    final = schedules.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("game_type") == "REG") & pl.col("result").is_not_null())
    played = {}
    for r in final.iter_rows(named=True):
        played.setdefault(r["week"], set()).update((r["home_team"], r["away_team"]))
    reg = stats.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("season_type") == "REG"))

    weeks = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            archived = json.load(f)
        week = archived["week"]
        teams = played.get(week, set())
        if not teams:
            continue
        now = reg.filter(pl.col("week") == week)
        out = {"week": week, "start_score_version": archived.get("start_score_version", "v1"), "by_format": {}}
        for fmt, col in (("ppr", "fpts_ppr"), ("standard", "fpts_standard")):
            actual = dict(zip(now["player_id"].to_list(), now[col].to_list()))
            by_pos = {}
            for pos in ROSTER_POS:
                rows = [x for x in archived["rankings"][fmt].get(pos, []) if x["team"] in teams]
                if len(rows) < 8:
                    continue
                top = RECEIPT_POOL[pos]
                worst_market = max((x["market_rank"] for x in rows if x.get("market_rank") is not None), default=None)
                market = lambda x: -(x["market_rank"] if x.get("market_rank") is not None else (worst_market or 0) + 1)
                pool = {x["player_id"]: x for key in (lambda x: x["start_score"], lambda x: x["recent_ppg"] or 0, market)
                        for x in sorted(rows, key=key, reverse=True)[:top]}
                pool = list(pool.values())
                points = [actual.get(x["player_id"], 0.0) for x in pool]
                score = [x["start_score"] for x in pool]
                recent = [x["recent_ppg"] or 0 for x in pool]
                by_pos[pos] = {
                    "players": len(pool),
                    "start_score": _head_to_head(score, points),
                    "recent_ppg": _head_to_head(recent, points),
                    "start_score_rho": _spearman(score, points),
                    "recent_ppg_rho": _spearman(recent, points),
                }
                if worst_market is not None:
                    ranks = [market(x) for x in pool]
                    by_pos[pos]["market"] = _head_to_head(ranks, points)
                    by_pos[pos]["market_rho"] = _spearman(ranks, points)
            out["by_format"][fmt] = by_pos
        # The streaming pick as published, against FantasyPros' top pick from the same pool.
        pool = [x for x in streaming_picks(archived["rankings"]["ppr"].get("DST", [])) if x["team"] in teams]
        if pool and any(x.get("rostered_pct") is not None for x in pool):
            scored = dict(zip(now["player_id"].to_list(), now["fpts_ppr"].to_list()))
            ours = max(pool, key=lambda x: x["start_score"])
            ranked = [x for x in pool if x.get("market_rank") is not None]
            fp = min(ranked, key=lambda x: x["market_rank"]) if ranked else None
            out["streaming"] = {
                "pick": ours["team"], "points": scored.get(ours["player_id"], 0.0),
                "fp_pick": fp["team"] if fp else None, "fp_points": scored.get(fp["player_id"], 0.0) if fp else None,
                "pool_average": round(sum(scored.get(x["player_id"], 0.0) for x in pool) / len(pool), 1),
            }
        weeks.append(out)
    if not weeks:
        return {"available": False, "note": "The weekly report card starts once a frozen week has been played."}

    def average(version, fmt):
        cells = {}
        for pos in ROSTER_POS:
            rows = [w["by_format"][fmt][pos] for w in weeks if pos in w["by_format"][fmt] and (version is None or w["start_score_version"] == version)]
            if rows:
                cells[pos] = {k: round(sum(r[k] for r in rows if r.get(k) is not None) / max(sum(1 for r in rows if r.get(k) is not None), 1), 3)
                              for k in ("start_score", "recent_ppg", "market", "start_score_rho", "recent_ppg_rho", "market_rho") if any(r.get(k) is not None for r in rows)}
                cells[pos]["weeks"] = len(rows)
        return cells

    versions = sorted({w["start_score_version"] for w in weeks})
    return {
        "available": True,
        "season": UPCOMING_SEASON,
        "weeks": weeks,
        "season_by_format": {fmt: average(None, fmt) for fmt in ("ppr", "standard")},
        "by_version": {v: {"weeks": [w["week"] for w in weeks if w["start_score_version"] == v],
                           **{fmt: average(v, fmt) for fmt in ("ppr", "standard")}} for v in versions},
    }


def load_weekly_consensus(raw_stats, teams, weekly, ready):
    """This week's FantasyPros positional consensus: {player_id: {rank, rostered}}.
    weekly, ready: from load_fantasypros_week. Until this week's ranks are out,
    every rank is None rather than last week's; roster shares aren't tied to a
    week, so they stay. Same id matching as load_market_consensus: crosswalk,
    kicker names, team names."""
    import nflreadpy as nfl

    if weekly.is_empty():
        return {}
    ids = nfl.load_ff_playerids().select(["fantasypros_id", "gsis_id"]).drop_nulls()
    by_fp = dict(zip(ids["fantasypros_id"].to_list(), ids["gsis_id"].to_list()))
    kickers = raw_stats.filter(pl.col("position") == "K").select(["player_id", "player_display_name"]).unique()
    by_kicker = {_normalize_name(n): i for i, n in zip(kickers["player_id"].to_list(), kickers["player_display_name"].to_list())}
    team_abbr = dict(zip(teams["team_name"].to_list(), teams["team_abbr"].to_list()))
    out = {}
    for r in weekly.iter_rows(named=True):
        if r["page_pos"] == "K":
            pid = by_kicker.get(_normalize_name(r["player_name"]))
        elif r["page_pos"] == "DST":
            abbr = team_abbr.get(r["player_name"])
            pid = f"{abbr}_DST" if abbr else None
        else:
            pid = by_fp.get(r["fantasypros_id"])
        if pid:
            out[pid] = {"rank": r["ecr"] if ready else None, "rostered": r["player_owned_avg"]}
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    raw_stats = load_cache("player_stats_weekly")
    team_stats = load_cache("team_stats")
    depth_charts = load_cache("depth_charts")
    schedules = load_cache("schedules")
    teams = load_cache("teams")
    rosters = load_cache("rosters")

    print(f"Loading live {UPCOMING_SEASON} player/team stats (in-season, empty until Week 1 kicks off)...")
    current_player_stats = load_current_season_player_stats(UPCOMING_SEASON, allow_empty=True)
    current_team_stats = load_current_season_team_stats(UPCOMING_SEASON, allow_empty=True)
    if current_player_stats is not None and not current_player_stats.is_empty():
        raw_stats = pl.concat([raw_stats, current_player_stats], how="diagonal_relaxed")
        print(f"  {current_player_stats.shape[0]} {UPCOMING_SEASON} player-weeks added")
    if current_team_stats is not None and not current_team_stats.is_empty():
        team_stats = pl.concat([team_stats, current_team_stats], how="diagonal_relaxed")
        print(f"  {current_team_stats.shape[0]} {UPCOMING_SEASON} team-weeks added")

    print("Building unified weekly fantasy points (QB/RB/WR/TE + K + DST)...")
    stats = pl.concat([build_skill_weekly(raw_stats), build_kicker_weekly(raw_stats), build_dst_weekly(team_stats, schedules)])
    print(f"  {stats.shape[0]} player-weeks across {stats['position'].n_unique()} positions")

    print("Computing O-line continuity...")
    oline_continuity = build_oline_continuity(depth_charts, RETRO_SEASON, UPCOMING_SEASON)
    print(f"  {len(oline_continuity)} teams")

    print("Computing D-line continuity (for DST rows)...")
    dline_continuity = build_oline_continuity(depth_charts, RETRO_SEASON, UPCOMING_SEASON, positions=DEFENSIVE_LINE_POS)
    print(f"  {len(dline_continuity)} teams")

    print("Computing head-coach continuity...")
    coach_continuity = build_coach_continuity(schedules, RETRO_SEASON, UPCOMING_SEASON)
    print(f"  {len(coach_continuity)} teams")

    print("Loading coordinator continuity (hand-maintained reference)...")
    coordinator_continuity = load_coordinator_continuity()
    print(f"  {sum(1 for k in coordinator_continuity if not k.startswith('_'))} teams")

    print("Loading market consensus (FantasyPros ECR via ffverse, incl. K/DST)...")
    try:
        market = load_market_consensus(raw_stats, teams)
        print(f"  {len(market)} players/teams matched")
    except Exception as e:
        print(f"  WARNING: market consensus unavailable ({e}), continuing without it")
        market = {}

    print("Computing current (2026) team per player, for traded/signed players...")
    current_team = build_current_team_lookup(rosters, UPCOMING_SEASON)
    print(f"  {len(current_team)} players")

    print("Computing Perfect Team retrospective...")
    # Last season's until this one's last regular-season game is final; then the page wraps this season up.
    perfect_team = compute_perfect_team(stats, UPCOMING_SEASON if compute_season_state(schedules)["season_over"] else RETRO_SEASON)

    print("Computing Draft Board...")
    draft_board = compute_draft_board(stats, oline_continuity, dline_continuity, coach_continuity, coordinator_continuity, market, current_team)

    print("Computing 2026 Dream Team (snake-draft simulation)...")
    dream_team = compute_dream_team(draft_board)

    print("Freezing preseason Draft Board + Dream Team snapshot, if Week 1 has started and not yet frozen...")
    freeze_preseason_board_if_needed(draft_board, dream_team, schedules)

    print("Computing Draft Board accountability (preseason rank vs. actual performance)...")
    accountability = compute_draft_board_accountability(stats, schedules)
    print(f"  available={accountability['available']}")

    print("Archiving Team of the Week for every completed 2026 week...")
    weeks_archived = archive_team_of_week(stats, schedules)
    print(f"  {len(weeks_archived)} week(s): {weeks_archived}")

    print("Computing season state (for the frontend's preseason/in-season pivot)...")
    season_state = compute_season_state(schedules)
    print(f"  {season_state}")

    print("Loading live 2026 injury reports...")
    injuries = load_current_season_injuries(UPCOMING_SEASON, allow_empty=True)

    print("Loading this week's FantasyPros consensus...")
    market_weekly, fantasypros_qbs, ready = {}, {}, False
    try:
        week = schedules.filter((pl.col("season") == UPCOMING_SEASON) & (pl.col("game_type") == "REG") & pl.col("home_score").is_null())["week"].min()
        weekly, ready = load_fantasypros_week(schedules, UPCOMING_SEASON, week)
        market_weekly = load_weekly_consensus(raw_stats, teams, weekly, ready)
        fantasypros_qbs = fantasypros_top_qbs(weekly) if ready else {}
        print(f"  {len(market_weekly)} players/teams matched; week {week} ranks {'are out' if ready else 'are not out yet, so left blank'}")
    except Exception as e:
        print(f"  WARNING: weekly consensus unavailable ({e}), continuing without it")
        ready = False

    print("Computing weekly start/sit rankings...")
    usage = raw_stats.select(["player_id", "season", "week", "season_type", "targets", "carries"])
    weekly_rankings = compute_weekly_rankings(stats, usage, schedules, injuries, current_team, rosters, depth_charts, market_weekly, fantasypros_qbs)
    weekly_rankings["fp_ranks_ready"] = ready  # fp_ranks.py starts another scan once they are
    print(f"  available={weekly_rankings['available']}")

    print("Freezing this week's rankings and grading finished weeks...")
    archive_weekly_rankings(weekly_rankings)
    weekly_accountability = compute_weekly_accountability(stats, schedules)
    print(f"  available={weekly_accountability['available']}")
    explorer = weekly_rankings.get("_explorer")
    weekly_rankings = {k: v for k, v in weekly_rankings.items() if not k.startswith("_")}

    print("Computing waiver wire watch (likely-undrafted players outperforming expectations)...")
    waiver_wire = compute_waiver_wire(stats, schedules, current_team)
    print(f"  available={waiver_wire['available']}")

    meta = {"generated_at": datetime.now(timezone.utc).isoformat()}

    with open(os.path.join(OUT_DIR, "perfect_team.json"), "w") as f:
        json.dump(json_safe({"meta": meta, **perfect_team}), f, indent=2)
    with open(os.path.join(OUT_DIR, "draft_board.json"), "w") as f:
        json.dump(json_safe({"meta": meta, **draft_board}), f, indent=2)
    with open(os.path.join(OUT_DIR, "dream_team.json"), "w") as f:
        json.dump(json_safe({"meta": meta, **dream_team}), f, indent=2)
    with open(os.path.join(OUT_DIR, "accountability.json"), "w") as f:
        json.dump(json_safe({"meta": meta, **accountability}), f, indent=2)
    with open(os.path.join(OUT_DIR, "season_state.json"), "w") as f:
        json.dump(json_safe({"meta": meta, **season_state}), f, indent=2)
    with open(os.path.join(OUT_DIR, "weekly_rankings.json"), "w") as f:
        json.dump(json_safe({"meta": meta, **weekly_rankings}), f, indent=2)
    if explorer:
        with open(os.path.join(OUT_DIR, "start_score_inputs.json"), "w") as f:
            json.dump(json_safe({"meta": meta, **explorer}), f, indent=1)
    with open(os.path.join(OUT_DIR, "weekly_accountability.json"), "w") as f:
        json.dump(json_safe({"meta": meta, **weekly_accountability}), f, indent=1)
    with open(os.path.join(OUT_DIR, "waiver_wire.json"), "w") as f:
        json.dump(json_safe({"meta": meta, **waiver_wire}), f, indent=2)

    print("Wrote perfect_team.json, draft_board.json, dream_team.json, accountability.json, season_state.json, weekly_rankings.json, and waiver_wire.json")


def load_current_season_player_stats(season, allow_empty=False):
    import nflreadpy as nfl

    try:
        return nfl.load_player_stats(seasons=[season])
    except Exception as e:
        if allow_empty:
            print(f"  no player_stats for {season} yet ({e}) -- expected before that season's games start")
            return None
        raise


def load_current_season_team_stats(season, allow_empty=False):
    import nflreadpy as nfl

    try:
        return nfl.load_team_stats(seasons=[season])
    except Exception as e:
        if allow_empty:
            print(f"  no team_stats for {season} yet ({e}) -- expected before that season's games start")
            return None
        raise


def load_current_season_injuries(season, allow_empty=False):
    import nflreadpy as nfl

    try:
        return nfl.load_injuries(seasons=[season])
    except Exception as e:
        if allow_empty:
            print(f"  no injuries for {season} yet ({e}) -- expected before that season's games start")
            return None
        raise


if __name__ == "__main__":
    main()
