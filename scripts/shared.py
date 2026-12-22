"""Shared helpers used by both fantasy_scan.py and betting_scan.py."""

import math
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import polars as pl

from fp_ranks import TEAM_CODES, covers_week

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "data_cache")
REF_DIR = os.path.join(BASE_DIR, "scripts", "reference")

OFFENSIVE_LINE_POS = ["LT", "LG", "C", "RG", "RT"]
DEFENSIVE_LINE_POS = ["LDE", "LDT", "NT", "RDT", "RDE"]


def json_safe(obj):
    """Recursively replace NaN/Infinity with None -- json.dump emits bare
    NaN/Infinity that browsers' JSON.parse rejects, and nflverse data has
    real NaNs (byes, unattempted stat categories, etc)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def ordinal(n):
    """1 -> "1st", 2 -> "2nd", 11 -> "11th", 21 -> "21st", 112 -> "112th"."""
    n = int(n)
    if 11 <= n % 100 <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def kickoff_utc(gameday, gametime):
    """nflverse lists kickoffs in US Eastern time."""
    return datetime.fromisoformat(f"{gameday}T{gametime}").replace(tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)


def load_cache(name):
    return pl.read_parquet(os.path.join(CACHE_DIR, f"{name}.parquet"))


def season_from_dt(dt_col):
    """NFL season year from a depth-chart snapshot timestamp (ISO string,
    e.g. "2026-03-14T07:32:09Z"): Jan/Feb belongs to the season that started
    the previous calendar year. Sliced as plain strings to sidestep polars'
    strict timezone-aware datetime parsing -- we only need year/month ints."""
    year = dt_col.str.slice(0, 4).cast(pl.Int32)
    month = dt_col.str.slice(5, 2).cast(pl.Int32)
    return pl.when(month <= 2).then(year - 1).otherwise(year)


REGULAR_STARTER_SHARE = 0.25  # share of a season's depth-chart snapshots listed as a starter that makes a "regular"


def build_oline_continuity(depth_charts, prior_season, current_season, positions=None):
    """Starter continuity for a position group (offensive line by default;
    pass positions=DEFENSIVE_LINE_POS for the defensive-line equivalent used
    by DST rows): the share of this season's current starters who were
    starters for the same team last season.

    "Last season's starters" is anyone who either finished that season in
    the starting group (its final depth chart) or was listed as a starter
    for at least REGULAR_STARTER_SHARE of its regular-season snapshots, at
    any position in the group. The final chart alone -- the original rule --
    is a single offseason snapshot: it counted a late-season fill-in as the
    starter and missed regulars who were hurt or had moved spots that day
    (GB read 40% with four of its five 2026 starters having started for GB
    in 2025). Matching is by player, so a guard who moves to tackle still
    counts as returning."""
    positions = positions or OFFENSIVE_LINE_POS
    dc = depth_charts.filter(pl.col("pos_abb").is_in(positions) & (pl.col("pos_rank") == 1)).with_columns(
        season_from_dt(pl.col("dt")).alias("season")
    )
    prior = dc.filter(pl.col("season") == prior_season)
    prior_latest = prior.group_by("team").agg(pl.col("dt").max().alias("dt"))
    prior_starters = prior.join(prior_latest, on=["team", "dt"], how="inner").select(["team", "pos_abb", "gsis_id"]).unique()

    # Regular season by date (2025+ snapshots carry no week/game_type): kickoff
    # month through Week 18, which always lands in the first days of January.
    reg = prior.filter((pl.col("dt") >= f"{prior_season}-09-01") & (pl.col("dt") < f"{prior_season + 1}-01-10"))
    snapshots = reg.group_by("team").agg(pl.col("dt").n_unique().alias("n"))
    regulars = (
        reg.drop_nulls("gsis_id")
        .group_by(["team", "gsis_id"]).agg(pl.col("dt").n_unique().alias("listed"))
        .join(snapshots, on="team")
        .filter(pl.col("listed") / pl.col("n") >= REGULAR_STARTER_SHARE)
    )

    current = dc.filter(pl.col("season") == current_season)
    current_latest = current.group_by("team").agg(pl.col("dt").max().alias("dt"))
    current_starters = current.join(current_latest, on=["team", "dt"], how="inner").select(["team", "pos_abb", "gsis_id"]).unique()

    result = {}
    for team in sorted(set(prior_starters["team"].to_list()) | set(current_starters["team"].to_list())):
        prior_ids = set(prior_starters.filter(pl.col("team") == team)["gsis_id"].drop_nulls().to_list())
        prior_ids |= set(regulars.filter(pl.col("team") == team)["gsis_id"].to_list())
        current_ids = set(current_starters.filter(pl.col("team") == team)["gsis_id"].drop_nulls().to_list())
        if not prior_ids or not current_ids:
            continue
        returning = prior_ids & current_ids
        result[team] = {
            "returning_starters": len(returning),
            "total_starters": len(current_ids),
            "continuity_pct": round(len(returning) / max(len(current_ids), 1), 3),
        }
    return result



# nflverse's rosters table alone uses a handful of team codes that its other
# tables (schedules, depth_charts, team_stats, the coordinator reference)
# don't -- normalize to the codes used everywhere else on the site so
# lookups keyed by those other tables (continuity, coordinators) still hit.
TEAM_CODE_ALIASES = {"AZ": "ARI", "OAK": "LV", "SD": "LAC", "STL": "LA"}


def build_current_team_lookup(rosters, season):
    """Most recent known team per player (by gsis_id) for a season -- picks
    up offseason trades/signings that a prior-season stat aggregation can't
    reflect (e.g. a player's 2025 stats are tagged with their 2025 team even
    after they sign elsewhere for 2026)."""
    snap = rosters.filter((pl.col("season") == season) & pl.col("gsis_id").is_not_null())
    latest = snap.group_by("gsis_id").agg(pl.col("week").max().alias("week"))
    current = snap.join(latest, on=["gsis_id", "week"], how="inner").unique(subset=["gsis_id"]).select(["gsis_id", "team"])
    return {
        gsis_id: TEAM_CODE_ALIASES.get(team, team)
        for gsis_id, team in zip(current["gsis_id"].to_list(), current["team"].to_list())
    }


def primary_coach(schedules, season):
    """Each team's primary coach for a season, by majority vote across that
    team's home/away games (handles the rare mid-season coaching change --
    the coach who ran the most games "wins," same as an interim coach who
    only had 2 games would lose to a fired coach who had 15)."""
    home = schedules.filter(pl.col("season") == season).select(pl.col("home_team").alias("team"), pl.col("home_coach").alias("coach"))
    away = schedules.filter(pl.col("season") == season).select(pl.col("away_team").alias("team"), pl.col("away_coach").alias("coach"))
    combined = pl.concat([home, away]).drop_nulls()
    if combined.is_empty():
        return {}
    counts = combined.group_by(["team", "coach"]).len().sort("len", descending=True)
    top = counts.group_by("team").first()
    return dict(zip(top["team"].to_list(), top["coach"].to_list()))


def build_coach_continuity(schedules, prior_season, current_season):
    prior_coach = primary_coach(schedules, prior_season)
    current_coach = primary_coach(schedules, current_season)
    result = {}
    for team in sorted(set(prior_coach) | set(current_coach)):
        c_prior = prior_coach.get(team)
        c_current = current_coach.get(team)
        result[team] = {
            "coach_prior": c_prior,
            "coach_current": c_current,
            "same_coach": bool(c_prior and c_current and c_prior == c_current),
        }
    return result


def build_former_coach_matchups(schedules, prior_season, current_season):
    """For each team whose prior_season coach left and is now coaching a
    DIFFERENT team this season, maps team -> {coach_name, now_with}. A
    caller checks former_coach.get(team, {}).get("now_with") == opponent to
    know whether THIS specific matchup is a former-coach game -- shared
    between betting_scan.py (a team-margin adjustment) and fantasy_scan.py
    (a team-wide skill-position bump), since both need the identical
    "who used to coach whom" fact, not two independently-computed copies."""
    prior_coach = primary_coach(schedules, prior_season)
    current_coach = primary_coach(schedules, current_season)
    current_team_by_coach = {v: k for k, v in current_coach.items()}
    result = {}
    for team, old_coach in prior_coach.items():
        if not old_coach:
            continue
        new_team = current_team_by_coach.get(old_coach)
        if new_team and new_team != team:
            result[team] = {"coach_name": old_coach, "now_with": new_team}
    return result


QB_OUT_STATUSES = {"Out", "Doubtful"}  # "Questionable" is a real coin-flip -- shown as a tag, not scored


def starting_qb_by_team(depth_charts, season):
    """Each team's current starting QB (gsis_id), from that team's most
    recent depth-chart snapshot this season -- same snapshot-latest pattern
    build_oline_continuity uses for O-line starters."""
    qb = depth_charts.filter((pl.col("pos_abb") == "QB") & (pl.col("pos_rank") == 1)).with_columns(
        season_from_dt(pl.col("dt")).alias("dc_season")
    )
    qb = qb.filter(pl.col("dc_season") == season)
    if qb.is_empty():
        return {}
    latest = qb.group_by("team").agg(pl.col("dt").max().alias("dt"))
    current = qb.join(latest, on=["team", "dt"], how="inner").unique(subset=["team"])
    return dict(zip(current["team"].to_list(), current["gsis_id"].to_list()))


def with_actual_starters(schedules, player_stats, season):
    """The schedule with `season`'s played games corrected to the QB who really
    started. nflverse's starter columns name the wrong man in 14 of 448
    team-games through 2026 Week 15 (NE's Maye in Week 12, which DeVito
    started). The named QB stands unless he never threw, ran or took a sack; then
    it's whoever had the most dropbacks. That matches the first QB to throw
    in all 448."""
    qbs = player_stats.filter((pl.col("season") == season) & (pl.col("season_type") == "REG") & (pl.col("position") == "QB"))
    played, leader = set(), {}
    for r in qbs.iter_rows(named=True):
        dropbacks = (r["attempts"] or 0) + (r["sacks_suffered"] or 0)
        if dropbacks + (r["carries"] or 0) > 0:
            played.add((r["week"], r["team"], r["player_id"]))
        if dropbacks > leader.get((r["week"], r["team"]), (0,))[0]:
            leader[(r["week"], r["team"])] = (dropbacks, r["player_id"], r["player_display_name"])

    fixes = []
    for r in schedules.filter((pl.col("season") == season) & (pl.col("game_type") == "REG") & pl.col("result").is_not_null()).iter_rows(named=True):
        for side in ("home", "away"):
            team = r[f"{side}_team"]
            top = leader.get((r["week"], team))
            if top and (r["week"], team, r[f"{side}_qb_id"]) not in played:
                fixes.append({"game_id": r["game_id"], "side": side, "qb_id": top[1], "qb_name": top[2]})
    for side in ("home", "away"):
        rows = [f for f in fixes if f["side"] == side]
        ids, names = {f["game_id"]: f["qb_id"] for f in rows}, {f["game_id"]: f["qb_name"] for f in rows}
        if rows:
            schedules = schedules.with_columns(
                pl.coalesce(pl.col("game_id").replace_strict(ids, default=None, return_dtype=pl.String), pl.col(f"{side}_qb_id")).alias(f"{side}_qb_id"),
                pl.coalesce(pl.col("game_id").replace_strict(names, default=None, return_dtype=pl.String), pl.col(f"{side}_qb_name")).alias(f"{side}_qb_name"),
            )
    return schedules


def live_qb_starters(schedules, depth_charts, season, week):
    """Each team's expected QB for an upcoming week: the starter the schedule
    names for that week, else the depth chart's QB1, else whoever started most
    recently. Checked against who took the first snap in 2026 Weeks 1-15 (448
    team-games), the schedule was right 434 times and the QB1 listed the day
    before kickoff 417, mostly missing on an injured starter still listed (LAC's
    Herbert in Week 12). The schedule misses too: it still names NE's Maye for
    Week 12, which DeVito started and the depth chart had right. nflverse may
    correct some names after a game, so 434 could flatter it. Both scans use
    this, so the two halves of the site name the same QB. Where the sources
    disagree, see qb_source_conflicts."""
    played = schedules.filter(
        (pl.col("season") == season) & (pl.col("game_type") == "REG") & (pl.col("week") < week) & pl.col("result").is_not_null()
    ).sort("week")
    starters = {}
    for r in played.iter_rows(named=True):
        for side in ("home", "away"):
            if r[f"{side}_qb_id"]:
                starters[r[f"{side}_team"]] = r[f"{side}_qb_id"]
    starters.update({t: qb for t, qb in starting_qb_by_team(depth_charts, season).items() if qb})
    named = schedules.filter((pl.col("season") == season) & (pl.col("game_type") == "REG") & (pl.col("week") == week))
    for r in named.iter_rows(named=True):
        for side in ("home", "away"):
            if r[f"{side}_qb_id"]:
                starters[r[f"{side}_team"]] = r[f"{side}_qb_id"]
    return starters


def load_fantasypros_week(schedules, season, week):
    """FantasyPros' weekly rankings, and whether they're this week's yet: (rows,
    ready). Until they are, the feed still holds last week's (fp_ranks.py)."""
    import nflreadpy as nfl

    opponents = {}
    for r in schedules.filter((pl.col("season") == season) & (pl.col("game_type") == "REG") & (pl.col("week") == week)).iter_rows(named=True):
        opponents[r["home_team"]], opponents[r["away_team"]] = r["away_team"], r["home_team"]
    weekly = nfl.load_ff_rankings(type="week").filter(pl.col("page_pos").is_in(["QB", "RB", "WR", "TE", "K", "DST"]))
    return weekly, covers_week(zip(weekly["team"].to_list(), weekly["player_opponent_id"].to_list()), opponents)


def fantasypros_top_qbs(weekly):
    """FantasyPros' highest-ranked QB on each team: {team: (gsis_id, name)}.
    weekly: this week's rows from load_fantasypros_week."""
    import nflreadpy as nfl

    ids = nfl.load_ff_playerids().select(["fantasypros_id", "gsis_id"]).drop_nulls()
    by_fp = dict(zip(ids["fantasypros_id"].to_list(), ids["gsis_id"].to_list()))
    top = {}
    for r in weekly.filter(pl.col("page_pos") == "QB").sort("ecr").iter_rows(named=True):
        top.setdefault(TEAM_CODES.get(r["team"], r["team"]), (by_fp.get(r["fantasypros_id"]), r["player_name"]))
    return {t: qb for t, qb in top.items() if qb[0]}


def qb_source_conflicts(schedules, depth_charts, season, week, fantasypros=None):
    """Teams whose starter this week depends on which source you ask:
    {team: {"starter", "starter_id", "other", "other_id", "source"}}. The starter
    is live_qb_starters' answer; the other is the QB the depth chart lists or,
    if that agrees, the one FantasyPros ranks highest (fantasypros:
    fantasypros_top_qbs). In 2026 Weeks 1-15 the schedule was right in 25 of
    its 35 disagreements with the depth chart, and in 2 of the 6 where only
    FantasyPros differed; where schedule and depth chart agreed they were right
    in 409 of 413. Display only: it moves neither the margin nor the Start Score."""
    starters = live_qb_starters(schedules, depth_charts, season, week)
    listed = starting_qb_by_team(depth_charts, season)
    qbs = depth_charts.filter((pl.col("pos_abb") == "QB") & pl.col("gsis_id").is_not_null()).sort("dt")
    names = dict(zip(qbs["gsis_id"].to_list(), qbs["player_name"].to_list()))
    conflicts = {}
    for r in schedules.filter((pl.col("season") == season) & (pl.col("game_type") == "REG") & (pl.col("week") == week)).iter_rows(named=True):
        for side in ("home", "away"):
            team = r[f"{side}_team"]
            if r[f"{side}_qb_id"]:
                names[r[f"{side}_qb_id"]] = r[f"{side}_qb_name"]
            starter = starters.get(team)
            if not starter:
                continue
            other, source = listed.get(team), "depth chart"
            if not other or other == starter:
                (other, name), source = (fantasypros or {}).get(team, (None, None)), "FantasyPros"
                if not other or other == starter:
                    continue
                names.setdefault(other, name)
            conflicts[team] = {
                "starter": names.get(starter, "the listed starter"), "starter_id": starter,
                "other": names.get(other, "someone else"), "other_id": other, "source": source,
            }
    return conflicts


def qb_conflict_text(team, conflict):
    """The one sentence both scans use for an uncertain starter."""
    c = conflict
    if c["source"] == "depth chart":
        return f"{team}'s starting QB is uncertain: the schedule names {c['starter']}, the depth chart {c['other']}."
    return f"{team}'s starting QB is uncertain: {c['starter']} is listed to start, but FantasyPros ranks {c['other']} higher."


def build_qb_injury_flags(depth_charts, injuries, season, week, rosters=None):
    """Flags a team's starting QB as a real game-time question when the
    NFL's own official weekly injury report lists them Out or Doubtful --
    the standard, free signal sportsbooks and fantasy platforms already key
    off, available well before a player is ever formally placed on IR.
    Shared between betting_scan.py (a team-margin adjustment) and
    fantasy_scan.py (a WR/TE ripple penalty), since both need the identical
    "is this team's starter really playing" fact.

    Optional rosters fallback: the weekly injury report only covers players
    still tracked on it -- a starter formally moved to Reserve (nflverse's
    umbrella "RES" status, covering IR/PUP/NFI/Suspended) often drops off
    that report entirely, even though the depth chart may not yet show a
    new starter. When rosters is given, also flags a starter whose most
    recent roster status this season is "RES", even if they're absent from
    this week's injury report -- confirmed this bit us for Jaxson Dart
    (2026 wk3): a likely season-ending injury that hadn't yet produced a
    weekly report entry."""
    starters = starting_qb_by_team(depth_charts, season)
    if not starters:
        return {}

    status_by_id = {}
    if injuries is not None and not injuries.is_empty():
        wk = injuries.filter((pl.col("season") == season) & (pl.col("week") == week))
        if not wk.is_empty():
            status_by_id = dict(zip(wk["gsis_id"].to_list(), wk["report_status"].to_list()))

    reserve_ids = set()
    if rosters is not None:
        snap = rosters.filter((pl.col("season") == season) & pl.col("gsis_id").is_not_null())
        if not snap.is_empty():
            latest = snap.group_by("gsis_id").agg(pl.col("week").max().alias("week"))
            current = snap.join(latest, on=["gsis_id", "week"], how="inner")
            reserve_ids = set(current.filter(pl.col("status") == "RES")["gsis_id"].to_list())

    flags = {}
    for team, gsis_id in starters.items():
        status = status_by_id.get(gsis_id)
        if status in QB_OUT_STATUSES:
            flags[team] = {"gsis_id": gsis_id, "status": status}
        elif gsis_id in reserve_ids:
            flags[team] = {"gsis_id": gsis_id, "status": "Reserve"}
    return flags
