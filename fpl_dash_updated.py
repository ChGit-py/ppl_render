"""
Fantasy Premier League Analytics Dashboard
Track Defensive Contributions, Expected Metrics, and Value Picks
"""

# Render's free plan has 512 MB. Left alone, Linux gives each thread its own
# pool of memory and rarely takes back what's freed, so the app grew with every
# refresh until it was stopped. Two shared pools, and big blocks handed straight
# back, keep it level. Set before anything else loads; does nothing on a Mac.
import ctypes
try:
    _LIBC = ctypes.CDLL('libc.so.6')
    _LIBC.mallopt(-8, 2)              # M_ARENA_MAX
    _LIBC.mallopt(-3, 256 * 1024)     # M_MMAP_THRESHOLD
except (OSError, AttributeError):
    _LIBC = None

import requests
import pandas as pd
import numpy as np
import dash
from dash import Dash, html, dcc, dash_table, callback, Output, Input, State, ctx, clientside_callback, ALL, no_update
from dash.exceptions import PreventUpdate
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import io
import json
import itertools
import re
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import pickle
import os
import pulp

# =============================================================================
# DATA FETCHING
# =============================================================================

FPL_BASE_URL = "https://fantasy.premierleague.com/api"


def release_memory(label=None):
    """Hand freed memory back to the system. With a label, also clear out
    anything unused and log what the app is using, for Render's logs."""
    if label:
        gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except AttributeError:
            pass
    if label:
        try:
            with open('/proc/self/status') as f:
                mb = {k: int(v.split()[0]) // 1024 for k, v in (ln.split(':', 1) for ln in f) if k in ('VmRSS', 'VmHWM')}
            print(f"  Memory after {label}: {mb['VmRSS']} MB (most so far {mb['VmHWM']} MB)")
        except (OSError, KeyError, ValueError):
            pass


def adaptive_min_minutes(base, gw_elapsed):
    """
    Season-aware minutes threshold: early in the season nobody can have the
    minutes a mid-season filter assumes (after GW1 the maximum is ~90, so a
    450-minute default filters out the entire league). Ramp at ~60 useful
    minutes per elapsed GW, floored at 45, capped at the mid-season value.
    Reaches base=200 by GW4 and base=450 by GW8.
    """
    if not gw_elapsed or gw_elapsed <= 0:
        return base  # pre-season: carried full-season stats, keep full filter
    return min(base, max(45, int(gw_elapsed) * 60))


def fetch_bootstrap_data():
    response = requests.get(f"{FPL_BASE_URL}/bootstrap-static/")
    response.raise_for_status()
    return response.json()


def fetch_fixtures():
    """Fetch all fixtures for the season."""
    response = requests.get(f"{FPL_BASE_URL}/fixtures/")
    response.raise_for_status()
    return response.json()


# =============================================================================
# SEASON CONFIG — derived from the API instead of hardcoded
# =============================================================================
#
# The FPL API added a `game_config` block for 2026/27. It exposes:
#   game_config.settings.static_content_url  -> ".../plfpl-production/2026_27/"
#   game_config.scoring                      -> full points table by position
#
# We read the season label, the player-photo path and the set of positions that
# actually earn Defensive Contribution points from there, rather than hardcoding.
#
# NOTE: the DefCon *thresholds* (10 for DEF, 12 for MID/FWD) are still NOT in
# the API anywhere. They remain hardcoded below — this is the only defcon value
# that has to be maintained by hand.

DEFCON_THRESHOLDS = {'DEF': 10, 'MID': 12, 'FWD': 12}

# Fallbacks, used only if the API drops a field we depend on.
_FALLBACK_SEASON_LABEL = '2026/27'
_FALLBACK_PHOTO_PREFIX = 'premierleague26'

# Optional escape hatch: set FPL_PHOTO_PREFIX in the environment (e.g. on
# Render) to force a bucket without redeploying code, if the PL CDN moves.
_PHOTO_PREFIX_OVERRIDE = os.environ.get('FPL_PHOTO_PREFIX', '').strip()

# Shown when every candidate URL 404s, so a missing headshot degrades to a
# neutral silhouette rather than the browser's broken-image icon.
PHOTO_PLACEHOLDER = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 110 140'>"
    "<rect width='110' height='140' rx='8' fill='%23efeaf3'/>"
    "<circle cx='55' cy='54' r='23' fill='%23cabdd5'/>"
    "<path d='M16 140c0-24 17-41 39-41s39 17 39 41z' fill='%23cabdd5'/>"
    "</svg>"
)


def _photo_templates(prefix):
    """
    Ordered candidate URL templates for a given season prefix.

    The PL CDN has used several layouts over the years and does not always have
    the new season's bucket populated on day one, so we try in order rather than
    betting the UI on a single guess:
      1. this season's bucket        premierleague26/.../{code}.png
      2. last season's bucket        premierleague25/.../{code}.png
      3. the legacy unversioned path premierleague/.../p{code}.png
    """
    base = "https://resources.premierleague.com"
    templates = []
    if _PHOTO_PREFIX_OVERRIDE:
        templates.append(f"{base}/{_PHOTO_PREFIX_OVERRIDE}/photos/players/110x140/{{code}}.png")
    templates.append(f"{base}/{prefix}/photos/players/110x140/{{code}}.png")
    try:
        prev = f"premierleague{int(prefix.replace('premierleague', '')) - 1:02d}"
        templates.append(f"{base}/{prev}/photos/players/110x140/{{code}}.png")
    except (TypeError, ValueError):
        pass
    templates.append(f"{base}/premierleague/photos/players/110x140/p{{code}}.png")
    # De-duplicate, preserving order
    return list(dict.fromkeys(templates))


SEASON = {
    'label': _FALLBACK_SEASON_LABEL,
    'photo_base': f"https://resources.premierleague.com/{_FALLBACK_PHOTO_PREFIX}/photos/players/110x140/",
    'photo_templates': _photo_templates(_FALLBACK_PHOTO_PREFIX),
    'thresholds': dict(DEFCON_THRESHOLDS),
    'defcon_positions': sorted(DEFCON_THRESHOLDS),
    'positions': ['GKP', 'DEF', 'MID', 'FWD'],
    'outfield_positions': ['DEF', 'MID', 'FWD'],
}


def build_season_config(data):
    """
    Populate the module-level SEASON dict from the bootstrap payload.

    Called once at the top of every core refresh so a season rollover is picked
    up automatically rather than needing a code edit.
    """
    cfg = data.get('game_config', {}) or {}

    # --- Season label, e.g. "2026_27" -> "2026/27" ---
    static_url = (cfg.get('settings', {}) or {}).get('static_content_url', '') or ''
    season_slug = ''
    for part in static_url.rstrip('/').split('/'):
        if len(part) == 7 and part[:4].isdigit() and part[4] == '_':
            season_slug = part
            break
    if season_slug:
        start_year, end_yy = season_slug.split('_')
        SEASON['label'] = f"{start_year}/{end_yy}"
        # Photo bucket follows the season start year: 2026/27 -> premierleague26
        _prefix = f"premierleague{start_year[2:]}"
        SEASON['photo_base'] = (
            f"https://resources.premierleague.com/{_prefix}/photos/players/110x140/"
        )
        SEASON['photo_templates'] = _photo_templates(_prefix)

    # --- Positions, straight from element_types ---
    pos_short = [p['singular_name_short'] for p in data.get('element_types', [])]
    if pos_short:
        SEASON['positions'] = pos_short
        SEASON['outfield_positions'] = [p for p in pos_short if p != 'GKP']

    # --- Which positions actually earn DefCon points ---
    # 2026/27 scoring: {"DEF": 2, "MID": 2, "FWD": 2, "GKP": 0}
    dc_scoring = (cfg.get('scoring', {}) or {}).get('defensive_contribution')
    if isinstance(dc_scoring, dict):
        earners = [p for p, pts in dc_scoring.items() if pts and p in pos_short]
        if earners:
            SEASON['defcon_positions'] = sorted(earners)
            SEASON['thresholds'] = {
                p: DEFCON_THRESHOLDS.get(p, 12) for p in earners
            }

    print(f"  Player photos: {SEASON['photo_templates'][0]}")
    print(f"  Season config: {SEASON['label']} | "
          f"defcon positions {SEASON['defcon_positions']} | "
          f"thresholds {SEASON['thresholds']}")
    return SEASON


def _photo_code(player_or_code):
    """
    Resolve the numeric asset id. Prefers the element's `photo` field (which is
    what FPL itself builds image URLs from, e.g. "223094.jpg") and falls back to
    `code`. They are currently identical, but `photo` is the authoritative one.
    """
    value = player_or_code
    if hasattr(player_or_code, 'get'):
        value = player_or_code.get('photo') or player_or_code.get('code')
    if value is None:
        return None
    try:
        return int(str(value).split('.')[0])
    except (TypeError, ValueError):
        return None


def player_photo_candidates(player_or_code):
    """Ordered list of headshot URLs to try, ending in the local placeholder."""
    code = _photo_code(player_or_code)
    if code is None:
        return [PHOTO_PLACEHOLDER]
    urls = [t.format(code=code) for t in SEASON['photo_templates']]
    urls.append(PHOTO_PLACEHOLDER)
    return urls


def player_photo_url(player_or_code):
    """First-choice headshot URL. Kept for callers that just want a string."""
    return player_photo_candidates(player_or_code)[0]


def player_photo_img(player_or_code, style=None, **kwargs):
    """
    An <img> that walks its fallback list client-side if the CDN 404s.
    The remaining candidates ride along in data-fallbacks; a delegated error
    handler in index_string advances through them.
    """
    urls = player_photo_candidates(player_or_code)
    return html.Img(
        src=urls[0],
        className='player-photo',
        style=style or {},
        **{'data-fallbacks': '||'.join(urls[1:])},
        **kwargs
    )


def calculate_fixture_difficulty(fixtures, teams_df, current_gw, num_gameweeks=None):
    """
    Calculate average fixture difficulty for each team over remaining season fixtures.
    If num_gameweeks is None, uses all remaining fixtures in the season.
    Returns dict of team_id -> {fixtures: [...], avg_fdr: float}
    """
    # Get upcoming gameweeks - all remaining if num_gameweeks is None
    if num_gameweeks is None:
        upcoming_fixtures = [f for f in fixtures if f.get('event') is not None and f['event'] > current_gw]
    else:
        upcoming_gws = list(range(current_gw + 1, current_gw + num_gameweeks + 1))
        upcoming_fixtures = [f for f in fixtures if f.get('event') in upcoming_gws]

    # Build team fixture data
    team_fixtures = {}

    for team_id in teams_df['id'].unique():
        team_name = teams_df[teams_df['id'] == team_id]['name'].values[0]
        team_fixtures[team_id] = {
            'team_name': team_name,
            'fixtures': [],
            'fdr_values': [],
            'opponents': []
        }

    for fixture in upcoming_fixtures:
        home_team = fixture['team_h']
        away_team = fixture['team_a']
        gw = fixture['event']

        home_fdr = fixture.get('team_h_difficulty', 3)
        away_fdr = fixture.get('team_a_difficulty', 3)

        home_name = teams_df[teams_df['id'] == home_team]['name'].values[0] if home_team in teams_df[
            'id'].values else 'Unknown'
        away_name = teams_df[teams_df['id'] == away_team]['name'].values[0] if away_team in teams_df[
            'id'].values else 'Unknown'

        # Home team's fixture
        if home_team in team_fixtures:
            team_fixtures[home_team]['fixtures'].append({
                'gw': gw,
                'opponent': away_name,
                'venue': 'H',
                'fdr': home_fdr
            })
            team_fixtures[home_team]['fdr_values'].append(home_fdr)
            team_fixtures[home_team]['opponents'].append(f"{away_name} (H)")

        # Away team's fixture
        if away_team in team_fixtures:
            team_fixtures[away_team]['fixtures'].append({
                'gw': gw,
                'opponent': home_name,
                'venue': 'A',
                'fdr': away_fdr
            })
            team_fixtures[away_team]['fdr_values'].append(away_fdr)
            team_fixtures[away_team]['opponents'].append(f"{home_name} (A)")

    # Calculate averages
    for team_id in team_fixtures:
        fdr_values = team_fixtures[team_id]['fdr_values']
        team_fixtures[team_id]['avg_fdr'] = sum(fdr_values) / len(fdr_values) if fdr_values else 3.0
        team_fixtures[team_id]['fixture_count'] = len(fdr_values)
        # Create fixture string for display
        team_fixtures[team_id]['fixture_string'] = ', '.join(team_fixtures[team_id]['opponents'])

    return team_fixtures


def fetch_player_summary(player_id):
    """Full element-summary payload: this-season history AND past seasons."""
    try:
        response = requests.get(f"{FPL_BASE_URL}/element-summary/{player_id}/", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Error fetching player {player_id}: {e}")
        return {}


def fetch_player_history(player_id):
    """Fetch individual player's match-by-match history."""
    return fetch_player_summary(player_id).get('history', []) or []


def _previous_season_label():
    """'2026/27' -> '2025/26' (FPL's history_past season_name format)."""
    try:
        y = int(str(SEASON.get('label', ''))[:4])
    except (TypeError, ValueError):
        return None
    return f"{y - 1}/{str(y)[2:]}"


def extract_last_season_prior(summary):
    """
    Per-90 attacking prior from LAST season in an element-summary payload.
    Only trusted with 900+ minutes (10 full games) — below that, last season
    is itself noise and the price / position prior is safer. history_past
    only lists Premier League seasons, so for a player who spent last season
    elsewhere its latest entry can be two or more years old; that is not
    used.
    Returns {'xg90', 'xa90', 'mins'} or None.
    """
    past = summary.get('history_past') or []
    if not past:
        return None
    last = past[-1]
    prev = _previous_season_label()
    if prev and last.get('season_name') and last.get('season_name') != prev:
        return None
    try:
        mins = float(last.get('minutes') or 0)
        if mins < 900:
            return None
        xg = float(last.get('expected_goals') or 0)
        xa = float(last.get('expected_assists') or 0)
        if xg == 0 and xa == 0:
            return None  # xG columns absent for that season
        return {'xg90': round(xg / mins * 90, 3),
                'xa90': round(xa / mins * 90, 3),
                'mins': int(mins)}
    except (TypeError, ValueError):
        return None


def round_owner_counts(history):
    """{gameweek: (managers owning him at that deadline, price £m)} from a
    player's FPL match history ('selected' and 'value'). A blank week has no
    row, so no entry."""
    out = {}
    for r in history or []:
        rnd, sel = r.get('round'), r.get('selected')
        if rnd is None or sel is None:
            continue
        val = r.get('value')
        out[int(rnd)] = (int(sel), float(val) / 10.0 if val is not None else None)
    return out


def apply_deadline_deltas(df_active, deadline_owners, bootstrap_data, total_managers):
    """Ownership and price change since the last deadline (the current
    gameweek's), as own_delta_dl / price_delta_dl, plus a short description
    of the basis. Exact where the player's FPL history gives his owners at
    that deadline: ownership now minus owners at the deadline over the
    managers playing that gameweek (FPL's ranked_count, so teams created
    since don't skew it). Otherwise net transfers since the deadline over
    all managers, and FPL's price change this gameweek."""
    events = (bootstrap_data or {}).get('events') or []
    cur = next((e for e in events if e.get('is_current')), None)
    tm = max(int(total_managers or 0), 1)
    own_tx = (pd.to_numeric(df_active.get('net_transfers_gw'), errors='coerce').fillna(0) / tm * 100)
    price_tx = pd.to_numeric(df_active.get('cost_change_event'), errors='coerce') / 10.0
    df_active['own_delta_dl'] = own_tx.round(2)
    df_active['price_delta_dl'] = price_tx.round(1)
    if not cur:
        return "this gameweek"
    gw = int(cur['id'])
    managers_then = int(cur.get('ranked_count') or 0) or tm
    snaps = {int(pid): v for pid, v in (deadline_owners or {}).items()
             if v and v[0] == gw}
    if snaps:
        sel = df_active['id'].map(lambda i: (snaps.get(int(i)) or (None, None, None))[1])
        val = df_active['id'].map(lambda i: (snaps.get(int(i)) or (None, None, None))[2])
        own_exact = df_active['ownership'] - pd.to_numeric(sel, errors='coerce') / managers_then * 100
        price_exact = df_active['price'] - pd.to_numeric(val, errors='coerce')
        df_active['own_delta_dl'] = own_exact.round(2).fillna(df_active['own_delta_dl'])
        df_active['price_delta_dl'] = price_exact.round(1).fillna(df_active['price_delta_dl'])
    dl = _to_utc_naive(cur.get('deadline_time'))
    when = f" ({dl:%a %d %b})" if dl else ""
    return f"the GW{gw} deadline{when}"


def calculate_bonus_consistency(player_ids, player_thresholds, min_minutes=1, keep_history=()):
    """
    Defensive-contribution hit rate: how often a player actually banks the
    2 DEFCON points (10+ for DEF, 12+ for MID/FWD in a single match).

    MINUTES FILTER — was 60, now 1 (any appearance).
    The 60-minute cutoff was borrowed from clean sheets, where FPL really
    does require 60 minutes. Defensive contribution has NO such rule: hit
    the threshold in 40 minutes off the bench and the points are yours. So
    the old filter applied a scoring rule that does not exist for this stat,
    and silently deleted whole appearances from the denominator — a player
    with three games and one short outing was displayed as 2 games.

    Worse, it biased upward. A short appearance is far more likely to be a
    miss (fewer minutes, fewer defensive actions), so filtering at 60 removed
    misses preferentially and left the hits. Every hit rate in the table was
    too high, and those rates feed p_hit in the projection engine.

    `appearances` and `starts_60` are returned alongside so the split between
    "played" and "played a full game" stays visible rather than hidden inside
    the denominator.
    """
    results = {}
    priors = {}
    keep_history = set(keep_history or ())   # histories returned under '_history'

    def process_player(player_id):
        summary = fetch_player_summary(player_id)
        prior = extract_last_season_prior(summary)
        history = summary.get('history', []) or []
        if not history:
            return player_id, None, prior
        # Start rate for every player fetched here, not just the captain
        # candidates whose histories are kept later (no extra API calls)
        mins_sec = minutes_security_one(history)
        # Owners and price at each deadline (for "since the deadline" deltas)
        round_owners = round_owner_counts(history)

        # Every appearance is an opportunity — DEFCON points carry no
        # minutes requirement, unlike clean sheets.
        qualifying_games = [g for g in history if (g.get('minutes') or 0) >= min_minutes]

        if not qualifying_games:
            out = {'minutes_sec': mins_sec, 'round_owners': round_owners}
            if player_id in keep_history:
                out['_history'] = history
            return player_id, out, prior

        # Count games hitting bonus threshold (position-aware)
        threshold = player_thresholds.get(player_id, 10)
        bonus_games = [g for g in qualifying_games if g.get('defensive_contribution', 0) >= threshold]

        # Calculate stats
        defcon_values = [g.get('defensive_contribution', 0) for g in qualifying_games]
        total_mins = sum((g.get('minutes') or 0) for g in qualifying_games)

        # Full-90 games are the clean sample for "would he hit it if he
        # started", which is what the projection needs — the engine applies
        # minutes risk separately via p60.
        full_games = [g for g in qualifying_games if (g.get('minutes') or 0) >= 60]
        full_hits = [g for g in full_games if g.get('defensive_contribution', 0) >= threshold]
        _mean = (sum(defcon_values) / len(defcon_values)) if defcon_values else 0.0
        _var = (sum((v - _mean) ** 2 for v in defcon_values) / (len(defcon_values) - 1)
                ) if len(defcon_values) > 1 else 0.0

        stats = {
            'qualifying_games': len(qualifying_games),
            'appearances': len(qualifying_games),
            'starts_60': len(full_games),
            'bonus_games_60': len(full_hits),
            'defcon_per_90_games': (sum(defcon_values) / total_mins * 90) if total_mins > 0 else 0,
            'defcon_var': _var,
            'bonus_games': len(bonus_games),
            'hit_rate': (len(bonus_games) / len(qualifying_games)) * 100 if qualifying_games else 0,
            'avg_defcon': sum(defcon_values) / len(defcon_values) if defcon_values else 0,
            'max_defcon': max(defcon_values) if defcon_values else 0,
            'min_defcon': min(defcon_values) if defcon_values else 0,
            'threshold': threshold,
            'minutes_sec': mins_sec,
            'round_owners': round_owners,
        }
        if player_id in keep_history:
            stats['_history'] = history
        return player_id, stats, prior

    # Use threading for faster fetching (capped at 8 to limit memory on free tier)
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_player, pid): pid for pid in player_ids}
        for future in as_completed(futures):
            player_id, stats, prior = future.result()
            if stats:
                results[player_id] = stats
            if prior:
                priors[player_id] = prior

    return results, priors


def fetch_player_history_batch(player_ids, max_workers=8):
    """
    Fetch match-by-match history for multiple players in parallel.
    Returns dict of player_id -> list of match dicts.
    """
    results = {}

    def _fetch(pid):
        return pid, fetch_player_history(pid)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_fetch, pid): pid for pid in player_ids}
        for future in as_completed(futures):
            pid, history = future.result()
            if history:
                results[pid] = history
    return results


# =============================================================================
# MY SQUAD: TEAM ENTRY & PICKS FETCHING
# =============================================================================

def fetch_team_entry(team_id):
    """Fetch manager entry data: name, overall rank, bank, team value, total points."""
    try:
        response = requests.get(f"{FPL_BASE_URL}/entry/{team_id}/", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Error fetching team entry {team_id}: {e}")
        return None


def fetch_team_picks(team_id, gw, planning=False):
    """Fetch a manager's 15 picks for a specific gameweek. Inside a page
    callback wrapped with `with_pending`, the manager's own not-yet-public
    transfers and captain for the coming gameweek are applied on top.
    planning: the squad you'll have next week. That differs only after a Free
    Hit, whose squad lasts one gameweek and then goes back to the one before."""
    data = _fetch_picks_raw(team_id, gw)
    if data is None:
        return None
    pending = _pending_for(team_id)
    if pending and int(gw) != int((DATA.get('current_gw') or {}).get('id') or -1):
        pending = None
    if (planning or pending) and data.get('active_chip') == 'freehit' and int(gw) > 1:
        data = _fetch_picks_raw(team_id, int(gw) - 1) or data
    if pending:
        data = apply_pending_picks(data, pending, _base_selling_prices(team_id, data))
    return data


def _fetch_picks_raw(team_id, gw):
    """A manager's picks for a gameweek exactly as FPL publishes them."""
    try:
        response = requests.get(f"{FPL_BASE_URL}/entry/{team_id}/event/{gw}/picks/", timeout=10)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"Error fetching picks for team {team_id}, GW {gw}: {e}")
        return None
    return data


def _base_selling_prices(team_id, picks_data):
    """{player id: selling price in £m} for a published squad, or {}."""
    try:
        df_all = DATA.get('df')
        ids = [int(q['element']) for q in picks_data.get('picks') or []]
        sq = df_all[df_all['id'].isin(ids)]
        return {i: v[0] for i, v in estimate_selling_prices(
            sq, fetch_entry_transfers(team_id), fetch_entry_chips(team_id)).items()}
    except Exception as e:
        print(f"  Selling prices unavailable (non-fatal): {e}")
        return {}


# --- This week's transfers -----------------------------------------------------
# FPL hides a manager's transfers and captain for the coming gameweek until
# its deadline, so public data shows the team as it stood at the last one.
# The manager can enter what they've done on My Squad; it's kept in their
# browser (the 'pending-transfers' store) and applied wherever a page loads
# their team, until the deadline passes. Pages opt in with @with_pending and
# a final State('pending-transfers', 'data').
import functools
import threading as _threading
_PENDING_TLS = _threading.local()


def with_pending(fn):
    """Callback decorator: the last argument is the pending-transfers store;
    it's made visible to fetch_team_picks for the length of the call."""
    @functools.wraps(fn)
    def wrapper(*args):
        *rest, pending = args
        _PENDING_TLS.value = pending
        try:
            return fn(*rest)
        finally:
            _PENDING_TLS.value = None
    return wrapper


def pending_is_live(p):
    """Entered for the gameweek still to come, and that deadline not passed."""
    if not p or not (p.get('moves') or p.get('captain')):
        return False
    nxt = DATA.get('next_gw_num')
    cur = (DATA.get('current_gw') or {}).get('id')
    return bool(nxt) and p.get('gw') == nxt and (cur is None or int(cur) == int(nxt) - 1)


def _pending_for(team_id):
    p = getattr(_PENDING_TLS, 'value', None)
    try:
        return p if pending_is_live(p) and int(p.get('team_id') or 0) == int(team_id) else None
    except (TypeError, ValueError):
        return None


def apply_pending_picks(picks_data, pending, sell=None):
    """The squad for the coming gameweek: each pending move swaps the player
    in the same slot, last week's chip and multipliers are reset (captain x2),
    the chosen captain is applied and the bank moves by what the sale brings
    in (`sell`, {id: selling price}; current prices where it's missing)."""
    import copy
    d = copy.deepcopy(picks_data)
    picks = d.get('picks') or []
    df_all = DATA.get('df')
    price = (dict(zip(df_all['id'].astype(int), df_all['price'].astype(float)))
             if df_all is not None and not df_all.empty else {})
    done, spend, bought = 0, 0.0, set()
    for out_id, in_id in pending.get('moves') or []:
        pk = next((q for q in picks if int(q['element']) == int(out_id)), None)
        if pk is None or any(int(q['element']) == int(in_id) for q in picks):
            continue
        pk['element'] = int(in_id)
        now_out = price.get(int(out_id), 0.0)
        # (a player bought in an earlier entered move sells for today's price)
        spend += price.get(int(in_id), 0.0) - (now_out if int(out_id) in bought else
                                               float((sell or {}).get(int(out_id), now_out)))
        bought.add(int(in_id))
        done += 1
    cap = next((q for q in picks if q.get('is_captain')), None)
    want = pending.get('captain')
    if want and any(int(q['element']) == int(want) for q in picks):
        for q in picks:
            if int(q['element']) == int(want):
                if q.get('is_vice_captain') and cap is not None:
                    cap['is_vice_captain'] = True
                q['is_captain'], q['is_vice_captain'] = True, False
            elif q.get('is_captain'):
                q['is_captain'] = False
    for q in picks:
        q['multiplier'] = (2 if q.get('is_captain') else 1) if int(q.get('position', 99)) <= 11 else 0
    d['active_chip'] = None
    eh = d.setdefault('entry_history', {}) or {}
    if eh.get('bank') is not None:
        eh['bank'] = int(round(float(eh['bank']) - spend * 10))
    d['_pending'] = {'moves': done, 'entered': len(pending.get('moves') or []), 'captain': bool(want), 'gw': pending.get('gw')}
    return d


def pending_note_for(team_id):
    """One line saying the team shown includes the user's own changes, or None."""
    p = _pending_for(team_id) if team_id else None
    if not p:
        return None
    n = len(p.get('moves') or [])
    bits = ([f"{n} transfer{'s' if n != 1 else ''}"] if n else []) + (["your captain change"] if p.get('captain') else [])
    return html.P(f"Includes {' and '.join(bits)} you added for GW{p.get('gw')}. These clear themselves at the "
                  f"deadline.", className='pending-note')


# --- Free transfers, worked out from the public history ------------------------
FT_AUTO = 'auto'


def free_transfers_from_history(history, next_gw):
    """Free transfers a manager has for `next_gw`, before any made for it, or
    None. One more each week up to the cap; a Wildcard or Free Hit week leaves
    the count as it was. Each week's published transfers and hits also show how
    many were free, which corrects the count (e.g. after a one-off top-up)."""
    rows = {int(r['event']): r for r in (history or {}).get('current') or [] if r.get('event')}
    if not rows or not next_gw or max(rows) != int(next_gw) - 1:
        return None
    chips = {int(c['event']): c.get('name') for c in (history or {}).get('chips') or [] if c.get('event')}
    first = min(rows)
    ft = 1                                       # the first week is unlimited
    for g in range(first + 1, int(next_gw)):
        r = rows.get(g) or {}
        if chips.get(g) in ('wildcard', 'freehit'):
            continue
        made = int(r.get('event_transfers') or 0)
        hits = int(r.get('event_transfers_cost') or 0) // HIT_COST
        ft = made - hits if hits else max(ft, made)
        ft = min(max(ft - made, 0) + 1, MAX_FREE_TRANSFERS)
    return ft


def ft_choice_for(choice, next_gw):
    """What the free transfers box means for `next_gw`: FT_AUTO or a number.
    The box is saved as {'gw', 'n'}, and a number set for an earlier gameweek
    no longer counts."""
    if isinstance(choice, dict):
        choice = choice.get('n') if next_gw and choice.get('gw') == next_gw else FT_AUTO
    return FT_AUTO if choice in (None, '', FT_AUTO) else int(choice)


def resolve_free_transfers(team_id, choice, next_gw, moves_made=None):
    """{'start', 'left', 'made', 'known', 'auto'}: this gameweek's free
    transfers. `choice` is the page's box: FT_AUTO, or a number the user set
    for the week before any transfers. Moves already added come off it."""
    p = _pending_for(team_id)
    made = len((p or {}).get('moves') or []) if moves_made is None else int(moves_made)
    choice = ft_choice_for(choice, next_gw)
    auto = choice == FT_AUTO
    start = free_transfers_from_history(fetch_entry_history(team_id), next_gw) if auto else int(choice)
    known = start is not None
    start = 1 if start is None else min(max(start, 0), MAX_FREE_TRANSFERS)
    return {'start': start, 'left': max(start - made, 0), 'made': made, 'known': known, 'auto': auto}


# =============================================================================
# MINI-LEAGUE RIVAL INTELLIGENCE
# =============================================================================

RIVALS_MAX_ENTRIES = 20  # keep API load and memory bounded for big leagues


def fetch_league_standings(league_id, max_entries=RIVALS_MAX_ENTRIES, page=1):
    """
    Standings for any classic mini-league. Returns (league_name, entries)
    where entries is a list of dicts (entry, entry_name, player_name, rank,
    total, event_total), capped at max_entries by rank. FPL lists 50 to a page.
    """
    try:
        r = requests.get(
            f"{FPL_BASE_URL}/leagues-classic/{int(league_id)}/standings/",
            params={'page_standings': page} if page > 1 else None, timeout=15)
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        print(f"Error fetching league {league_id}: {e}")
        return None, []
    name = (payload.get('league') or {}).get('name', f'League {league_id}')
    results = ((payload.get('standings') or {}).get('results') or [])
    if results:
        entries = [{
            'entry': e['entry'], 'entry_name': e.get('entry_name', ''),
            'player_name': e.get('player_name', ''), 'rank': e.get('rank'),
            'total': e.get('total', 0), 'event_total': e.get('event_total', 0),
        } for e in results[:max_entries]]
        return name, entries

    # Pre-season (and brand-new leagues): the API returns an EMPTY standings
    # list until a gameweek has completed — members are listed under
    # new_entries instead, with names split into first/last and no rank yet.
    newbies = ((payload.get('new_entries') or {}).get('results') or [])
    entries = [{
        'entry': e['entry'], 'entry_name': e.get('entry_name', ''),
        'player_name': (f"{e.get('player_first_name', '')} "
                        f"{e.get('player_last_name', '')}").strip(),
        'rank': None, 'total': 0, 'event_total': 0,
    } for e in newbies[:max_entries]]
    return name, entries


def fetch_entry_history(entry_id):
    """Season history: per-gameweek points, overall rank, transfers, chips."""
    try:
        r = requests.get(f"{FPL_BASE_URL}/entry/{int(entry_id)}/history/", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"Error fetching history for entry {entry_id}: {e}")
        return None


def build_rank_card(history, overall_rank):
    """
    Overall rank with an interactive sparkline of every gameweek so far.
    Better ranks plot higher, so the line rises when you climb. Hover a
    point for that week's rank and points.
    """
    rows = [r for r in ((history or {}).get('current') or []) if r.get('overall_rank')]
    last_gw = rows[-1]['event'] if rows else None
    delta = None
    if len(rows) >= 2:
        moved = rows[-2]['overall_rank'] - rows[-1]['overall_rank']
        delta = html.Span(f"{'up' if moved >= 0 else 'down'} {abs(moved):,}",
                          style={'color': '#00ff87' if moved >= 0 else '#ff5c93', 'fontWeight': '700'})
    best = min(rows, key=lambda r: r['overall_rank']) if rows else None

    spark = None
    if len(rows) >= 2:
        fig = go.Figure(go.Scatter(
            x=[r['event'] for r in rows], y=[r['overall_rank'] for r in rows],
            mode='lines+markers',
            line=dict(color='#00ff87', width=3, shape='spline', smoothing=0.6),
            marker=dict(size=7, color='#04f5ff', line=dict(width=0)),
            customdata=[[r.get('points', 0), r.get('rank') or 0] for r in rows],
            hovertemplate=('GW%{x}<br>Overall rank %{y:,}<br>%{customdata[0]} pts '
                           '(GW rank %{customdata[1]:,})<extra></extra>')))
        fig.update_layout(
            height=90, margin=dict(l=4, r=4, t=6, b=4),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False,
            xaxis=dict(visible=False, fixedrange=True),
            yaxis=dict(visible=False, fixedrange=True, autorange='reversed'),
            hoverlabel=dict(bgcolor='#ffffff', font=dict(color='#37003c', family=FONT_FAMILY)))
        spark = dcc.Graph(figure=fig, config={'displayModeBar': False},
                          style={'height': '90px', 'width': '100%'})

    return html.Div([
        html.Div([
            html.Div("Overall rank", style={'fontSize': '14px', 'color': 'rgba(255,255,255,0.75)',
                                            'fontWeight': '600'}),
            html.Div(f"{overall_rank:,}" if overall_rank else '\u2014',
                     style={'fontSize': '44px', 'fontWeight': '800', 'lineHeight': '1.05',
                            'color': '#ffffff', 'letterSpacing': '-0.02em'}),
            html.Div([f"After GW{last_gw}" if last_gw else '', ' | ' if delta is not None else '',
                      delta if delta is not None else ''],
                     style={'fontSize': '14px', 'color': 'rgba(255,255,255,0.85)'}),
            html.Div(f"Season best {best['overall_rank']:,} (GW{best['event']})" if best else '',
                     style={'fontSize': '13px', 'color': 'rgba(255,255,255,0.6)', 'marginTop': '2px'}),
        ], style={'display': 'flex', 'flexDirection': 'column', 'gap': '4px', 'flex': '0 1 auto'}),
        html.Div(spark, style={'flex': '1 1 220px', 'minWidth': '180px', 'alignSelf': 'center'}),
    ], style={'background': COLORS['primary'], 'borderRadius': '6px', 'padding': '22px 24px',
              'marginBottom': '20px', 'display': 'flex', 'gap': '24px', 'flexWrap': 'wrap',
              'alignItems': 'center', 'backgroundImage':
                  '#37003c'})


def fetch_entry_transfers(entry_id):
    """Every transfer a manager has made this season (public endpoint)."""
    try:
        r = requests.get(f"{FPL_BASE_URL}/entry/{int(entry_id)}/transfers/", timeout=10)
        r.raise_for_status()
        return r.json() or []
    except Exception as e:
        print(f"Error fetching transfers for entry {entry_id}: {e}")
        return []


def estimate_selling_prices(squad_df, transfers, chips_used):
    """
    Selling price for each player, rebuilt from public data.

    The public picks endpoint has no prices at all (they only come from the
    logged-in /my-team/ endpoint), which is why this column read £0.0m. FPL's
    rule: you keep half of any rise, rounded DOWN to the nearest £0.1m; a
    fall comes off in full. The purchase price is the cost on your last
    transfer in for that player; players you've had since your first squad
    were bought at their season-start price. Free Hit transfers are skipped
    because those squads revert. Returns {player_id: (selling, purchase)}.
    """
    fh_gws = {c.get('event') for c in (chips_used or []) if c.get('name') == 'freehit'}
    bought = {}
    for t in sorted(transfers or [], key=lambda t: t.get('time') or ''):
        if t.get('event') in fh_gws:
            continue
        bought[t['element_in']] = int(t['element_in_cost'])          # tenths of £1m
    # Players bought in this week's (not yet public) transfers cost today's price
    _p = getattr(_PENDING_TLS, 'value', None)
    just_in = {int(i) for _, i in (_p.get('moves') or [])} if pending_is_live(_p) else set()
    out = {}
    for _, r in squad_df.iterrows():
        now = int(round(float(r['price']) * 10))
        start = now - int(round(float(r.get('cost_change_start', 0) or 0) * 10))
        buy = now if int(r['id']) in just_in else bought.get(int(r['id']), start)
        sell = buy + (now - buy) // 2 if now > buy else now
        out[int(r['id'])] = (sell / 10, buy / 10)
    return out


def fetch_entry_chips(entry_id):
    """Chips a manager has already played: list of {name, event}."""
    try:
        r = requests.get(f"{FPL_BASE_URL}/entry/{entry_id}/history/", timeout=10)
        r.raise_for_status()
        return r.json().get('chips', []) or []
    except Exception as e:
        print(f"Error fetching history for entry {entry_id}: {e}")
        return []


def summarise_chip_usage(bootstrap_data):
    """
    SEASON-TO-DATE chip usage across the whole game, from bootstrap-static.

    Each event carries `chip_plays` — plays in THAT gameweek only. The Home
    tab was reading the current gameweek's figures and calling it chip usage,
    which is a weekly snapshot, not a season total. Summing across every
    event gives the cumulative number, and `total_players` is the denominator.

    Note on percentages: with two chip sets per season a manager can play the
    same chip twice, so a share can legitimately exceed the share of managers.
    Read it as plays per team, not as a proportion of teams.

    Returns {'total_players': int, 'rows': [{chip, played, pct}], 'gws': int}.
    """
    if not bootstrap_data:
        return {'total_players': 0, 'rows': [], 'gws': 0}

    totals, gws = Counter(), 0
    for ev in bootstrap_data.get('events', []) or []:
        plays = ev.get('chip_plays') or []
        if plays:
            gws += 1
        for c in plays:
            name = c.get('chip_name')
            if name:
                totals[name] += int(c.get('num_played') or 0)

    total_players = int(bootstrap_data.get('total_players') or 0)
    rows = []
    for name, played in totals.most_common():
        rows.append({
            'chip': chip_name_map.get(name, name),
            'raw_name': name,
            'played': played,
            'pct': round(played / total_players * 100, 1) if total_players else 0.0,
        })
    return {'total_players': total_players, 'rows': rows, 'gws': gws}


def chip_windows(bootstrap_data, current_gw_num):
    """
    Start/stop gameweek for each chip in the CURRENT half of the season.

    Read from bootstrap-static's `chips` array (start_event / stop_event) so
    the two-set structure and any mid-season change are picked up without a
    code edit. Falls back to a 1-19 / 20-38 split if the array is absent.
    """
    windows = {}
    for c in (bootstrap_data or {}).get('chips', []) or []:
        nm = c.get('name') or c.get('chip_name')
        se, ee = c.get('start_event'), c.get('stop_event')
        if nm and se and ee:
            # keep the window that contains, or next follows, the current GW
            prev = windows.get(nm)
            if prev is None or (ee >= current_gw_num and ee < prev[1]):
                windows[nm] = (int(se), int(ee))
    if not windows:
        half = (1, 19) if current_gw_num <= 19 else (20, 38)
        for nm in ('wildcard', 'freehit', 'bboost', '3xc'):
            windows[nm] = half
    return windows


def summarise_league_chips(snapshots, entries, bootstrap_data, current_gw_num, my_id=None):
    """
    Who in YOUR league still holds each chip — the version that affects rank.

    Global usage tells you nothing about your position: a mini-league is
    scored in gaps, so what matters is whether the people above you can
    answer your Free Hit in a blank, not whether 4.7% of the game has used
    one. A rival who has already burned Free Hit is defenceless that week and
    your chip becomes a swing rather than a like-for-like.

    Returns (summary_rows, matrix_rows) — per-chip availability counts, and a
    per-manager grid of held vs spent-in-GW.
    """
    chips = ['wildcard', 'freehit', 'bboost', '3xc']
    windows = chip_windows(bootstrap_data, current_gw_num)

    matrix, held_counts = [], {c: 0 for c in chips}
    for e in entries:
        snap = snapshots.get(e['entry'])
        row = {'manager': e['player_name'] + (' (you)' if my_id and e['entry'] == my_id else ''),
               'rank': e['rank']}
        used = (snap or {}).get('chips_used') or []
        for c in chips:
            lo, hi = windows.get(c, (1, 38))
            played_in_window = [u for u in used
                                if u.get('name') == c and lo <= (u.get('event') or 0) <= hi]
            if played_in_window:
                row[c] = f"GW{played_in_window[-1]['event']}"
            else:
                row[c] = 'held'
                held_counts[c] += 1
        matrix.append(row)

    n = max(len(entries), 1)
    summary = [{
        'chip': chip_name_map.get(c, c),
        'held': held_counts[c],
        'spent': n - held_counts[c],
        'held_pct': round(held_counts[c] / n * 100, 1),
        'window': f"GW{windows.get(c, (1, 38))[0]}-{windows.get(c, (1, 38))[1]}",
    } for c in chips]
    return summary, matrix


def fetch_rival_snapshots(entries, gw, max_workers=8):
    """
    For each league entry, fetch current-GW picks and chip history in
    parallel. Returns dict entry_id -> {picks, entry_history, active_chip,
    chips_used}. Entries whose picks fail (e.g. joined late) are skipped.
    """
    snapshots = {}

    def _one(entry_id):
        picks_data = fetch_team_picks(entry_id, gw)
        chips = fetch_entry_chips(entry_id)
        return entry_id, picks_data, chips

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_one, e['entry']) for e in entries]
        for future in as_completed(futures):
            entry_id, picks_data, chips = future.result()
            if picks_data and 'picks' in picks_data:
                snapshots[entry_id] = {
                    'picks': picks_data['picks'],
                    'entry_history': picks_data.get('entry_history', {}) or {},
                    'active_chip': picks_data.get('active_chip'),
                    'chips_used': chips,
                }
    return snapshots


def build_league_ownership(snapshots):
    """
    Per-player league-effective-ownership from pick multipliers across all
    sampled squads, plus a plain owner count. Returns (eo_pct, owner_count)
    dicts keyed by player id. Same EO definition as the top-managers sampling:
    bench 0, start 1, captain 2, TC 3 — so a player captained by half the
    league carries more swing than one benched by half of it.
    """
    eo = Counter()
    owners = Counter()
    n = len(snapshots)
    if n == 0:
        return {}, {}
    for snap in snapshots.values():
        for pk in snap['picks']:
            eo[pk['element']] += pk.get('multiplier', 1)
            owners[pk['element']] += 1
    return ({pid: round(v / n * 100, 1) for pid, v in eo.items()},
            dict(owners))


# =============================================================================
# CHIP PLANNER — per-gameweek squad projection
# =============================================================================

def build_gw_fixture_lookup(fixtures_data, teams_df, gws, xg_ledger=None, odds_lambdas=None,
                            ratings=None):
    """
    For each gameweek in `gws`, per team: fixture count, average
    attack/defence difficulty (1-5), the team's attacking goal environment
    (for display), the PLAYER fixture multiplier (opponent + venue relative
    to the team's average fixture), and how the clean-sheet and
    goals-conceded outlook compares with an average opponent. Uses the same
    xG ledger and market prices as the main projection so the chip planner
    and the Proj column price fixtures with one model. Returns
    {gw: {team_id: {'count', 'att_fdr', 'def_fdr', 'att_env', 'fix_mult',
    'cs_ratio', 'gc_ratio', 'opp'}}}.
    """
    lookup = {}
    for gw in gws:
        per_gw = calculate_custom_fdr(fixtures_data, teams_df,
                                      anchor_gw=gw - 1, num_gameweeks=1, ratings=ratings)
        env_gw = calculate_goal_environment(fixtures_data, teams_df, anchor_gw=gw - 1, num_gws=1,
                                            odds_lambdas=odds_lambdas, xg_ledger=xg_ledger,
                                            ratings=ratings)
        cs_gw = calculate_expected_clean_sheets(fixtures_data, teams_df, anchor_gw=gw - 1,
                                                num_gws=1, odds_lambdas=odds_lambdas,
                                                xg_ledger=xg_ledger, ratings=ratings)
        counts = Counter()
        for f in fixtures_data:
            if f.get('event') == gw:
                counts[f['team_h']] += 1
                counts[f['team_a']] += 1
        lookup[gw] = {}
        for tid in set(list(per_gw.keys()) + list(counts.keys()) + list(env_gw.keys())):
            v = per_gw.get(tid, {})
            e = env_gw.get(tid, {})
            c = cs_gw.get(tid, {})
            cs_n = c.get('cs_prob_neutral') or 0
            gp_n = c.get('gc_pen_neutral') or 0
            lookup[gw][tid] = {
                'count': counts.get(tid, 0),
                'att_fdr': (v.get('att_fdr') if v.get('att_fdr') is not None else 3.0),
                'def_fdr': (v.get('def_fdr') if v.get('def_fdr') is not None else 3.0),
                'att_env': e.get('att_env_avg', 1.0),
                'fix_mult': e.get('fix_mult_avg', 1.0),
                # This week's defensive outlook relative to an average opponent
                'cs_ratio': ((c.get('avg_cs_prob') or 0) / 100.0 / cs_n) if cs_n > 0 and c.get('count') else 1.0,
                'gc_ratio': (c['gc_pen_avg'] / gp_n) if gp_n > 0 and c.get('gc_pen_avg') else 1.0,
                'opp': (f"{e.get('opp_next', '')} ({e.get('venue_next', '')})"
                        if e.get('opp_next') else ''),
            }
    return lookup


# Parts of the neutral per-match projection that fixtures move (see
# compute_expected_points): attack (goals + assists), clean sheet, goals
# conceded, and everything else (appearance, DEFCON, saves, bonus).
NB_PARTS = ('nb_att', 'nb_cs', 'nb_gc', 'nb_other')


def project_player_gw(parts, position, team_id, gw_lookup_for_gw, avail=1.0):
    """
    One player's projected points in one specific future GW: each part of
    the neutral per-match base scaled by that GW's fixture — attack by the
    player fixture multiplier, clean sheets and goals conceded by how this
    opponent compares with an average one, the rest unscaled — then
    multiplied by fixture count (0 for a blank, 2 for a double).

    `parts` is a mapping with the NB_PARTS keys, priced as fully available;
    `avail` is his availability that week (see weekly_availability). A bare
    number (an old neutral total) is scaled as a whole, the previous
    behaviour.
    """
    info = gw_lookup_for_gw.get(team_id)
    if not info or info['count'] == 0:
        return 0.0
    att = float(np.clip(info.get('fix_mult', 1.0) or 1.0, *ATT_ENV_CLIP))
    if not hasattr(parts, 'get'):
        mult = (FDR_STEP_RATIO ** (3.0 - info['def_fdr'])
                if position in ('GKP', 'DEF') else att)
        return round(float(parts or 0) * mult * info['count'], 2)
    per_match = (_part(parts, 'nb_other') + _part(parts, 'nb_att') * att
                 + _part(parts, 'nb_cs') * info.get('cs_ratio', 1.0)
                 + _part(parts, 'nb_gc') * info.get('gc_ratio', 1.0))
    return round(per_match * info['count'] * float(avail if avail is not None else 1.0), 2)


def _part(parts, key):
    v = parts.get(key, 0.0)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if np.isnan(v) else v


def avail_col_for_week(week_index):
    """Column holding a player's availability `week_index` weeks ahead
    (1 = the GW being planned), or None beyond the tracked horizon."""
    return f'avail_w{week_index}' if 1 <= week_index <= AVAIL_WEEKS else None


def project_pool_for_gw(pool, gw_lookup_for_gw, avail_col=None):
    """
    Vectorised version of project_player_gw across a whole player frame —
    the Free Hit optimiser has to price every player in the game for every
    gameweek in the horizon, which is far too many scalar calls.

    `pool` needs columns: team plus the NB_PARTS columns (or, as a fallback,
    position + neutral_base); `avail_col` names that week's availability
    column. Returns a Series.
    """
    info = lambda t, k, d: (gw_lookup_for_gw.get(t) or {}).get(k, d)
    counts = pool['team'].map(lambda t: info(t, 'count', 0))
    fix = pool['team'].map(lambda t: info(t, 'fix_mult', 1.0) or 1.0).astype(float).clip(*ATT_ENV_CLIP)
    if all(c in pool.columns for c in NB_PARTS):
        num = lambda c: pd.to_numeric(pool[c], errors='coerce').fillna(0.0)
        cs_r = pool['team'].map(lambda t: info(t, 'cs_ratio', 1.0)).astype(float)
        gc_r = pool['team'].map(lambda t: info(t, 'gc_ratio', 1.0)).astype(float)
        per_match = (num('nb_other') + num('nb_att') * fix
                     + num('nb_cs') * cs_r + num('nb_gc') * gc_r)
        wk = (pd.to_numeric(pool[avail_col], errors='coerce').fillna(1.0)
              if avail_col and avail_col in pool.columns else 1.0)
        return (per_match * counts * wk).clip(lower=0)
    def_fdr = pool['team'].map(lambda t: info(t, 'def_fdr', 3.0)).astype(float)
    is_def_unit = pool['position'].isin(['GKP', 'DEF'])
    mult = np.where(is_def_unit, FDR_STEP_RATIO ** (3.0 - def_fdr), fix)
    return (pool['neutral_base'].fillna(0) * mult * counts).clip(lower=0)


FORMATIONS = ((3, 4, 3), (3, 5, 2), (4, 3, 3), (4, 4, 2),
              (4, 5, 1), (5, 3, 2), (5, 4, 1))
SQUAD_QUOTA = {'GKP': 2, 'DEF': 5, 'MID': 5, 'FWD': 3}


def optimise_free_hit_xi(pool, budget, max_per_club=3, pool_depth=60):
    """
    Best formation-legal XI buildable from the WHOLE player pool for one
    gameweek, inside `budget` and the 3-per-club limit.

    BENCH POLICY: on a Free Hit the bench is filler that should never play,
    so the four bench slots are reserved at the ABSOLUTE cheapest prices in
    the game that satisfy the squad quota for the formation being tried, and
    every remaining penny goes into the XI. (Autosubs do still fire on a
    Free Hit, so a 4.0m bench is a deliberate trade: maximum XI strength in
    exchange for no cover if a starter is a surprise omission.)

    METHOD — price-penalty (Lagrangian) search, then a polish pass.
    The previous version seeded the cheapest legal XI and took the single
    best affordable swap until none improved. That can never buy a premium:
    affording one usually needs TWO simultaneous downgrades, and a
    one-at-a-time search cannot see that move, so it converged on a flat
    mid-priced team every time. Scoring players on (proj - lambda x price)
    and binary-searching lambda until spend meets budget weighs the whole
    team's trade-offs at once, so premiums enter whenever they genuinely
    earn their cost. A short single-swap polish then spends any change left.

    Returns (best_total, best_xi_list, meta) where meta carries xi_spend,
    bench_reserve and formation.
    """
    need = ['position', 'team', 'price', 'proj_gw']
    if pool is None or pool.empty or any(c not in pool.columns for c in need):
        return 0.0, [], {}

    p = pool[pool['proj_gw'].notna() & pool['price'].notna()].copy()
    if p.empty:
        return 0.0, [], {}

    # Bench reserve comes from the FULL pool (cheapest bodies in the game),
    # not from a projection-ranked shortlist.
    cheap_by_pos = {pos: sorted(p[p['position'] == pos]['price'].tolist())
                    for pos in ('GKP', 'DEF', 'MID', 'FWD')}

    def _reserve_for(slots):
        if not cheap_by_pos['GKP']:
            return None
        total = cheap_by_pos['GKP'][0]           # the second keeper
        for pos in ('DEF', 'MID', 'FWD'):
            spare = SQUAD_QUOTA[pos] - slots[pos]
            if spare:
                prices = cheap_by_pos[pos]
                if len(prices) < spare:
                    return None
                total += sum(prices[:spare])
        return round(total, 1)

    cands = {}
    for pos in ('GKP', 'DEF', 'MID', 'FWD'):
        sub = p[p['position'] == pos]
        if sub.empty:
            return 0.0, [], {}
        keep = pd.concat([sub.nlargest(pool_depth, 'proj_gw'),
                          sub.nsmallest(10, 'price')]).drop_duplicates(subset='id')
        cands[pos] = keep.to_dict('records')

    def _greedy(lam, slots, xi_budget):
        """Best XI at a given price penalty: one global pass, respecting
        positional slots and the club cap."""
        allc = [r for pos in slots for r in cands[pos]]
        allc.sort(key=lambda r: -(r['proj_gw'] - lam * r['price']))
        filled = {pos: 0 for pos in slots}
        club, xi, spend = Counter(), [], 0.0
        for r in allc:
            pos = r['position']
            if filled.get(pos, 0) >= slots.get(pos, 0):
                continue
            if club[r['team']] >= max_per_club:
                continue
            xi.append(r); spend += r['price']; club[r['team']] += 1; filled[pos] += 1
            if len(xi) == 11:
                break
        if len(xi) < 11:
            return None
        return xi, round(spend, 1), club

    best_total, best_xi, best_meta = 0.0, [], {}
    formation_table = []   # every shape's score, not just the winner's

    for n_def, n_mid, n_fwd in FORMATIONS:
        slots = {'GKP': 1, 'DEF': n_def, 'MID': n_mid, 'FWD': n_fwd}
        reserve = _reserve_for(slots)
        if reserve is None:
            continue
        xi_budget = budget - reserve
        if xi_budget <= 0:
            continue

        # Binary search the price penalty. lam=0 buys the best XI regardless
        # of cost (usually over budget); a high lam buys the cheapest.
        lo, hi, found = 0.0, 8.0, None
        r0 = _greedy(0.0, slots, xi_budget)
        if r0 and r0[1] <= xi_budget:
            found = r0                       # everything affordable outright
        else:
            for _ in range(40):
                mid = (lo + hi) / 2.0
                res = _greedy(mid, slots, xi_budget)
                if res and res[1] <= xi_budget:
                    found = res
                    hi = mid                 # cheaper than needed: relax
                else:
                    lo = mid                 # still too dear: penalise harder
        if not found:
            continue

        xi, spend, club = found
        xi = list(xi)
        chosen = {r['id'] for r in xi}

        # Polish: spend leftover change on single upgrades.
        for _ in range(25):
            best_swap, best_gain = None, 1e-9
            for i, out_p in enumerate(xi):
                for in_p in cands[out_p['position']]:
                    if in_p['id'] in chosen:
                        continue
                    cost = spend - out_p['price'] + in_p['price']
                    if cost > xi_budget:
                        continue
                    if in_p['team'] != out_p['team'] and club[in_p['team']] >= max_per_club:
                        continue
                    gain = in_p['proj_gw'] - out_p['proj_gw']
                    if gain > best_gain:
                        best_gain, best_swap = gain, (i, in_p, round(cost, 1))
            if best_swap is None:
                break
            i, in_p, cost = best_swap
            out_p = xi[i]
            club[out_p['team']] -= 1; club[in_p['team']] += 1
            chosen.discard(out_p['id']); chosen.add(in_p['id'])
            xi[i] = in_p; spend = cost

        total = sum(r['proj_gw'] for r in xi)
        formation_table.append({'formation': f"{n_def}-{n_mid}-{n_fwd}",
                                'total': round(total, 1),
                                'xi_spend': round(spend, 1),
                                'bench_reserve': reserve})
        if total > best_total:
            best_total, best_xi = total, list(xi)
            best_meta = {'xi_spend': round(spend, 1), 'bench_reserve': reserve,
                         'formation': f"{n_def}-{n_mid}-{n_fwd}"}

    # The margin over the runner-up is the point of returning all of these.
    # A 0.3-pt win means the shape is arbitrary and you should pick whichever
    # you prefer for reasons the optimiser can't see (ceiling, rotation risk,
    # a rival's squad). A 6-pt win is a real read on that week's fixtures.
    formation_table.sort(key=lambda r: -r['total'])
    if best_meta:
        best_meta['formation_table'] = formation_table
        best_meta['margin'] = (round(formation_table[0]['total'] - formation_table[1]['total'], 1)
                               if len(formation_table) > 1 else 0.0)

    return round(best_total, 1), best_xi, best_meta


def pick_best_xi(players):
    """
    Formation-legal best XI from a 15-man squad list of dicts with keys
    position and proj: exactly 1 GKP, 3-5 DEF, 2-5 MID, 1-3 FWD, 11 total.
    Greedy: satisfy minimums with the best available, then fill by
    projection within positional maximums. Returns (xi, bench) lists.
    """
    by_pos = {pos: sorted([p for p in players if p['position'] == pos],
                          key=lambda x: -x['proj'])
              for pos in ('GKP', 'DEF', 'MID', 'FWD')}

    xi = (by_pos['GKP'][:1] + by_pos['DEF'][:3] +
          by_pos['MID'][:2] + by_pos['FWD'][:1])
    chosen = {id(p) for p in xi}
    maxima = {'GKP': 1, 'DEF': 5, 'MID': 5, 'FWD': 3}

    pool = sorted([p for p in players if id(p) not in chosen],
                  key=lambda x: -x['proj'])
    for p in pool:
        if len(xi) >= 11:
            break
        pos_count = sum(1 for q in xi if q['position'] == p['position'])
        if pos_count < maxima[p['position']]:
            xi.append(p)
            chosen.add(id(p))

    bench = [p for p in players if id(p) not in chosen]
    return xi, bench


def get_squad_fixture_flags(team_ids, fixtures_data, current_gw_num, num_gws=5):
    """
    For each team_id, return a string listing any BGW/DGW in the next N GWs.
    Returns dict of team_id -> flag string (e.g. 'GW32: BGW, GW34: DGW')
    """
    upcoming_gws = list(range(current_gw_num + 1, current_gw_num + num_gws + 1))
    result = {}
    for tid in team_ids:
        flags = []
        for gw in upcoming_gws:
            count = sum(
                1 for f in fixtures_data
                if f.get('event') == gw and (f['team_h'] == tid or f['team_a'] == tid)
            )
            if count == 0:
                flags.append(f'GW{gw}: BGW')
            elif count >= 2:
                flags.append(f'GW{gw}: DGW')
        result[tid] = ', '.join(flags) if flags else ''
    return result


# =============================================================================
# RANK GAINS: CAPTAIN & TRANSFER HELPER FUNCTIONS
# =============================================================================

def calculate_home_away_splits(player_histories):
    """
    From match-by-match history, compute home/away PPG for each player.
    Returns dict of player_id -> {home_ppg, away_ppg, home_games, away_games}
    """
    splits = {}
    for pid, matches in player_histories.items():
        home_pts = [m['total_points'] for m in matches if m.get('was_home') and m.get('minutes', 0) >= 60]
        away_pts = [m['total_points'] for m in matches if not m.get('was_home') and m.get('minutes', 0) >= 60]

        splits[pid] = {
            'home_ppg': sum(home_pts) / len(home_pts) if home_pts else 0,
            'away_ppg': sum(away_pts) / len(away_pts) if away_pts else 0,
            'home_games': len(home_pts),
            'away_games': len(away_pts),
        }
    return splits


def _safe_val(v):
    """Convert None / NaN to 0."""
    if v is None:
        return 0
    try:
        if np.isnan(v):
            return 0
    except (TypeError, ValueError):
        pass
    return float(v)


# Captaincy: expected points decide; ownership only breaks near-ties. Between
# two players you own, the armband's expected gain on the field is simply the
# extra copy of the captain's points: rivals' ownership doesn't change it, it
# changes the RISK. So popular picks win near-ties when protecting a lead and
# differentials when chasing, and ownership can shift a player by at most
# half this many points either way.
CAPTAIN_TIEBREAK_PTS = float(os.environ.get('FPL_CAPTAIN_TIEBREAK_PTS', '1.0'))

CAPTAIN_WEIGHTS = {
    'form': 0.25,
    'xgi90': 0.20,
    'ppg': 0.15,
    'fdr_inv': 0.15,
    'bps90': 0.10,
    'venue_ppg': 0.10,
    'own_inv': 0.05,
}


def _minmax_norm(series, index):
    """
    Min-max normalize a series to 0-1. NaN inputs become 0 (no evidence = no
    credit). If the column is entirely NaN or constant, return a neutral 0.5
    so it neither helps nor hurts anyone.
    """
    s = pd.to_numeric(series, errors='coerce')
    lo, hi = s.min(), s.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series(0.5, index=index)
    return ((s - lo) / (hi - lo)).fillna(0.0)


CAPTAIN_SIM_BLOCK = 400


def compute_captain_distribution(df, n_sims=4000, seed=17):
    """
    Full points DISTRIBUTION for the next gameweek, per player, by simulation.

    Why this replaces the old haul metric: `haul_pct` was P(2+ goal
    involvements) from a single pooled Poisson. That counts goals and assists
    and nothing else, so a defender who returns clean sheet + DEFCON +
    appearance + 3 bonus — 11 points, a genuine captain haul — read as ~0%.
    Chase mode was structurally blind to defenders, keepers and bonus-heavy
    players. The threshold was wrong too: one goal plus bonus already puts a
    midfielder near 10, so "2 involvements" was never the right bar.

    This simulates every scoring route instead, drawing each component from
    its own distribution and summing:

      appearance   deterministic given minutes drawn
      goals        Poisson, assists Poisson
      clean sheet  Bernoulli
      DEFCON       Bernoulli (negative-binomial hit prob, computed upstream)
      conceded     Poisson, -1 per 2 for GKP/DEF
      saves        Poisson / 3 for GKP
      bonus        Binomial(3, m/3) — mean-matched, correct 0-3 support

    The rates are INVERTED FROM THE PROJECTION'S OWN COMPONENTS (xp_goals,
    xp_cs, ...), so the simulated mean reconciles with proj_pts_next by
    construction. There is no second model to drift out of step.

    Returns a DataFrame with p_10, p_15 (percentages) and sim_mean.
    """
    idx = df.index
    need = ['xp_goals', 'xp_assists', 'xp_cs', 'xp_defcon', 'xp_saves', 'xp_bonus', 'xp_gc']
    if any(c not in df.columns for c in need):
        return pd.DataFrame({'p_10': pd.Series(np.nan, index=idx),
                             'p_15': pd.Series(np.nan, index=idx),
                             'sim_mean': pd.Series(np.nan, index=idx)})

    rng = np.random.default_rng(seed)
    pos = df['position']
    num = lambda c, d=0.0: pd.to_numeric(df[c], errors='coerce').fillna(d).values

    # xp_* are per-GAMEWEEK totals: a double holds both matches. Simulate
    # each match separately (a blank simulates none), so per-match rates
    # come from dividing by the fixture count.
    n_fx = (np.clip(np.round(num('next_fixture_count', 1.0)), 0, 3).astype(int)
            if 'next_fixture_count' in df.columns else np.ones(len(idx), dtype=int))
    per = np.where(n_fx > 0, 1.0 / np.maximum(n_fx, 1), 0.0)

    gpts = pos.map(GOAL_POINTS).fillna(4).values.astype(float)
    cpts = pos.map(CS_POINTS).fillna(0).values.astype(float)

    # Invert expected component points (per match) back into rates. Goals
    # conceded and saves are scored with floors (1 per 2 / 1 per 3), so they
    # can't be inverted; the engine supplies their rates directly.
    lam_g = np.clip(num('xp_goals') * per / np.maximum(gpts, 1e-9), 0, 5)
    lam_a = np.clip(num('xp_assists') * per / ASSIST_POINTS, 0, 5)
    p_cs = np.clip(np.where(cpts > 0, num('xp_cs') * per / np.maximum(cpts, 1e-9), 0.0), 0, 1)
    p_dc = np.clip(num('xp_defcon') * per / DEFCON_POINTS, 0, 1)
    lam_sv = np.clip(num('xp_saves') * per * 3.0, 0, 15)
    m_bon = np.clip(num('xp_bonus') * per, 0, 3)
    lam_gc = np.clip(-num('xp_gc') * per * 2.0, 0, 8)

    mins = np.clip(num('exp_mins_next', 60.0), 0, 90)
    p_start = np.clip(mins / 90.0, 0, 1)          # P(plays 60+)
    p_cameo = np.clip((1 - p_start) * 0.35, 0, 1)  # some of the rest appear briefly
    is_def_unit = pos.isin(['GKP', 'DEF']).values
    is_gk = (pos == 'GKP').values

    p_played = np.clip(p_start + p_cameo, 1e-6, 1.0)
    p_st = np.clip(p_start, 1e-6, 1.0)

    # The xp_* components are UNCONDITIONAL expectations — expected minutes
    # are already baked into each one. The draws below are gated on actually
    # playing, so the rates must first be made CONDITIONAL by dividing out
    # the gate probability. Without this, minutes get counted twice and a
    # player on 45 expected minutes keeps only half his component value.
    lam_g_c = lam_g / p_played
    lam_a_c = lam_a / p_played
    m_bon_c = np.clip(m_bon / p_played, 0, 3)
    p_cs_c = np.clip(p_cs / p_st, 0, 1)
    p_dc_c = np.clip(p_dc / p_st, 0, 1)
    lam_sv_c = (num('xp_lam_saves') if 'xp_lam_saves' in df.columns else lam_sv / p_st)
    lam_gc_c = (num('xp_lam_gc') if 'xp_lam_gc' in df.columns else lam_gc / p_st)

    # A few hundred at a time: all of them at once needs 60 MB more
    P, done = len(idx), 0
    over_10, over_15, total = np.zeros(P), np.zeros(P), np.zeros(P)
    while done < n_sims:
        N = min(CAPTAIN_SIM_BLOCK, n_sims - done)
        pts = np.zeros((N, P))
        for k in range(int(n_fx.max()) if len(n_fx) else 0):
            live = (n_fx > k)                       # players with a (k+1)th match
            started = (rng.random((N, P)) < p_start) & live
            cameo = (~started) & (rng.random((N, P)) < p_cameo) & live
            played = started | cameo

            pts += np.where(started, 2.0, np.where(cameo, 1.0, 0.0))
            pts += rng.poisson(np.broadcast_to(lam_g_c, (N, P))) * gpts * played
            pts += rng.poisson(np.broadcast_to(lam_a_c, (N, P))) * ASSIST_POINTS * played
            pts += (rng.random((N, P)) < p_cs_c) * cpts * started
            pts += (rng.random((N, P)) < p_dc_c) * DEFCON_POINTS * started
            pts += np.where(is_gk, rng.poisson(np.broadcast_to(np.maximum(lam_sv_c, 1e-9),
                                                              (N, P))) // 3, 0) * started
            conceded = rng.poisson(np.broadcast_to(np.maximum(lam_gc_c, 1e-9), (N, P)))
            pts -= np.where(is_def_unit, conceded // 2, 0) * started
            pts += rng.binomial(3, np.clip(m_bon_c / 3.0, 0, 1), size=(N, P)) * played
        over_10 += (pts >= 10).sum(axis=0)
        over_15 += (pts >= 15).sum(axis=0)
        total += pts.sum(axis=0)
        done += N

    n = max(done, 1)
    return pd.DataFrame({
        'p_10': pd.Series(over_10 / n * 100, index=idx).round(1),
        'p_15': pd.Series(over_15 / n * 100, index=idx).round(1),
        'sim_mean': pd.Series(total / n, index=idx).round(2),
    })


def compute_captain_scores(df):
    """
    Vectorized, normalized captain score on a 0-100 scale.

    The old model summed raw values on wildly different scales (season-total
    xGI vs 0-10 form vs a 0-1 ownership term) with fudge multipliers trying to
    rebalance them — so the stated weights didn't mean what they said. Here
    every input is min-max normalized across the pool first, so the weights
    are true relative importances:

      Form 25% | xGI per 90 20% | PPG 15% | Fixture ease 15%
      BPS/90 10% | Venue-specific PPG 10% | Differential 5%

    Two multipliers then discount the weighted sum:
      - availability (chance_of_playing_next_round; 100% when unflagged)
      - start security (recent start rate, floored at 0.5 so squad rotation
        dampens rather than erases a score; neutral until histories load)

    Per-90 xGI replaces season-total xGI so minutes played no longer
    dominates the attacking-threat term. Attack-specific FDR is used when
    available, falling back to FPL's generic FDR.
    """
    idx = df.index

    fdr_source = df['next_att_fdr'] if 'next_att_fdr' in df.columns else df['next_fdr']
    fdr_inv = 6 - pd.to_numeric(fdr_source, errors='coerce').fillna(3)

    components = {
        'form': _minmax_norm(df['form'], idx),
        'xgi90': _minmax_norm(df['xgi_per_90'], idx),
        'ppg': _minmax_norm(df['ppg'], idx),
        'fdr_inv': _minmax_norm(fdr_inv, idx),
        'bps90': _minmax_norm(df['bps_per_90'], idx),
        'venue_ppg': _minmax_norm(df['venue_ppg'], idx) if 'venue_ppg' in df.columns
                     else pd.Series(0.5, index=idx),
        'own_inv': _minmax_norm(100 - pd.to_numeric(df['ownership'], errors='coerce').fillna(50), idx),
    }

    raw = sum(CAPTAIN_WEIGHTS[k] * v for k, v in components.items())
    score = raw * 100

    # Availability multiplier — a 25% flag quarters the score
    if 'avail_pct' in df.columns:
        avail = pd.to_numeric(df['avail_pct'], errors='coerce').fillna(100) / 100
        score = score * avail

    # Start-security damping — rotation risks get discounted, not erased.
    # NaN (no history yet / not a candidate) stays neutral at 1.0.
    if 'start_rate' in df.columns:
        sec = pd.to_numeric(df['start_rate'], errors='coerce') / 100
        sec = sec.clip(lower=0.5, upper=1.0).fillna(1.0)
        score = score * sec

    return score.round(1)


# =============================================================================
# EXPECTED POINTS PROJECTION ENGINE
# =============================================================================

# FPL 2025/26 scoring values used by the projection (position-keyed)
GOAL_POINTS = {'GKP': 10, 'DEF': 6, 'MID': 5, 'FWD': 4}
CS_POINTS   = {'GKP': 4,  'DEF': 4, 'MID': 1, 'FWD': 0}
ASSIST_POINTS = 3
DEFCON_POINTS = 2

# How strongly fixture difficulty scales output. FDR 3 is neutral; each step
# away moves output by this fraction (FDR 1 → ×1.24 attack, FDR 5 → ×0.76).
# Geometric ratio per FDR step (was linear ±12%, which compressed fixture
# differences so hard a dream fixture could never overturn a modest baseline
# gap). FDR 1 → ×1.39, 2 → ×1.18, 3 → ×1.00, 4 → ×0.85, 5 → ×0.72.
# Tunable via environment without code changes — the Model Lab's parameter
# sweep tells you what to set them to once enough gameweeks are logged.
FDR_STEP_RATIO = float(os.environ.get('FPL_FDR_RATIO', '1.18'))
SHRINK_K = float(os.environ.get('FPL_SHRINK_K', '450'))

# Minutes model (see minutes_security_one). 'v2' = recency-weighted, with
# starts and bench appearances modelled separately; 'v1' = the original
# equal-weighted last-6 shares. All three are env-tunable so the Model Lab
# sweep's recommendation can be applied on Render without a code change.
MINUTES_MODEL = os.environ.get('FPL_MINUTES_MODEL', 'v2').strip().lower()
MINS_HALFLIFE = float(os.environ.get('FPL_MINS_HALFLIFE', '3'))
MINS_WINDOW = int(os.environ.get('FPL_MINS_WINDOW', '8'))
FDR_SENSITIVITY = FDR_STEP_RATIO - 1.0  # legacy alias

# Team-level form shrinkage for the FALLBACK team model (used only when no
# team ratings can be fitted): the weight given to a team's recent rate is
# n / (n + k) over a 6-game window, so it tops out at 6 / 12 = 50%. Replaces
# a ramp that hit full weight after three games and let tiny samples swing
# expected goals conceded by ~40%.
TEAM_FORM_SHRINK_K = float(os.environ.get('FPL_TEAM_FORM_K', '6'))

# Backtest fetch limits. Render terminates long HTTP requests, so the
# history fetch has to fit inside one — hence a wall-clock budget, a
# chunk size that lets partial results survive, and a minutes floor that
# keeps the player set small. Press the button again to fetch more.
BACKTEST_FETCH_BUDGET = float(os.environ.get('FPL_BACKTEST_BUDGET', '45'))
BACKTEST_CHUNK = int(os.environ.get('FPL_BACKTEST_CHUNK', '120'))
BACKTEST_MIN_MINUTES = int(os.environ.get('FPL_BACKTEST_MIN_MINS', '90'))


def _fdr_mult(fdr_series, index, invert=False):
    """Geometric fixture multiplier centred on FDR 3 (ratio per step).
    invert=True for 'harder = more' quantities (goals conceded). Robust to
    a missing column (None / scalar) — e.g. replay frames that only carry
    next-GW fixture data — which resolves to a neutral 1.0 multiplier."""
    if fdr_series is None or np.isscalar(fdr_series):
        return pd.Series(1.0, index=index)
    fdr = pd.to_numeric(fdr_series, errors='coerce').fillna(3.0)
    delta = (fdr - 3.0) if invert else (3.0 - fdr)
    return pd.Series(np.power(FDR_STEP_RATIO, delta), index=fdr.index).reindex(index).fillna(1.0)


def expected_conceded_deduction(lam):
    """E[floor(G / 2)] for G ~ Poisson(lam): the expected goals-conceded
    deduction for a keeper or defender who plays the whole match (FPL takes
    1 point per FULL two goals). Closed form: (lam - P(G odd)) / 2, with
    P(G odd) = (1 - exp(-2 lam)) / 2. The old linear 0.5 x lam overstated it
    by ~0.2-0.25 points a match."""
    lam = np.clip(np.asarray(lam, dtype=float), 0, None)
    return lam / 2.0 - (1.0 - np.exp(-2.0 * lam)) / 4.0


_SAVE_GRID = np.arange(0, 41)


def expected_save_points(mu):
    """E[floor(S / 3)] for S ~ Poisson(mu) saves in a full match (FPL gives
    1 point per FULL three saves). The old saves / 3 overstated it by ~0.33
    points a match."""
    mu = np.clip(np.asarray(mu, dtype=float), 1e-9, 30.0)
    k = _SAVE_GRID
    logf = np.cumsum(np.r_[0.0, np.log(k[1:])])
    pmf = np.exp(np.multiply.outer(np.log(mu), k) - mu[..., None] - logf)
    return (pmf * (k // 3)).sum(axis=-1)


def _shrink_per90(obs90, minutes, prior90, k=None):
    """
    Empirical-Bayes shrinkage of a per-90 rate toward a prior:
    shrunk = (observed_total + prior_rate x k) / (minutes + k), in per-90
    space. With 90 minutes played the estimate is ~85% prior; by ~450
    minutes the observed data dominates; by 1000+ shrinkage is negligible.
    This is what stops one hot opening game projecting like a season.
    """
    if k is None:
        k = SHRINK_K
    obs = pd.to_numeric(obs90, errors='coerce')
    mins = pd.to_numeric(minutes, errors='coerce').fillna(0).clip(lower=0)
    pri = pd.to_numeric(prior90, errors='coerce').fillna(0)
    return ((obs.fillna(pri) * mins + pri * k) / (mins + k)).fillna(pri)


# Players without an individual starting point start from what their PRICE
# says players like them produce: a per-position straight line of xG/90
# (xA/90) on price, fitted on this season's players with enough minutes (or,
# when PLAYER_LAST_SEASON_PRIOR is on, on last season's numbers). FPL's price is its own
# pre-season judgement of a player, so a £9m signing no longer starts at the
# same prior as a £4.5m backup. Set FPL_PRICE_PRIOR=0 to use the plain
# position average instead.
PRICE_PRIOR = os.environ.get('FPL_PRICE_PRIOR', '1') != '0'
# Each player's own last-season per-90s as his starting point. Off by default
# (this season's data only); FPL_PLAYER_LAST_SEASON_PRIOR=1 brings it back.
# With it off, the price line above is fitted on THIS season's per-90s, from
# players with enough minutes (PRICE_FIT_MINS, scaled down early on).
PLAYER_LAST_SEASON_PRIOR = os.environ.get('FPL_PLAYER_LAST_SEASON_PRIOR', '0') != '0'
PRICE_FIT_MINS = 450


def _price_prior_per90(df, ind_prior, fallback):
    """Price-based per-90 prior per position (see PRICE_PRIOR); rows the
    fit can't cover keep `fallback`."""
    out = pd.Series(fallback, index=df.index, dtype=float)
    if not PRICE_PRIOR or 'price' not in df.columns:
        return out
    price = pd.to_numeric(df['price'], errors='coerce')
    ind = pd.to_numeric(ind_prior, errors='coerce')
    for pos_name in df['position'].dropna().unique():
        at = df['position'] == pos_name
        fit = at & ind.notna() & price.notna()
        if fit.sum() < 12 or price[fit].nunique() < 3:
            continue
        slope, icpt = np.polyfit(price[fit].values, ind[fit].values, 1)
        if slope <= 0:
            continue                       # no price signal for this position
        pred = (icpt + slope * price[at]).clip(lower=0, upper=float(ind[fit].max()) * 1.2)
        out[at] = pred.fillna(out[at])
    return out


def _position_prior_per90(df, stat_total_col):
    """
    Pooled position-level per-90 prior computed from the whole league's
    season totals: sum(stat) / sum(minutes) x 90 per position. Pooling
    across ~150 players per position makes even opening-weekend data a
    stable prior.
    """
    mins = pd.to_numeric(df['minutes'], errors='coerce').fillna(0)
    stat = pd.to_numeric(df[stat_total_col], errors='coerce').fillna(0) \
        if stat_total_col in df.columns else pd.Series(0.0, index=df.index)
    grp = pd.DataFrame({'pos': df['position'], 'stat': stat, 'mins': mins}).groupby('pos')
    agg = grp.sum()
    rate = (agg['stat'] / agg['mins'].replace(0, np.nan) * 90).fillna(0)
    return df['position'].map(rate).fillna(0)


AVAIL_WEEKS = 8
_NEWS_DATE = re.compile(r'(?:expected back|until)\s+(\d{1,2})\s+([A-Za-z]{3})', re.I)
_MONTHS = {m: i for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul',
                                       'aug', 'sep', 'oct', 'nov', 'dec'], start=1)}


def _news_return_date(news, now):
    """'Hamstring injury - Expected back 04 Oct' / 'Suspended until 11 Oct'
    -> naive UTC datetime, or None."""
    m = _NEWS_DATE.search(news or '')
    if not m or m.group(2).lower() not in _MONTHS:
        return None
    day, month = int(m.group(1)), _MONTHS[m.group(2).lower()]
    try:
        d = datetime(now.year, month, day)
    except ValueError:
        return None
    if (now - d).days > 60:          # a January date quoted in December
        d = datetime(now.year + 1, month, day)
    return d


def weekly_availability(df, events, next_gw, weeks=AVAIL_WEEKS, now=None):
    """
    Chance each player is available in each of the next `weeks` gameweeks
    (columns avail_w1..avail_wN, w1 = the GW being planned).

    Week 1 is FPL's chance_of_playing_next_round. After that:
      - "Expected back <date>" / "Suspended until <date>" in FPL's news:
        out until the first deadline on or after that date, then available;
      - otherwise, by the current flag: 75% -> fit from week 2; 50% -> 75%
        in week 2, fit from week 3; 25% or 0% -> out in week 2 too, fit from
        week 3; players who have left the club (status 'u') stay out.
    These defaults are a judgement: FPL publishes no return date for most
    knocks.
    """
    now = now or datetime.utcnow()
    deadlines = {}
    for e in events or []:
        dl = _to_utc_naive(e.get('deadline_time'))
        if dl is not None and e.get('id'):
            deadlines[int(e['id'])] = dl
    avail = pd.to_numeric(df.get('avail_pct'), errors='coerce').fillna(100).clip(0, 100) / 100
    status = df['status'] if 'status' in df.columns else pd.Series('a', index=df.index)
    news = df['news'] if 'news' in df.columns else pd.Series('', index=df.index)
    out = {f'avail_w{k}': [] for k in range(1, weeks + 1)}
    for a, st, nw in zip(avail, status, news):
        ret = _news_return_date(nw, now) if a < 1 else None
        for k in range(1, weeks + 1):
            if k == 1:
                v = a
            elif st == 'u':
                v = 0.0
            elif a >= 1:
                v = 1.0
            elif ret is not None:
                dl = deadlines.get(next_gw + k - 1)
                v = 1.0 if (dl is None or dl >= ret) else 0.0
            elif a >= 0.75:
                v = 1.0
            elif a >= 0.5:
                v = 0.75 if k == 2 else 1.0
            else:
                v = 0.0 if k == 2 else 1.0
            out[f'avail_w{k}'].append(float(v))
    return pd.DataFrame(out, index=df.index)


def compute_expected_points(df, gw_elapsed=38, priors=None, components_out=None):
    """
    Per-player projected FPL points for the next gameweek (`proj_pts_next`),
    the next five (`proj_pts_5`) and next eight (`proj_pts_8`), plus haul
    probability, built strictly from data already in the frame.

    SHRINKAGE (v2): every attacking per-90 rate is shrunk toward a prior
    before use — by default what this season's players at his position and
    price produce (see PRICE_PRIOR), falling back to the pooled position-level
    rate; the player's own last-season per-90s only when
    PLAYER_LAST_SEASON_PRIOR is on. Weighting is
    minutes-proportional (k=450), so early-season projections stop being
    one-game extrapolations and the shrinkage fades to nothing by
    mid-season automatically. Defensive rates (CS, GC) shrink toward
    position priors only — team context changes too much across seasons for
    individual defensive priors to be safe.

    Components (per GW, under real FPL scoring): appearance, goals (xG/90 x
    position value), assists, clean sheets, goals-conceded penalty, DEFCON
    (measured hit rate when present), keeper saves, realised bonus rate —
    all gated by expected minutes (recent start rate x availability) and
    scaled by attack/defence-specific fixture difficulty.

    `proj_pts_next` counts the fixtures in the next GW (`next_fixture_count`:
    0 for a blank, 2 for a double). `proj_pts_5` / `proj_pts_8` re-use the
    per-match model with horizon-average fixtures x fixture counts.
    `haul_pct` is the Poisson probability of 2+ goal involvements next GW.
    With `components_out`, also returns the per-GW parts (xp_*) and the
    neutral per-match base (proj_neutral_gw and its nb_* parts) that the
    chip planner scales week by week.

    Returns (exp_mins, proj_next, proj_5, proj_8, haul_pct).
    """
    idx = df.index
    n = lambda col: pd.to_numeric(df[col], errors='coerce') if col in df.columns \
        else pd.Series(np.nan, index=idx)

    pos = df['position']
    priors = priors or {}
    mins_raw = n('minutes').fillna(0)

    # --- Shrunk attacking rates ------------------------------------------
    pos_xg90 = _position_prior_per90(df, 'expected_goals')
    pos_xa90 = _position_prior_per90(df, 'expected_assists')
    ind_xg90 = df['id'].map(lambda i: (priors.get(i) or {}).get('xg90')) \
        if 'id' in df.columns else pd.Series(np.nan, index=idx)
    ind_xa90 = df['id'].map(lambda i: (priors.get(i) or {}).get('xa90')) \
        if 'id' in df.columns else pd.Series(np.nan, index=idx)
    ind_xg90 = pd.to_numeric(ind_xg90, errors='coerce')
    ind_xa90 = pd.to_numeric(ind_xa90, errors='coerce')
    if ind_xg90.notna().any():
        fit_xg, fit_xa = ind_xg90, ind_xa90
    else:
        # This season only: fit the price line on players with enough minutes
        # to have a meaningful rate (fewer needed in the opening weeks)
        enough = mins_raw >= max(180, min(PRICE_FIT_MINS, 60 * max(int(gw_elapsed), 1)))
        fit_xg, fit_xa = n('xg_per_90').where(enough), n('xa_per_90').where(enough)
    prior_xg90 = ind_xg90.fillna(_price_prior_per90(df, fit_xg, pos_xg90))
    prior_xa90 = ind_xa90.fillna(_price_prior_per90(df, fit_xa, pos_xa90))

    xg90s = _shrink_per90(n('xg_per_90'), mins_raw, prior_xg90)

    # Penalty duty uplift: a first-choice taker carries ~0.10 xG/90 of
    # near-deterministic volume (~0.13 team pens/match x 0.79 xG each) that
    # position-prior shrinkage otherwise dilutes to nothing. Deliberately
    # conservative at +0.06 (not the full 0.10) because established takers'
    # observed and prior rates already contain the pens they took —
    # the uplift mainly credits NEW takers the data hasn't caught up with.
    if 'pen_rank' in df.columns:
        pen_rank = pd.to_numeric(df['pen_rank'], errors='coerce')
        pen_uplift = pen_rank.map({1: 0.06, 2: 0.015}).fillna(0.0)
        xg90s = xg90s + pen_uplift
    xa90s = _shrink_per90(n('xa_per_90'), mins_raw, prior_xa90)
    bonus90s = _shrink_per90(n('bonus_per_90'), mins_raw, _position_prior_per90(df, 'bonus'))

    # Defensive rates: position priors only
    cs90s = _shrink_per90(n('cs_per_90'), mins_raw, _position_prior_per90(df, 'clean_sheets')).clip(0, 0.8)
    gc90s = _shrink_per90(n('gc_per_90'), mins_raw, _position_prior_per90(df, 'goals_conceded'))

    saves_obs90 = (n('saves').fillna(0) / mins_raw.replace(0, np.nan) * 90)
    saves90s = _shrink_per90(saves_obs90, mins_raw, _position_prior_per90(df, 'saves'))

    # --- Expected minutes -------------------------------------------------
    avail = n('avail_pct').fillna(100).clip(0, 100) / 100

    season_share = (mins_raw / (max(int(gw_elapsed), 1) * 90)).clip(0, 1)
    recent_share = (n('recent_minutes_pct') / 100).clip(0, 1)
    share = recent_share.fillna(season_share)

    p60_fallback = (share * 1.05).clip(0, 1)
    # Playing chances if fully fit; the availability flag scales them. Every
    # component below is proportional to these, so a week's projection is
    # (projection if fit) x (that week's availability).
    p60_fit = ((n('p60_rate') if 'p60_rate' in df.columns else n('start_rate')).fillna(n('start_rate'))
               / 100).clip(0, 1).fillna(p60_fallback)
    p_any_heur = (share * 1.15 + 0.05).clip(0, 1).where(share > 0, 0)
    # v2 minutes model measures the chance of any appearance directly;
    # the old share-based guess remains the fallback
    p_any_fit = ((n('p_any_rate') / 100).clip(0, 1).fillna(p_any_heur)
                 if 'p_any_rate' in df.columns else p_any_heur)
    p_any_fit = pd.concat([p_any_fit, p60_fit], axis=1).max(axis=1)
    exp90_fit = share

    p60, p_any, exp90 = p60_fit * avail, p_any_fit * avail, exp90_fit * avail
    p60_avail, p_any_avail, exp90_avail = p60, p_any, exp90
    exp_mins = (exp90 * 90).round(0)

    # --- Per-GW component model ------------------------------------------
    def per_gw(att_fdr_col, def_fdr_col, att_env_cols=(), cs_prob_col=None, gc_pen_col=None,
               neutral=False, fit=False, goal_lam_mkt=None):
        """One match's expected points, and its parts.

        Attacking side: the PLAYER fixture multiplier (this opponent and
        venue relative to his team's average fixture — see
        calculate_goal_environment). The older team-level env column is only
        a fallback for replay frames logged before the multiplier existed;
        it double-counts the team's own attacking level. neutral=True prices
        an average opponent: the base the chip planner scales week by week.
        fit=True prices him as fully available (multi-week horizons apply
        availability week by week instead). goal_lam_mkt: the scorer
        market's expected goals for this match (NaN where unpriced), blended
        in at PLAYER_ODDS_WEIGHT.
        """
        p60, p_any, exp90 = ((p60_fit, p_any_fit, exp90_fit) if fit
                             else (p60_avail, p_any_avail, exp90_avail))
        appearance_pts = 2 * p60 + 1 * (p_any - p60)
        att_mult = None
        if neutral:
            att_mult = pd.Series(1.0, index=idx)
        for col in att_env_cols:
            if att_mult is not None:
                break
            if col in df.columns:
                env = pd.to_numeric(df[col], errors='coerce')
                if env.notna().any():
                    att_mult = env.clip(*ATT_ENV_CLIP).fillna(1.0)
        if att_mult is None:
            att_mult = _fdr_mult(df.get(att_fdr_col), idx)
        def_fdr = None if neutral else df.get(def_fdr_col)
        def_fdr_vals = (pd.Series(3.0, index=idx) if neutral
                        else n(def_fdr_col).fillna(3.0))
        def_mult_cs = _fdr_mult(def_fdr, idx)
        def_mult_gc = _fdr_mult(def_fdr, idx, invert=True)

        goal_lam = xg90s * exp90 * att_mult
        goal_lam_model = goal_lam
        if goal_lam_mkt is not None:
            goal_lam = goal_lam.where(goal_lam_mkt.isna(),
                                      (1 - PLAYER_ODDS_WEIGHT) * goal_lam
                                      + PLAYER_ODDS_WEIGHT * goal_lam_mkt)
        goal_pts = goal_lam * pos.map(GOAL_POINTS).fillna(4)
        assist_pts = xa90s * exp90 * att_mult * ASSIST_POINTS

        # Clean sheets: prefer the team-level Poisson probability
        # (P(CS) = exp(-lambda), lambda from opponent attack x own defence,
        # blended with market odds when a key is set) computed by
        # calculate_expected_clean_sheets and mapped onto the frame.
        #
        # The fallback below is the ORIGINAL linear FDR ramp, kept only for
        # frames that lack the column — notably Model Lab replay frames built
        # from FEATURE_COLS logged before this change. Previously the ramp was
        # the only path, which meant the xCS page and the Proj column were
        # quoting two different models and disagreeing with each other.
        cs_prob = None
        if cs_prob_col and cs_prob_col in df.columns:
            _team_cs = pd.to_numeric(df[cs_prob_col], errors='coerce')
            if _team_cs.notna().any():
                cs_prob = _team_cs.clip(0, 0.90)
        cs_fixture = (0.50 - 0.08 * (def_fdr_vals - 1)
                      ).clip(0.05, 0.55) * def_mult_cs.clip(0.8, 1.2)
        if cs_prob is None:
            cs_prob = (0.5 * cs90s + 0.5 * cs_fixture).clip(0, 0.75)
        else:
            # Fill any team the CS model couldn't price with the old blend
            cs_prob = cs_prob.fillna((0.5 * cs90s + 0.5 * cs_fixture).clip(0, 0.75))
        cs_pts = cs_prob * p60 * pos.map(CS_POINTS).fillna(0)

        is_def_unit = pos.isin(['GKP', 'DEF'])
        # Goals conceded: the team model's expected deduction for this
        # fixture (E[floor(goals against / 2)], from the same expected goals
        # against as the clean-sheet chance), taken when he plays the match.
        # Frames without it (older replay logs) use his own conceded rate.
        gc_pen = None
        if gc_pen_col and gc_pen_col in df.columns:
            _gp = pd.to_numeric(df[gc_pen_col], errors='coerce')
            if _gp.notna().any():
                gc_pen = _gp
        fallback_pen = pd.Series(expected_conceded_deduction(gc90s * def_mult_gc), index=idx)
        gc_pen = fallback_pen if gc_pen is None else gc_pen.fillna(fallback_pen)
        gc_pts = (-gc_pen * p60).where(is_def_unit, 0)

        # --- DEFCON: modelled as a COUNT, not a coin flip --------------
        # Defensive contribution is a tally of tackles, blocks, clearances,
        # interceptions and recoveries. The old code counted binary hits and
        # shrank that toward a positional average, which threw away the one
        # thing that matters — how close a player's actual volume is to his
        # threshold. A midfielder averaging 5.0 with a best of 6 against a
        # threshold of 12 was still credited ~57% of the positional rate,
        # despite never having come close in any game.
        #
        # Instead: take his shrunk DEFCON rate per 90 as lambda and read the
        # probability straight off a count distribution. Negative binomial
        # rather than Poisson because these counts are overdispersed — game
        # state clusters defensive actions — with the dispersion estimated
        # from the pooled variance-to-mean ratio of the squad itself.
        #
        # p_hit is deliberately conditional on PLAYING A FULL GAME. Minutes
        # risk is applied once, by the p60 multiplier below; folding it into
        # p_hit as well would penalise rotation players twice.
        threshold = n('bonus_threshold').fillna(10)

        dc90_obs = n('defcon_per_90_games')
        dc90 = dc90_obs.fillna(n('defcon_per_90')).fillna(0).clip(lower=0)
        dc90 = _shrink_per90(dc90, mins_raw, _position_prior_per90(df, 'defensive_contribution'))

        # Pooled overdispersion: var/mean across players with a real sample.
        _vm = pd.DataFrame({'v': n('defcon_var'), 'm': dc90,
                            'q': n('qualifying_games').fillna(0)})
        _vm = _vm[(_vm['q'] >= 3) & (_vm['m'] > 0) & _vm['v'].notna() & (_vm['v'] > 0)]
        vmr = float(np.clip((_vm['v'] / _vm['m']).median(), 1.0, 6.0)) if len(_vm) >= 10 else 2.0

        def _p_at_least(lam, thr, ratio):
            """P(X >= thr) for X negative-binomial with mean lam and
            variance ratio x lam. Falls back to Poisson at ratio ~ 1."""
            lam = np.asarray(lam, dtype=float).clip(1e-6, 60)
            thr = np.asarray(thr, dtype=float).clip(1, 60)
            if ratio <= 1.02:
                r = np.full_like(lam, 1e6)
            else:
                r = lam / (ratio - 1.0)
            pr = r / (r + lam)                      # P(success) per NB trial
            k = np.floor(thr).astype(int)
            # P(X < k) by summing the pmf up to k-1, vectorised over players
            cdf = np.zeros_like(lam)
            term = pr ** r                          # pmf at 0
            kmax = int(k.max())
            for i in range(kmax):
                cdf = np.where(i < k, cdf + term, cdf)
                term = term * (r + i) / (i + 1.0) * (1.0 - pr)
            return np.clip(1.0 - cdf, 0.0, 1.0)

        p_model = pd.Series(_p_at_least(dc90.values, threshold.values, vmr), index=idx)

        # Empirical check, from FULL games only — that is the sample which
        # actually answers "does he hit it when he starts".
        g60 = n('starts_60').fillna(0).clip(lower=0)
        h60 = n('bonus_games_60').fillna(0).clip(lower=0)
        # Empirical Bayes with the player's OWN rate-based estimate as the
        # prior (k=4 games), rather than a positional average that ignores
        # whether he is anywhere near the threshold.
        p_hit = ((h60 + p_model * 4.0) / (g60 + 4.0)).clip(0, 1)
        p_hit = p_hit.where(dc90 > 0, 0.0).fillna(0.0)

        defcon_pts = DEFCON_POINTS * p_hit * p60

        save_pts = (pd.Series(expected_save_points(saves90s), index=idx) * p60).where(pos == 'GKP', 0)
        bonus_pts = (bonus90s * exp90).clip(0, 3)

        total = (appearance_pts + goal_pts + assist_pts + cs_pts +
                 gc_pts + defcon_pts + save_pts + bonus_pts)
        parts = {'appear': appearance_pts, 'goals': goal_pts, 'assists': assist_pts,
                 'cs': cs_pts, 'gc': gc_pts, 'defcon': defcon_pts, 'saves': save_pts,
                 'bonus': bonus_pts, 'att_mult': pd.Series(att_mult, index=idx),
                 'cs_prob': cs_prob, 'goal_lam': goal_lam, 'goal_lam_model': goal_lam_model}
        # Underlying per-match rates for the captain simulation (it draws
        # goals conceded and saves itself, so it needs rates, not points)
        lam_gc = -np.log(cs_prob.clip(1e-6, 1.0))
        parts['lam_gc'] = lam_gc.where(is_def_unit, 0.0)
        parts['lam_saves'] = saves90s.where(pos == 'GKP', 0.0)
        return total, parts

    # Next GW. A blank (0 fixtures) projects nothing and a double projects
    # both matches: the per-match figures use the gameweek's AVERAGE fixture
    # multiplier and clean-sheet chance, so multiplying by the count sums
    # the two fixtures. Frames without the count (older replay logs) are
    # treated as single-fixture weeks, as before.
    next_count = n('next_fixture_count').fillna(1.0).clip(0, 3)
    # Anytime-scorer market (gameweek total -> per match), where priced
    mkt_goals = (n('mkt_goal_lam') / next_count.where(next_count > 0)
                 if 'mkt_goal_lam' in df.columns else None)
    per_match_next, parts = per_gw('next_att_fdr', 'next_def_fdr',
                                   att_env_cols=('fix_mult_next', 'att_env_next'),
                                   cs_prob_col='cs_prob_next', gc_pen_col='gc_pen_next',
                                   goal_lam_mkt=mkt_goals)
    proj_next = (per_match_next * next_count).round(2)

    # The eight components are summed and thrown away otherwise, which makes
    # a projection impossible to interrogate from outside: an 8.8 built from
    # a modest rate x a 1.6 fixture multiplier is indistinguishable from an
    # 8.5 rate barely scaled, and they need opposite fixes. Components are
    # per GAMEWEEK (a double counts both matches) so they sum to the
    # projection; the captain simulation divides by next_fixture_count.
    if components_out is not None:
        components_out.update({
            f'xp_{k}': (parts[k] * next_count).round(2)
            for k in ('appear', 'goals', 'assists', 'cs', 'gc', 'defcon', 'saves', 'bonus')})
        components_out.update({
            'xp_att_mult': parts['att_mult'].round(3),
            'xp_cs_prob_used': parts['cs_prob'].round(3),
            'xp_p60': p60.round(3),
            'xp_lam_gc': parts['lam_gc'].round(3),
            'xp_lam_saves': parts['lam_saves'].round(3),
            # Chance of scoring next GW: the model's own, and the bookmakers'
            'goal_pct_model': ((1 - np.exp(-parts['goal_lam_model'] * next_count)) * 100).round(0),
            'goal_pct_mkt': ((1 - np.exp(-n('mkt_goal_lam'))) * 100).round(0),
        })
        # Neutral per-match base (average opponent, neutral venue, one
        # fixture), kept in the parts that fixtures actually move so the
        # chip planner can scale each one by a future week's opponent.
        # Priced as FULLY AVAILABLE: the chip planner multiplies each future
        # week by that week's availability (avail_w1..avail_w8).
        neutral_fit, nb = per_gw(None, None, cs_prob_col='cs_prob_neutral',
                                 gc_pen_col='gc_pen_neutral', neutral=True, fit=True)
        components_out.update({
            'nb_att': (nb['goals'] + nb['assists']).round(3),
            'nb_cs': nb['cs'].round(3),
            'nb_gc': nb['gc'].round(3),
            'nb_other': (nb['appear'] + nb['defcon'] + nb['saves'] + nb['bonus']).round(3),
            'proj_neutral_gw': (neutral_fit * avail).round(2),
        })

    # Multi-week horizons: one match against the horizon's average fixture,
    # priced as fully available, times the fixtures he is expected to be
    # available for — `avail_fixtures_5/8` sums each week's fixture count x
    # that week's availability (see weekly_availability), so a player out
    # for one week isn't written off for eight. Frames without it (older
    # replay logs) apply next week's availability to every week, as before.
    horizon_kw = dict(att_env_cols=('fix_mult_5', 'att_env_5'),
                      cs_prob_col='cs_prob_5', gc_pen_col='gc_pen_5')
    fixture_count = n('fixture_count').fillna(5).clip(0, 10)
    fixture_count_8 = n('fixture_count_8').fillna(8).clip(0, 16)
    if 'avail_fixtures_5' in df.columns and n('avail_fixtures_5').notna().any():
        horizon_fit, _ = per_gw('att_fdr_5', 'def_fdr_5', fit=True, **horizon_kw)
        proj_5 = (horizon_fit * n('avail_fixtures_5').fillna(fixture_count * avail)).round(1)
        proj_8 = (horizon_fit * n('avail_fixtures_8').fillna(fixture_count_8 * avail)).round(1)
    else:
        horizon_per_gw, _ = per_gw('att_fdr_5', 'def_fdr_5', **horizon_kw)
        proj_5 = (horizon_per_gw * fixture_count).round(1)
        proj_8 = (horizon_per_gw * fixture_count_8).round(1)

    # --- Haul probability: P(2+ goal involvements) next GW ----------------
    att_mult_next = parts['att_mult']
    lam_neutral = ((xg90s + xa90s) * exp90).clip(lower=0)
    lam_i = ((parts['goal_lam'] + xa90s * exp90 * att_mult_next) * next_count).clip(lower=0)
    haul_pct = ((1 - np.exp(-lam_i) * (1 + lam_i)) * 100).round(1)

    return exp_mins, proj_next, proj_5, proj_8, haul_pct, lam_neutral.round(3)


def _started(m):
    st = m.get('starts')
    return bool(st) if st is not None else (m.get('minutes') or 0) >= 60


def minutes_security_one(matches, window=None, model=None, half_life=None):
    """
    How much a player is likely to play next match, from his recent match
    history. Returns {start_rate, p60_rate, p_any_rate, recent_minutes_pct,
    recent_games} (all percentages) or None.

    `p60_rate` (chance of 60+ minutes) is what FPL actually rewards: 2
    appearance points and clean sheets. A starter subbed at 55 gets neither.

    v2 (default) makes two changes to the original:
      1. Recency weighting. Each match counts half as much as one
         `half_life` matches more recent, so last week's benching outweighs
         a start five weeks ago. The original treated all six equally.
      2. Starts and bench appearances are modelled separately:
           expected minutes = P(start) x minutes when he starts
                            + P(comes on) x minutes when he comes on
         and likewise for 60+ minutes and any appearance. One blended
         minutes share used to stand in for all three, so a nailed
         70-minute starter and a regular impact sub could look alike.
         "Minutes when he starts" is shrunk toward a typical 80 (and "60+
         when he starts" toward 88%) so two early subs don't define him.
    Games missed through injury still count as non-starts in both models:
    skipping 0-minute runs that end with a start was tried and, over a
    2025/26 replay, made projections worse (it turns a rotation player's
    "0, 0, start, 0, 0, start" into a 100% starter).

    v1 is the original: equal-weighted shares over the last 6 matches.
    """
    model = (model or MINUTES_MODEL)
    ordered = sorted(matches or [], key=lambda m: (m.get('round') or 0))
    if model == 'v1':
        recent = ordered[-(window or 6):]
        if not recent:
            return None
        total_mins = sum(m.get('minutes') or 0 for m in recent)
        starts = sum(1 for m in recent if _started(m))
        full = sum(1 for m in recent if (m.get('minutes') or 0) >= 60)
        k = len(recent)
        return {'start_rate': round(starts / k * 100, 1),
                'p60_rate': round(full / k * 100, 1),
                'p_any_rate': None,
                'recent_minutes_pct': round(total_mins / (k * 90) * 100, 1),
                'recent_games': k}

    recent = ordered[-(window or MINS_WINDOW):]
    if not recent:
        return None
    hl = max(float(half_life or MINS_HALFLIFE), 0.5)
    k = len(recent)
    # Most recent match weight 1, halving every `hl` matches back
    w = [0.5 ** ((k - 1 - i) / hl) for i in range(k)]
    W = sum(w)
    w_start = w_sub = 0.0
    mins_start = mins_sub = full_start = full_sub = 0.0
    for wi, m in zip(w, recent):
        mins = m.get('minutes') or 0
        if _started(m):
            w_start += wi
            mins_start += wi * mins
            full_start += wi * (mins >= 60)
        elif mins > 0:
            w_sub += wi
            mins_sub += wi * mins
            full_sub += wi * (mins >= 60)
    p_start = w_start / W
    p_sub = w_sub / W
    PSEUDO = 1.0                      # one "typical" match of evidence
    m_if_start = (mins_start + 80.0 * PSEUDO) / (w_start + PSEUDO)
    p60_if_start = (full_start + 0.88 * PSEUDO) / (w_start + PSEUDO)
    m_if_sub = (mins_sub + 18.0 * PSEUDO) / (w_sub + PSEUDO)
    p60_if_sub = (full_sub + 0.02 * PSEUDO) / (w_sub + PSEUDO)
    exp_mins = p_start * m_if_start + p_sub * m_if_sub
    return {'start_rate': round(p_start * 100, 1),
            'p60_rate': round((p_start * p60_if_start + p_sub * p60_if_sub) * 100, 1),
            'p_any_rate': round(min(p_start + p_sub, 1.0) * 100, 1),
            'recent_minutes_pct': round(min(exp_mins / 90.0, 1.0) * 100, 1),
            'recent_games': k}


def calculate_minutes_security(player_histories, window=None):
    """
    From match-by-match history, compute recent start rate and share of
    available minutes over the last `window` matches (see
    minutes_security_one). The biggest source of FPL point loss isn't bad
    picks — it's benched/rotated picks.
    Returns dict of player_id -> {start_rate, p60_rate, recent_minutes_pct, recent_games}
    """
    security = {}
    for pid, matches in player_histories.items():
        sec = minutes_security_one(matches, window)
        if sec:
            security[pid] = sec
    return security


def calculate_schedule_adjusted_form(player_histories, teams_df, window=4,
                                     min_match_minutes=45):
    """
    'True form': rolling xGI per 90 over the last `window` matches, with each
    match's xGI re-weighted by the quality of the defence it came against
    (venue-adjusted strength, relative to league mean). Three involvements
    against promoted sides and one against Arsenal are different assets —
    raw form treats them identically; this doesn't.

    factor > 1 means the run came against tough defences (production is
    UNDERSTATED by raw form); factor < 1 means it was farmed against weak
    ones (OVERSTATED — regression candidate one level deeper than the
    xGI-vs-GI watchlist).

    Returns {pid: {'adj_xgi90', 'raw_xgi90', 'sched_factor', 'matches'}}.
    """
    strength_cols = ['strength_defence_home', 'strength_defence_away']
    if teams_df.empty or not all(c in teams_df.columns for c in strength_cols):
        return {}
    st = teams_df.set_index('id')[strength_cols].apply(pd.to_numeric, errors='coerce')
    st = st.where(np.isfinite(st) & (st > 100))
    if st.notna().sum().sum() == 0:
        return {}
    mean_def = float(np.nanmean(st.values))
    st = st.fillna(mean_def)
    defs = st.to_dict('index')

    out = {}
    for pid, matches in player_histories.items():
        recent = sorted(matches, key=lambda m: (m.get('round') or 0))
        recent = [m for m in recent if m.get('minutes', 0) >= min_match_minutes][-window:]
        if not recent:
            continue
        tot_mins, tot_xgi, tot_adj, factors = 0.0, 0.0, 0.0, []
        for m in recent:
            mins = m.get('minutes', 0)
            try:
                xgi = float(m.get('expected_goal_involvements') or 0)
            except (TypeError, ValueError):
                xgi = 0.0
            opp = m.get('opponent_team')
            # The opponent defended at THEIR venue: player home => opp away
            key = 'strength_defence_away' if m.get('was_home') else 'strength_defence_home'
            opp_def = defs.get(opp, {}).get(key, mean_def)
            factor = opp_def / mean_def if mean_def else 1.0
            tot_mins += mins
            tot_xgi += xgi
            tot_adj += xgi * factor
            factors.append(factor)
        if tot_mins < min_match_minutes:
            continue
        out[pid] = {
            'raw_xgi90': round(tot_xgi / tot_mins * 90, 3),
            'adj_xgi90': round(tot_adj / tot_mins * 90, 3),
            'sched_factor': round(float(np.mean(factors)), 3),
            'matches': len(recent),
        }
    return out


def calculate_custom_fdr(fixtures, teams_df, anchor_gw, num_gameweeks=5, ratings=None):
    """
    Attack- and defence-specific fixture difficulty on the familiar 1-5
    scale. With `ratings` (the normal case) it comes from the fitted team
    ratings: each FDR step is one FDR_STEP_RATIO change in expected goals
    against an average fixture (3 = average, 2 = ~18% more goals for the
    attacking side, ...). Otherwise it is built from FPL's team strength
    ratings — which are all zero in some seasons, making every fixture 3.

    FPL's generic FDR gives one number per fixture, but "easy fixture for a
    defender" and "easy fixture for a forward" are different questions:
      - attack difficulty = opponent's (venue-specific) DEFENCE strength
      - defence difficulty = opponent's (venue-specific) ATTACK strength

    Returns dict of team_id -> {att_fdr, def_fdr, next_att_fdr, next_def_fdr}
    """
    if ratings:
        return _custom_fdr_from_ratings(fixtures, teams_df, anchor_gw, num_gameweeks, ratings)
    strength_cols = ['strength_attack_home', 'strength_attack_away',
                     'strength_defence_home', 'strength_defence_away']
    if not all(c in teams_df.columns for c in strength_cols):
        return {}

    strengths = teams_df.set_index('id')[strength_cols].to_dict('index')

    att_pool = ([s['strength_attack_home'] for s in strengths.values()] +
                [s['strength_attack_away'] for s in strengths.values()])
    def_pool = ([s['strength_defence_home'] for s in strengths.values()] +
                [s['strength_defence_away'] for s in strengths.values()])

    def scale(value, pool):
        lo, hi = min(pool), max(pool)
        if hi == lo:
            return 3.0
        return round(1 + 4 * (value - lo) / (hi - lo), 2)

    upcoming_gws = set(range(anchor_gw + 1, anchor_gw + num_gameweeks + 1))
    per_team = {tid: {'att': [], 'def': []} for tid in strengths}

    for f in sorted([f for f in fixtures if f.get('event') in upcoming_gws],
                    key=lambda f: (f.get('event') or 0, f.get('kickoff_time') or '')):
        home, away = f['team_h'], f['team_a']
        if home in strengths and away in strengths:
            # Home team attacks the away side's away-defence, defends their away-attack
            per_team[home]['att'].append(scale(strengths[away]['strength_defence_away'], def_pool))
            per_team[home]['def'].append(scale(strengths[away]['strength_attack_away'], att_pool))
            # Away team faces the home side's home strengths
            per_team[away]['att'].append(scale(strengths[home]['strength_defence_home'], def_pool))
            per_team[away]['def'].append(scale(strengths[home]['strength_attack_home'], att_pool))

    result = {}
    for tid, vals in per_team.items():
        result[tid] = {
            'att_fdr': round(sum(vals['att']) / len(vals['att']), 2) if vals['att'] else None,
            'def_fdr': round(sum(vals['def']) / len(vals['def']), 2) if vals['def'] else None,
            'next_att_fdr': vals['att'][0] if vals['att'] else None,
            'next_def_fdr': vals['def'][0] if vals['def'] else None,
        }
    return result


def _custom_fdr_from_ratings(fixtures, teams_df, anchor_gw, num_gameweeks, ratings):
    """calculate_custom_fdr on fitted ratings: difficulty = how far this
    fixture moves expected goals from an average one, in FDR_STEP_RATIO steps."""
    step = np.log(FDR_STEP_RATIO) if FDR_STEP_RATIO > 1 else np.log(1.18)
    to_fdr = lambda log_mult, sign: round(float(np.clip(3.0 + sign * log_mult / step, 1.0, 5.0)), 2)
    upcoming_gws = set(range(anchor_gw + 1, anchor_gw + num_gameweeks + 1))
    per_team = {int(t): {'att': [], 'def': []} for t in teams_df['id']}
    h_adv = ratings['home']
    for f in sorted([f for f in fixtures if f.get('event') in upcoming_gws],
                    key=lambda f: (f.get('event') or 0, f.get('kickoff_time') or '')):
        for tid, opp, home in ((f['team_h'], f['team_a'], True), (f['team_a'], f['team_h'], False)):
            if tid not in per_team:
                continue
            venue = h_adv / 2 if home else -h_adv / 2
            # Attacking: opponent's defence + own venue (lower FDR = more goals)
            per_team[tid]['att'].append(to_fdr(venue + ratings['def'].get(opp, 0.0), -1))
            # Defending: opponent's attack + their venue (higher FDR = more against)
            per_team[tid]['def'].append(to_fdr(-venue + ratings['att'].get(opp, 0.0), +1))
    out = {}
    for tid, v in per_team.items():
        out[tid] = {
            'att_fdr': round(sum(v['att']) / len(v['att']), 2) if v['att'] else None,
            'def_fdr': round(sum(v['def']) / len(v['def']), 2) if v['def'] else None,
            'next_att_fdr': v['att'][0] if v['att'] else None,
            'next_def_fdr': v['def'][0] if v['def'] else None,
        }
    return out


# =============================================================================
# TEAM RATINGS — attack / defence / home advantage from expected goals
# =============================================================================
# FPL's own strength ratings are coarse (they span about ±15% where real
# scoring rates span about 2x) and can ship as all zeros, which leaves the
# team models running on a few weeks of form. These ratings are fitted from
# expected goals instead: this season's match-by-match xG (the keeper-built
# ledger, actual goals where a match is missing), with recent matches counting
# more. Last season's Understat xG can be added (RATING_LAST_SEASON_WEIGHT) but
# is off by default.
#
#   log(expected goals) = season level + home advantage (home side only)
#                         + attacker's attack + defender's defence
#
# Every team starts from FPL's own view of it — read off the fixture
# difficulty (1-5) its opponents are given, which FPL publishes even when
# its strength ratings are blank — held with the weight of
# RATING_PRIOR_MATCHES matches, so a handful of games can't produce extreme
# ratings. When last season is switched on, promoted sides (no Premier League
# data last season) hold their starting point twice as firmly, and fall back
# to a typical promoted team if FPL's difficulties are missing.
#
# Tested on a full-season replay of 2025/26 (740 team-fixtures, each rated
# only from matches before it): better than FPL's strength ratings + form on
# goals, match xG and clean sheets. A Poisson clean-sheet probability on
# these ratings is well calibrated; a wider "uncertain rate" version
# over-predicted clean sheets and was dropped.
RATING_HALF_LIFE_DAYS = float(os.environ.get('FPL_RATING_HALF_LIFE_DAYS', '150'))
# Last season is left out by default (0): ratings come from this season's xG,
# FPL's own strength view and bookmaker prices only. Set above 0 to bring it back.
RATING_LAST_SEASON_WEIGHT = float(os.environ.get('FPL_RATING_LAST_SEASON_WEIGHT', '0'))
RATING_PRIOR_MATCHES = float(os.environ.get('FPL_RATING_PRIOR_MATCHES', '8'))
# One FDR step in a team's rating ~ this much on the log scale of goals
# (the old difficulty fallback moved expected goals ~25% per step).
RATING_FDR_PRIOR_SCALE = float(os.environ.get('FPL_RATING_FDR_SCALE', '0.2'))
# A typical promoted side creates ~22% less xG than average and concedes ~21%
# more (log scale); used only when FPL's difficulties are unavailable.
PROMOTED_PRIOR = {'att': -0.25, 'def': 0.19}
PROMOTED_PRIOR_MATCHES = 8.0
# Bookmaker prices as extra data. Each priced match adds the market's
# expected goals for both sides as if they were a match's xG: counted 6 times
# for a match still to be played (the market's current view, team news
# included) and twice for one already played (its actual xG counts as well).
# Tested on 2025/26 with that season's real pre-match odds, rating fixtures
# 1-5 weeks after each deadline: better goals, xG and clean-sheet forecasts
# at every horizon than the ratings alone (about 3% better 3-5 weeks out in
# the first ten gameweeks) — so the market's view carries past the fixtures
# it prices, rather than fading out.
MARKET_RATING_WEIGHT_UPCOMING = float(os.environ.get('FPL_MARKET_RATING_UPCOMING', '6'))
MARKET_RATING_WEIGHT_PAST = float(os.environ.get('FPL_MARKET_RATING_PAST', '2'))


def fpl_fdr_strength(fixtures_data):
    """FPL's own rating of each team (about 2 = weak, 5 = strong), read off
    the difficulty its opponents are given across the fixture list."""
    acc = {}
    for f in fixtures_data or []:
        dh, da = f.get('team_h_difficulty'), f.get('team_a_difficulty')
        if dh:
            acc.setdefault(f['team_a'], []).append(float(dh))   # home side facing the away team
        if da:
            acc.setdefault(f['team_h'], []).append(float(da))
    return {t: float(np.mean(v)) for t, v in acc.items() if v}


def _to_utc_naive(ts):
    """ISO / 'YYYY-mm-dd HH:MM:SS' timestamp -> naive UTC datetime, or None."""
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace('Z', '+00:00').replace(' ', 'T'))
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _us_team_matches_conn():
    conn = sqlite3.connect(SNAPSHOT_DB_PATH, timeout=30)
    conn.execute("""CREATE TABLE IF NOT EXISTS us_team_matches (
        season INTEGER, match_id INTEGER, kickoff TEXT,
        h_team TEXT, a_team TEXT, h_short TEXT, a_short TEXT,
        h_xg REAL, a_xg REAL, h_goals INTEGER, a_goals INTEGER,
        PRIMARY KEY (season, match_id))""")
    return conn


def load_last_season_team_xg():
    """Last season's Premier League results with team xG, from Understat.
    Downloaded once (one request), stored in the snapshot DB and read from
    there afterwards — a finished season never changes. Fails soft to []."""
    season = _season_start_year() - 1
    try:
        conn = _us_team_matches_conn()
        rows = conn.execute("SELECT kickoff, h_team, a_team, h_short, a_short, h_xg, a_xg, "
                            "h_goals, a_goals FROM us_team_matches WHERE season = ?",
                            (season,)).fetchall()
        if len(rows) < 300:
            league = _understat_get(f'getLeagueData/EPL/{season}')
            new = []
            for d in league.get('dates') or []:
                if str(d.get('isResult')).lower() not in ('true', '1'):
                    continue
                h, a = d.get('h') or {}, d.get('a') or {}
                xg, gl = d.get('xG') or {}, d.get('goals') or {}
                new.append((season, _us_int(d.get('id')), d.get('datetime'),
                            h.get('title'), a.get('title'), h.get('short_title'), a.get('short_title'),
                            _us_float(xg.get('h'), None), _us_float(xg.get('a'), None),
                            _us_int(gl.get('h'), None), _us_int(gl.get('a'), None)))
            if new:
                with conn:
                    conn.executemany("INSERT OR REPLACE INTO us_team_matches VALUES "
                                     "(?,?,?,?,?,?,?,?,?,?,?)", new)
                print(f"  Team ratings: stored {len(new)} matches from Understat {season}/{season + 1}")
            rows = [r[2:] for r in new]
        conn.close()
    except Exception as e:
        print(f"  Team ratings: last season's xG unavailable ({type(e).__name__}: {e})")
        return []
    return [{'kickoff': r[0], 'h_team': r[1], 'a_team': r[2], 'h_short': r[3], 'a_short': r[4],
             'h_xg': r[5], 'a_xg': r[6], 'h_goals': r[7], 'a_goals': r[8]} for r in rows]


def _map_understat_teams(rows, teams_df):
    """Understat team title -> FPL team id. Exact name (with the usual
    aliases) or short name only: a relegated side must NOT fuzzy-match onto
    a current team, so anything else stays unmapped (its own rating)."""
    fpl_norm = {_norm_team_name(n): int(t) for t, n in zip(teams_df['id'], teams_df['name'])}
    by_short = ({str(s).upper(): int(t) for t, s in zip(teams_df['id'], teams_df['short_name'])}
                if 'short_name' in teams_df.columns else {})
    out = {}
    for r in rows:
        for title, sh in ((r['h_team'], r['h_short']), (r['a_team'], r['a_short'])):
            if title in out:
                continue
            tid = fpl_norm.get(_norm_team_name(title))
            if tid is None:
                tid = by_short.get(str(sh or '').upper())
            out[title] = tid if tid is not None else f"us:{title}"
    return out


def build_team_match_records(fixtures_data, xg_ledger=None, last_season=None, teams_df=None):
    """Match records for the rating fit: one per match, with each side's
    expected goals (actual goals where xG is missing)."""
    recs = []
    led = xg_ledger or {}
    for f in fixtures_data or []:
        if not (f.get('finished') or f.get('finished_provisional')):
            continue
        if f.get('team_h_score') is None or f.get('team_a_score') is None:
            continue
        h, a, fid = f['team_h'], f['team_a'], f.get('id')
        hx = ax = None
        rh = (led.get(h) or {}).get(fid)
        ra = (led.get(a) or {}).get(fid)
        if rh:
            hx, ax = rh.get('xgf'), rh.get('xgc')
        if ra:
            hx = hx if hx is not None else ra.get('xgc')
            ax = ax if ax is not None else ra.get('xgf')
        recs.append({'season': 'cur', 'round': f.get('event'), 'date': _to_utc_naive(f.get('kickoff_time')),
                     'home': h, 'away': a,
                     'hg': float(hx) if hx is not None else float(f['team_h_score']),
                     'ag': float(ax) if ax is not None else float(f['team_a_score'])})
    if last_season and teams_df is not None and not teams_df.empty:
        tmap = _map_understat_teams(last_season, teams_df)
        for r in last_season:
            hx = r['h_xg'] if r['h_xg'] is not None else r['h_goals']
            ax = r['a_xg'] if r['a_xg'] is not None else r['a_goals']
            if hx is None or ax is None:
                continue
            recs.append({'season': 'last', 'round': None, 'date': _to_utc_naive(r['kickoff']),
                         'home': tmap[r['h_team']], 'away': tmap[r['a_team']],
                         'hg': float(hx), 'ag': float(ax)})
    return recs


def _market_upcoming(rec, before_round=None):
    """A bookmaker-price record for a match not yet played at fit time."""
    if rec['season'] == 'last':
        return False
    if before_round is None:
        return not rec.get('played')
    return (rec.get('round') or 0) >= before_round


def fit_team_ratings(records, fpl_team_ids, before_round=None, as_of=None, fdr_strength=None,
                     prior_matches=None):
    """Weighted Poisson fit (Newton's method) of attack, defence and home
    advantage. Records flagged 'market' are bookmaker prices (the market's
    expected goals for each side) counted as extra matches — see
    MARKET_RATING_WEIGHT_UPCOMING. `before_round` / `as_of` restrict and date the fit for the
    walk-forward backtest; live use leaves both None (all data, dated now).
    `fdr_strength` (fpl_fdr_strength) sets each team's starting point;
    `prior_matches` overrides how firmly it's held (RATING_PRIOR_MATCHES).
    Returns {'att', 'def' (log-scale, per team), 'home', 'mu', 'league_avg',
    'n_cur', 'n_last', 'promoted'} or None when there is nothing to fit."""
    def known(r):
        if r['season'] == 'last' or before_round is None:
            return True
        rnd = r.get('round') or 0
        # A round's bookmaker prices are known at its deadline
        return rnd < before_round or (r.get('market') and rnd == before_round)

    recs = [r for r in records or [] if known(r)]
    if not any(not r.get('market') for r in recs):
        return None
    dates = [r['date'] for r in recs if r['date'] is not None and not r.get('market')]
    as_of = as_of or (max(dates) if dates else datetime.utcnow())
    n_cur = sum(1 for r in recs if r['season'] == 'cur' and not r.get('market'))
    n_last = sum(1 for r in recs if r['season'] == 'last' and not r.get('market'))
    n_mkt_up = sum(1 for r in recs if r.get('market') and _market_upcoming(r, before_round))
    n_mkt_past = sum(1 for r in recs if r.get('market')) - n_mkt_up
    seasons = [s for s in ('cur', 'last') if any(r['season'] == s for r in recs)]
    fpl_ids = [int(t) for t in fpl_team_ids]
    teams = sorted(set(fpl_ids) | {r['home'] for r in recs} | {r['away'] for r in recs}, key=str)
    ti = {t: i for i, t in enumerate(teams)}
    T, S = len(teams), len(seasons)
    n_par = S + 1 + 2 * T                     # season levels, home, attack, defence
    si = {s: i for i, s in enumerate(seasons)}
    rows, ys, ws = [], [], []
    for r in recs:
        age = max((as_of - r['date']).total_seconds() / 86400.0, 0.0) if r['date'] else 0.0
        w = 0.5 ** (age / RATING_HALF_LIFE_DAYS)
        if r['season'] == 'last':
            w *= RATING_LAST_SEASON_WEIGHT
        if r.get('market'):
            w *= (MARKET_RATING_WEIGHT_UPCOMING if _market_upcoming(r, before_round)
                  else MARKET_RATING_WEIGHT_PAST)
        for att, dfn, y, home in ((r['home'], r['away'], r['hg'], 1.0), (r['away'], r['home'], r['ag'], 0.0)):
            rows.append((si[r['season']], home, ti[att], ti[dfn]))
            ys.append(max(float(y), 0.0))
            ws.append(w)
    n_obs = len(rows)
    X = np.zeros((n_obs, n_par))
    for k, (s, home, a_i, d_i) in enumerate(rows):
        X[k, s] = 1.0
        X[k, S] = home
        X[k, S + 1 + a_i] = 1.0
        X[k, S + 1 + T + d_i] = 1.0
    y, w = np.array(ys), np.array(ws)

    # Priors: every team toward average; promoted sides toward PROMOTED_PRIOR.
    # A promoted side = a current team with no match last season, judged only
    # when last season is actually loaded and looks complete.
    last_teams = {r['home'] for r in recs if r['season'] == 'last' and not r.get('market')} | \
                 {r['away'] for r in recs if r['season'] == 'last' and not r.get('market')}
    promoted = [t for t in fpl_ids if n_last >= 300 and t not in last_teams]
    if len(promoted) > 4:          # mapping went wrong — don't guess
        print(f"  Team ratings: {len(promoted)} teams missing from last season — "
              f"promoted-side prior skipped")
        promoted = []
    base_rate = float(np.average(y, weights=w)) if w.sum() > 0 else 1.4
    fdr_s = {int(k): v for k, v in (fdr_strength or {}).items()}
    fdr_mean = float(np.mean([fdr_s[t] for t in fpl_ids if t in fdr_s])) if fdr_s else 3.0
    beta0 = np.zeros(n_par)
    prec = np.zeros(n_par)
    for t in teams:
        a_i, d_i = S + 1 + ti[t], S + 1 + T + ti[t]
        m = (PROMOTED_PRIOR_MATCHES if t in promoted else
             RATING_PRIOR_MATCHES if prior_matches is None else prior_matches)
        prec[a_i] = prec[d_i] = m * base_rate
        if t in fdr_s:
            # FPL's view: a stronger team scores more and concedes less
            z = RATING_FDR_PRIOR_SCALE * (fdr_s[t] - fdr_mean)
            beta0[a_i], beta0[d_i] = z, -z
        elif t in promoted:
            beta0[a_i], beta0[d_i] = PROMOTED_PRIOR['att'], PROMOTED_PRIOR['def']
    prec[:S + 1] = 1e-6                        # season levels and home: data only

    beta = beta0.copy()
    beta[:S] = np.log(max(base_rate, 0.1))
    beta[S] = 0.2

    def objective(b):
        eta = X @ b
        return float(np.sum(w * (y * eta - np.exp(eta))) - 0.5 * np.sum(prec * (b - beta0) ** 2))

    obj = objective(beta)
    for _ in range(50):
        lam = np.exp(X @ beta)
        grad = X.T @ (w * (y - lam)) - prec * (beta - beta0)
        hess = (X * (w * lam)[:, None]).T @ X + np.diag(prec)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        t_step = 1.0
        while t_step > 1e-4:
            cand = beta + t_step * step
            c_obj = objective(cand)
            if c_obj >= obj - 1e-9:
                break
            t_step /= 2
        beta, obj = cand, c_obj
        if np.max(np.abs(t_step * step)) < 1e-7:
            break

    mu = float(beta[si['cur']] if 'cur' in si else beta[si['last']])
    home = float(beta[S])
    att = {t: float(beta[S + 1 + ti[t]]) for t in fpl_ids}
    dfn = {t: float(beta[S + 1 + T + ti[t]]) for t in fpl_ids}
    return {'att': att, 'def': dfn, 'home': home, 'mu': mu,
            'league_avg': float(np.exp(mu + home / 2)),
            'n_cur': n_cur, 'n_last': n_last, 'promoted': promoted,
            'n_market_upcoming': n_mkt_up, 'n_market_past': n_mkt_past}


def rating_lambda(ratings, attacker, defender, attacker_venue):
    """Expected goals for `attacker` against `defender`. attacker_venue is
    'home', 'away' or 'neutral'; either team may be None for 'average'."""
    venue = {'home': 1.0, 'away': 0.0}.get(attacker_venue, 0.5) * ratings['home']
    return float(np.exp(ratings['mu'] + venue
                        + (ratings['att'].get(attacker, 0.0) if attacker is not None else 0.0)
                        + (ratings['def'].get(defender, 0.0) if defender is not None else 0.0)))


def compute_team_ratings(fixtures_data, teams_df, xg_ledger=None):
    """Live ratings: this season's ledger + last season's Understat xG +
    stored bookmaker prices. Returns (ratings or None, records) — records
    are kept for the backtest."""
    last = load_last_season_team_xg() if RATING_LAST_SEASON_WEIGHT > 0 else None
    records = build_team_match_records(fixtures_data, xg_ledger, last, teams_df)
    records += load_market_records(fixtures_data, teams_df)
    try:
        ratings = fit_team_ratings(records, list(teams_df['id']),
                                   fdr_strength=fpl_fdr_strength(fixtures_data))
    except Exception as e:
        print(f"  Team ratings fit failed ({e}) — falling back to strength ratings / form")
        ratings = None
    if ratings:
        print(f"  Team ratings fitted from {ratings['n_cur']} matches this season and "
              f"{ratings['n_last']} last season; home advantage x{np.exp(ratings['home']):.2f}"
              + (f"; promoted-side prior for {len(ratings['promoted'])} team(s)"
                 if ratings['promoted'] else '')
              + f"; bookmaker prices for {ratings['n_market_upcoming']} upcoming and "
                f"{ratings['n_market_past']} past matches")
    return ratings, records


# Fixture Outlook's "This season's xG" view: ratings from this season's
# matches alone, held towards average only lightly (this many matches' worth)
# so the first few games can't produce extremes.
SEASON_ONLY_PRIOR_MATCHES = float(os.environ.get('FPL_SEASON_ONLY_PRIOR_MATCHES', '2'))


def season_only_ratings(data):
    """Team ratings from this season's xG alone: no bookmaker prices, no
    FPL difficulty ratings, no last season. For comparison on the Fixture
    Outlook only; everything else uses the full ratings."""
    teams_df = data.get('teams_df')
    recs = [r for r in (data.get('team_match_records') or [])
            if r.get('season') == 'cur' and not r.get('market')]
    if not recs or teams_df is None or teams_df.empty:
        return None
    try:
        return fit_team_ratings(recs, list(teams_df['id']), prior_matches=SEASON_ONLY_PRIOR_MATCHES)
    except Exception as e:
        print(f"  Season-only ratings failed ({type(e).__name__}: {e})")
        return None


# =============================================================================
# EXPECTED CLEAN SHEETS MODEL
# =============================================================================

def build_team_xg_ledger(df_active, gks_per_team=2):
    """
    Per-team, per-match EXPECTED goals for and against, for the whole season
    so far — the input that makes defensive ratings usable weeks earlier than
    actual goals do.

    The trick: a goalkeeper's `expected_goals_conceded` in a match IS his
    team's xGC for that match. So one (rotation-safe: two) keeper per team
    gives a complete xGC ledger for ~40 element-summary calls, and a team's
    xGF in any match is simply the OPPONENT's xGC in the same match. No new
    data source, no scraping.

    Matches are only accepted when the fetched keepers cover 80+ minutes, so
    a split match isn't recorded as half a game's worth of chances.

    Returns {team_id: {fixture_id: {'xgc': float, 'xgf': float|None,
                                    'opponent': int, 'was_home': bool}}}.
    """
    if df_active is None or df_active.empty:
        return {}

    gks = df_active[(df_active['position'] == 'GKP') & (df_active['minutes'] > 0)]
    if gks.empty:
        return {}

    keeper_team = {}
    for tid, grp in gks.groupby('team'):
        for pid in grp.nlargest(gks_per_team, 'minutes')['id'].tolist():
            keeper_team[int(pid)] = int(tid)

    if not keeper_team:
        return {}

    print(f"  Building team xG ledger from {len(keeper_team)} keepers...")
    histories = fetch_player_history_batch(list(keeper_team.keys()))

    # Accumulate xGC and minutes per (team, fixture)
    raw = {}
    for pid, matches in histories.items():
        tid = keeper_team.get(int(pid))
        if tid is None:
            continue
        for m in matches:
            fid = m.get('fixture')
            mins = m.get('minutes') or 0
            if fid is None or mins <= 0:
                continue
            try:
                xgc = float(m.get('expected_goals_conceded') or 0.0)
            except (TypeError, ValueError):
                continue
            slot = raw.setdefault((tid, fid), {'xgc': 0.0, 'mins': 0,
                                               'was_home': bool(m.get('was_home')),
                                               'opponent': m.get('opponent_team')})
            slot['xgc'] += xgc
            slot['mins'] += mins

    # Keep only matches with near-full keeper coverage
    ledger = {}
    for (tid, fid), slot in raw.items():
        if slot['mins'] < 80:
            continue
        ledger.setdefault(tid, {})[fid] = {
            'xgc': slot['xgc'], 'xgf': None,
            'opponent': slot['opponent'], 'was_home': slot['was_home'],
        }

    # A team's xGF in a match is the opponent's xGC in that same match
    for tid, fixtures in ledger.items():
        for fid, rec in fixtures.items():
            opp = rec.get('opponent')
            opp_rec = ledger.get(opp, {}).get(fid) if opp else None
            if opp_rec:
                rec['xgf'] = opp_rec['xgc']

    covered = sum(len(v) for v in ledger.values())
    print(f"  xG ledger: {covered} team-matches across {len(ledger)} teams")
    return ledger


def calculate_team_recent_form(fixtures_data, window=6, xg_ledger=None):
    """
    Per-team attacking/defensive form from FINISHED fixtures this season:
    goals scored and conceded per match plus clean sheets kept over the last
    `window` games. This is the component that makes clean-sheet expectations
    react to form — it re-derives from results at every data refresh.

    When `xg_ledger` (see build_team_xg_ledger) is supplied, scored_pm and
    conceded_pm are taken from EXPECTED goals rather than actual ones. Goals
    are a tiny, high-variance sample over a 6-game window: a promoted side
    with two clean sheets reads as elite on goals and as ordinary on xGC.
    Actual goals and clean sheets are still returned for display.

    Returns {team_id: {scored_pm, conceded_pm, cs, played, basis}}.
    """
    # `finished` only flips once bonus points are applied, which can lag the
    # final whistle by most of a day — long enough for a completed gameweek
    # to be missing from the form window. Scores are final much earlier, so
    # `finished_provisional` is safe for goals and clean sheets.
    finished = sorted(
        [f for f in fixtures_data
         if (f.get('finished') or f.get('finished_provisional'))
         and f.get('team_h_score') is not None
         and f.get('team_a_score') is not None],
        key=lambda f: (f.get('event') or 0, f.get('kickoff_time') or '')
    )
    per_team = {}
    for f in finished:
        h, a = f['team_h'], f['team_a']
        hs, as_ = f['team_h_score'], f['team_a_score']
        per_team.setdefault(h, []).append((hs, as_))
        per_team.setdefault(a, []).append((as_, hs))

    # Fixture ids in chronological order, for aligning the xG ledger
    order = {}
    for f in finished:
        for tid in (f['team_h'], f['team_a']):
            order.setdefault(tid, []).append(f['id'])

    form = {}
    for tid, matches in per_team.items():
        recent = matches[-window:]
        n = len(recent)
        scored = sum(m[0] for m in recent)
        conceded = sum(m[1] for m in recent)
        scored_pm, conceded_pm, basis = scored / n, conceded / n, 'goals'

        # Prefer expected goals when the ledger covers enough of this window
        if xg_ledger:
            team_led = xg_ledger.get(tid, {})
            recent_fids = order.get(tid, [])[-window:]
            xgf_vals = [team_led[fid]['xgf'] for fid in recent_fids
                        if fid in team_led and team_led[fid].get('xgf') is not None]
            xgc_vals = [team_led[fid]['xgc'] for fid in recent_fids
                        if fid in team_led and team_led[fid].get('xgc') is not None]
            if len(xgc_vals) >= max(1, len(recent_fids) // 2):
                conceded_pm = float(np.mean(xgc_vals))
                basis = 'xg'
            if len(xgf_vals) >= max(1, len(recent_fids) // 2):
                scored_pm = float(np.mean(xgf_vals))

        form[tid] = {
            'scored_pm': scored_pm,
            'conceded_pm': conceded_pm,          # what the model uses
            'goals_conceded_pm': conceded / n,   # actual goals, for display
            'xgc_pm': conceded_pm if basis == 'xg' else None,
            'cs': sum(1 for m in recent if m[1] == 0),
            'played': n,
            'basis': basis,
        }
    return form


def calculate_expected_clean_sheets(fixtures_data, teams_df, anchor_gw,
                                    num_gws=5, form_weight=0.6, form_window=6,
                                    odds_lambdas=None, xg_ledger=None, ratings=None):
    """
    Expected clean sheets per team over the next `num_gws` gameweeks.

    With `ratings` (see fit_team_ratings — the normal case), expected goals
    against come straight from the fitted attack/defence/home ratings. The
    static + form blend described below is the fallback when no ratings
    could be fitted.

    Per fixture, expected goals conceded is a multiplicative Poisson rate

        lambda = league_avg_goals x opponent-attack factor x own-defence factor

    and P(clean sheet) = P(Poisson(lambda) = 0) = exp(-lambda). Expected CS
    over the horizon is the SUM of per-fixture probabilities — which makes it
    DGW/BGW aware for free (two fixtures add two chances; a blank adds none).

    STATIC COMPONENT — two sources, in order of preference:
      1. FPL's venue-specific team strength ratings, when they contain real
         values. Pre-season the API can ship these as null/0, which would
         poison every division — so values are coerced to numeric and any
         non-finite or sub-100 entry is treated as missing.
      2. If fewer than half the teams have usable strengths, fall back to the
         per-fixture difficulty ratings (team_h_difficulty/team_a_difficulty),
         which are always present. Difficulty d in 1..5 maps to a base rate
         lambda_static = 0.70 + 0.35 x (d - 1)  →  CS ~50% at d=1, ~25% at
         d=3, ~12% at d=5.

    DYNAMIC COMPONENT — actual goals scored/conceded per match over each
    team's last `form_window` FINISHED games, re-derived at every refresh.
    Form's share ramps with games played (full weight after 3), so
    pre-season it is honestly 100% static and the numbers start moving with
    the first real results.

    Returns {team_id: {xcs, avg_cs_prob, fixtures: [(gw, opp_short, venue,
    cs_prob)], fixture_string, count, recent_conceded_pm, recent_cs,
    recent_played}}.
    """
    if teams_df.empty:
        return {}

    strength_cols = ['strength_attack_home', 'strength_attack_away',
                     'strength_defence_home', 'strength_defence_away']

    # --- Sanitise strengths: numeric, finite, plausibly scaled (FPL uses
    # ~1000-1400; null/0 placeholders mean "not set yet") ---
    st = teams_df.set_index('id').reindex(columns=strength_cols)
    st = st.apply(pd.to_numeric, errors='coerce')
    st = st.where(np.isfinite(st) & (st > 100))

    valid_teams = int(st.notna().all(axis=1).sum())
    strengths_ok = valid_teams >= max(2, len(teams_df) // 2)
    if not strengths_ok and not ratings:
        print(f"  xCS: only {valid_teams}/{len(teams_df)} teams have usable strength "
              f"ratings — falling back to fixture difficulty ratings")

    # Partial gaps in an otherwise-usable table: fill with column means
    if strengths_ok:
        st = st.fillna(st.mean())
        strengths = st.to_dict('index')
        mean_att = float(np.mean([[v['strength_attack_home'], v['strength_attack_away']]
                                  for v in strengths.values()]))
        mean_def = float(np.mean([[v['strength_defence_home'], v['strength_defence_away']]
                                  for v in strengths.values()]))
    else:
        strengths, mean_att, mean_def = {}, 1.0, 1.0

    short = dict(zip(teams_df['id'], teams_df.get('short_name', teams_df['name'])))
    all_ids = list(teams_df['id'])

    recent = calculate_team_recent_form(fixtures_data, window=form_window,
                                        xg_ledger=xg_ledger)
    played_vals = [v['scored_pm'] for v in recent.values() if v['played'] > 0]
    league_avg_goals = float(np.mean(played_vals)) if played_vals else 1.40
    if not np.isfinite(league_avg_goals) or league_avg_goals <= 0:
        league_avg_goals = 1.40
    if ratings:
        league_avg_goals = ratings['league_avg']

    def _w(tid):
        """
        Fallback path only. Effective form weight: n / (n + k), capped at
        `form_weight`. The window holds `form_window` (6) games, so with k=6
        the weight tops out at 6/12 = 50% — FPL's static strengths (or the
        fixture-difficulty fallback) always keep at least half. The old rule
        ramped to full weight after THREE games, which let a two-match sample
        move a team's expected goals conceded by ~40%.
        """
        played = recent.get(tid, {}).get('played', 0)
        if played <= 0:
            return 0.0
        return min(form_weight, played / (played + TEAM_FORM_SHRINK_K))

    def _att_factor(opp_id, opp_venue):
        static = (strengths[opp_id][f'strength_attack_{opp_venue}'] / mean_att
                  if strengths_ok else 1.0)
        w = _w(opp_id)
        form_f = recent.get(opp_id, {}).get('scored_pm', league_avg_goals) / league_avg_goals
        return (1 - w) * static + w * form_f

    def _def_factor(tid, venue):
        # Stronger defence => factor below 1 => lower lambda
        static = (mean_def / strengths[tid][f'strength_defence_{venue}']
                  if strengths_ok else 1.0)
        w = _w(tid)
        form_f = recent.get(tid, {}).get('conceded_pm', league_avg_goals) / league_avg_goals
        return (1 - w) * static + w * form_f

    upcoming_gws = set(range(anchor_gw + 1, anchor_gw + num_gws + 1))
    upcoming = sorted([f for f in fixtures_data if f.get('event') in upcoming_gws],
                      key=lambda f: (f.get('event') or 0, f.get('kickoff_time') or ''))

    result = {tid: {'xcs': 0.0, 'fixtures': [], 'count': 0, 'lams': [], 'gc_pens': []}
              for tid in all_ids}

    def _lam_neutral(tid):
        """Expected goals against an AVERAGE opponent at a neutral venue —
        the baseline each real fixture is compared with."""
        if ratings:
            lam = rating_lambda(ratings, None, tid, 'neutral')
        elif strengths_ok:
            lam = league_avg_goals * 0.5 * (_def_factor(tid, 'home') + _def_factor(tid, 'away'))
        else:
            wT = _w(tid)
            own_form = recent.get(tid, {}).get('conceded_pm', league_avg_goals) / league_avg_goals
            lam = (0.70 + 0.35 * 2) * ((1 - wT) + wT * own_form)
        return float(np.clip(lam if np.isfinite(lam) else league_avg_goals, 0.25, 3.5))

    def _add(tid, opp_id, venue, opp_venue, gw, own_difficulty):
        if tid not in result:
            return
        if ratings:
            # Goals this team concedes = goals the opponent scores
            lam = rating_lambda(ratings, opp_id, tid, opp_venue)
        elif strengths_ok:
            lam = league_avg_goals * _att_factor(opp_id, opp_venue) * _def_factor(tid, venue)
        else:
            # Difficulty-based static rate, still scaled by form on both sides
            d = own_difficulty if own_difficulty in (1, 2, 3, 4, 5) else 3
            lam_static = 0.70 + 0.35 * (d - 1)
            wT, wO = _w(tid), _w(opp_id)
            own_form = recent.get(tid, {}).get('conceded_pm', league_avg_goals) / league_avg_goals
            opp_form = recent.get(opp_id, {}).get('scored_pm', league_avg_goals) / league_avg_goals
            lam = lam_static * ((1 - wT) + wT * own_form) * ((1 - wO) + wO * opp_form)
        if not np.isfinite(lam):
            lam = league_avg_goals
        # Market blend: when the bookmakers have priced THIS specific
        # fixture (this team vs this opponent — could be next GW or a
        # couple out, whatever fetch_market_lambdas found priced), blend our
        # model with the market's goals-against rate (market_blend_weight to
        # the market) — the market prices in team news hours before any
        # stats feed does.
        if odds_lambdas:
            mk = odds_lambdas.get(tid, {}).get(opp_id)
            if mk:
                mw = market_blend_weight(ratings)
                lam = (1 - mw) * lam + mw * mk['lam_against']
        lam = float(np.clip(lam, 0.25, 3.5))
        p_cs = float(np.exp(-lam))
        result[tid]['xcs'] += p_cs
        result[tid]['count'] += 1
        result[tid]['lams'].append(lam)
        result[tid]['gc_pens'].append(float(expected_conceded_deduction(lam)))
        result[tid]['fixtures'].append((gw, short.get(opp_id, '???'),
                                        'H' if venue == 'home' else 'A', p_cs))

    for f in upcoming:
        _add(f['team_h'], f['team_a'], 'home', 'away', f.get('event'),
             f.get('team_h_difficulty'))
        _add(f['team_a'], f['team_h'], 'away', 'home', f.get('event'),
             f.get('team_a_difficulty'))

    for tid, v in result.items():
        v['xcs'] = round(v['xcs'], 2)
        v['avg_cs_prob'] = round(v['xcs'] / v['count'] * 100, 1) if v['count'] else 0.0
        v['lam_avg'] = round(float(np.mean(v['lams'])), 3) if v['lams'] else None
        v['lam_neutral'] = round(_lam_neutral(tid), 3)
        v['cs_prob_neutral'] = round(float(np.exp(-v['lam_neutral'])), 4)
        # Expected goals-conceded deduction (full match), per fixture average
        v['gc_pen_avg'] = round(float(np.mean(v['gc_pens'])), 4) if v['gc_pens'] else None
        v['gc_pen_neutral'] = round(float(expected_conceded_deduction(v['lam_neutral'])), 4)
        v['fixture_string'] = ', '.join(
            f"{opp} ({ven}) {p * 100:.0f}%" for _gw, opp, ven, p in v['fixtures'])
        rec = recent.get(tid, {})
        has_form = bool(rec) and rec.get('played', 0) > 0
        v['recent_conceded_pm'] = round(rec['conceded_pm'], 2) if has_form else None
        v['recent_goals_conceded_pm'] = round(rec.get('goals_conceded_pm', 0), 2) if has_form else None
        v['recent_xgc_pm'] = (round(rec['xgc_pm'], 2)
                              if has_form and rec.get('xgc_pm') is not None else None)
        v['form_basis'] = rec.get('basis') if has_form else None
        v['recent_cs'] = rec.get('cs') if has_form else None
        v['recent_played'] = rec.get('played', 0) if rec else 0

    return result


# =============================================================================
# SNAPSHOT STORE — daily state for ownership/price trend deltas
# =============================================================================

SNAPSHOT_DB_PATH = os.environ.get(
    'FPL_SNAPSHOT_DB',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fpl_snapshots.db')
)
SNAPSHOT_COLS = ['id', 'price', 'ownership', 'total_points', 'form',
                 'transfers_in_gw', 'transfers_out_gw']


def _snapshot_conn():
    conn = sqlite3.connect(SNAPSHOT_DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS player_snapshots (
            snap_date        TEXT NOT NULL,
            player_id        INTEGER NOT NULL,
            gw               INTEGER,
            price            REAL,
            ownership        REAL,
            total_points     INTEGER,
            form             REAL,
            transfers_in_gw  INTEGER,
            transfers_out_gw INTEGER,
            PRIMARY KEY (snap_date, player_id)
        )
    """)
    return conn


def save_daily_snapshot(df_active, gw):
    """
    Append today's player state (one row per player per day, idempotent).
    Bootstrap-static is a point-in-time snapshot — without this, every refresh
    throws away the previous state and trends are unknowable.
    """
    today = datetime.now().strftime('%Y-%m-%d')
    rows = []
    for _, r in df_active[SNAPSHOT_COLS].iterrows():
        rows.append((
            today, int(r['id']), gw,
            None if pd.isna(r['price']) else float(r['price']),
            None if pd.isna(r['ownership']) else float(r['ownership']),
            None if pd.isna(r['total_points']) else int(r['total_points']),
            None if pd.isna(r['form']) else float(r['form']),
            None if pd.isna(r['transfers_in_gw']) else int(r['transfers_in_gw']),
            None if pd.isna(r['transfers_out_gw']) else int(r['transfers_out_gw']),
        ))
    conn = _snapshot_conn()
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO player_snapshots VALUES (?,?,?,?,?,?,?,?,?)", rows
        )
        # Retention: keep 90 days
        conn.execute(
            "DELETE FROM player_snapshots WHERE snap_date < date('now', '-90 days')"
        )
    conn.close()
    print(f"  Snapshot saved for {len(rows)} players ({today})")


# =============================================================================
# BOOKMAKER ODDS — market-implied goal expectations (optional)
# =============================================================================
# Set ODDS_API_KEY (free tier at the-odds-api.com) to enable. Without a key
# everything below is a silent no-op and the models use their own maths.

ODDS_API_KEY = os.environ.get('ODDS_API_KEY', '').strip()
ODDS_API_URL = ("https://api.the-odds-api.com/v4/sports/soccer_epl/odds"
                "?regions=uk&markets=h2h,totals&oddsFormat=decimal")

_ODDS_TEAM_ALIASES = {
    'spurs': 'tottenham', 'tottenham hotspur': 'tottenham',
    'manchester united': 'man utd', 'manchester utd': 'man utd', 'man united': 'man utd',
    'manchester city': 'man city',
    'nottingham forest': "nott'm forest",
    'wolverhampton wanderers': 'wolves', 'wolverhampton': 'wolves',
    'brighton and hove albion': 'brighton', 'brighton & hove albion': 'brighton',
    'west ham united': 'west ham', 'newcastle united': 'newcastle',
    'leeds united': 'leeds', 'afc bournemouth': 'bournemouth',
    'leicester city': 'leicester', 'ipswich': 'ipswich town',
    'sheffield united': 'sheffield utd', 'luton town': 'luton',
}


def _norm_team_name(name):
    n = (name or '').lower().replace(' fc', '').replace('.', '').strip()
    return _ODDS_TEAM_ALIASES.get(n, n)


def match_odds_team_to_fpl(odds_name, fpl_names_by_id):
    """Map a bookmaker team name to an FPL team id (exact, containment,
    then fuzzy). Returns team id or None."""
    target = _norm_team_name(odds_name)
    normed = {tid: _norm_team_name(nm) for tid, nm in fpl_names_by_id.items()}
    for tid, nm in normed.items():
        if nm == target:
            return tid
    for tid, nm in normed.items():
        if nm and (nm in target or target in nm):
            return tid
    import difflib
    best = difflib.get_close_matches(target, list(normed.values()), n=1, cutoff=0.75)
    if best:
        for tid, nm in normed.items():
            if nm == best[0]:
                return tid
    return None


# How much of a priced fixture's expected goals comes from the market (the
# rest from the team ratings). Betting markets price team news within hours
# and are usually the sharpest single-match forecast available.
MARKET_WEIGHT = float(os.environ.get('MARKET_WEIGHT', '0.7'))
# Once the team ratings already carry the market's prices (see
# MARKET_RATING_WEIGHT_UPCOMING), blending the same prices in again at 0.7
# double-counts them: on 2025/26 the anchored ratings alone forecast a priced
# match as well as any blend. A light 0.3 keeps the market's last word on
# late team news.
MARKET_WEIGHT_ANCHORED = float(os.environ.get('MARKET_WEIGHT_ANCHORED', '0.3'))


def market_blend_weight(ratings):
    """Weight on a priced fixture's market expected goals in the xCS and
    goal-environment models."""
    if ratings and ratings.get('n_market_upcoming'):
        return MARKET_WEIGHT_ANCHORED
    return MARKET_WEIGHT

_GOAL_GRID = np.arange(0, 16)


def _poisson_pmf(lam):
    lam = max(float(lam), 1e-9)
    logp = _GOAL_GRID * np.log(lam) - lam - np.cumsum(np.r_[0.0, np.log(_GOAL_GRID[1:])])
    return np.exp(logp)


def _bisect(fn, lo, hi, iters=60):
    """Root of an increasing function on [lo, hi] (clamped to the ends)."""
    f_lo, f_hi = fn(lo), fn(hi)
    if f_lo >= 0:
        return lo
    if f_hi <= 0:
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fn(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def derive_match_lambdas(h2h_probs, total_line, over_prob):
    """
    Expected goals per side from market prices, fitted exactly under
    independent Poisson scoring (the standard model for football scores).

    h2h_probs: de-vigged (p_home, p_draw, p_away). total_line: the over/under
    line (e.g. 2.5). over_prob: de-vigged P(over).

    1. Total: the goal expectation T whose P(total > line) equals the
       market's over price. On a whole-number line (e.g. 3.0) a total equal
       to the line is a push, so over_prob is read as P(over | no push).
    2. Supremacy: the home-minus-away split s of T whose P(home win) -
       P(away win) equals the market's.
    The old straight-line shortcuts (total = line + 1.2 x lean, supremacy =
    1.3 x (pH - pA)) understated favourites by up to ~0.6 goals.
    """
    p_home, _p_draw, p_away = h2h_probs
    line = float(total_line)
    over = float(np.clip(over_prob, 0.02, 0.98))
    is_whole = abs(line - round(line)) < 1e-9

    def over_gap(t):
        pmf = _poisson_pmf(t)
        p_over = pmf[_GOAL_GRID > line].sum()
        if is_whole:
            push = pmf[_GOAL_GRID == int(round(line))].sum()
            p_over = p_over / max(1.0 - push, 1e-9)
        return p_over - over

    lam_total = _bisect(over_gap, 0.3, 8.0)
    target = float(p_home) - float(p_away)

    def sup_gap(sd):
        ph, pa = _poisson_pmf((lam_total + sd) / 2), _poisson_pmf((lam_total - sd) / 2)
        grid = np.outer(ph, pa)
        return (np.tril(grid, -1).sum() - np.triu(grid, 1).sum()) - target

    supremacy = _bisect(sup_gap, -lam_total + 0.02, lam_total - 0.02)
    lam_home = float(np.clip((lam_total + supremacy) / 2, 0.1, 5.0))
    lam_away = float(np.clip((lam_total - supremacy) / 2, 0.1, 5.0))
    return lam_home, lam_away


def _devig(prices):
    """Decimal odds -> normalised implied probabilities."""
    inv = [1.0 / p for p in prices if p and p > 1.0]
    if len(inv) != len(prices) or not inv:
        return None
    total = sum(inv)
    return [v / total for v in inv]


def fetch_market_lambdas(teams_df):
    """
    One call per refresh cycle: for every upcoming EPL match with h2h+totals
    prices, expected goals for and against per team. Returns
    {team_id: {opp_id: {'lam_for': x, 'lam_against': y}}} — every priced
    fixture for a team, not just its nearest one, keyed by opponent so a
    consumer looks up its own known next-N-gameweek opponents against this
    dict rather than assuming only one entry exists. {} when no key / any
    failure.

    How far ahead this actually reaches depends on the bookmakers, not on
    this code: EPL markets are usually posted and liquid for the next
    fixture, sometimes the one after, rarely much beyond that — a market
    can't price news (an injury, a rotation call) that hasn't happened yet.
    So most refreshes this will cover 1-2 fixtures per team, occasionally
    more; consumers should treat a missing (team, opponent) pair as "not
    priced yet", not as an error.
    """
    if not ODDS_API_KEY:
        return {}
    if DATA.get('odds_blocked_until', 0) > time.time():
        return {}
    try:
        r = requests.get(f"{ODDS_API_URL}&apiKey={ODDS_API_KEY}", timeout=15)
        if r.status_code in (401, 429) and _odds_out_of_credits(r):
            DATA['odds_blocked_until'] = _next_month_start_ts()
            print("  Odds API: monthly credits used up — match odds resume on the 1st")
            return {}
        r.raise_for_status()
        events = r.json()
        _note_odds_credits(r.headers)
        remaining = r.headers.get('x-requests-remaining')
        used = r.headers.get('x-requests-last')
        if remaining is not None:
            print(f"  Odds API credits: {used or '?'} used this call, "
                  f"{remaining} remaining this month")
            if remaining.isdigit() and int(remaining) < 20:
                print(f"  WARNING: odds API quota nearly exhausted "
                      f"({remaining} credits left) — market blend will "
                      f"silently stop once it hits 0")
    except Exception as e:
        print(f"  Odds fetch failed (non-fatal): {e}")
        return {}

    # Sorted purely so logs/behaviour are deterministic and the nearest
    # fixture for a team is the first one processed — no longer load-bearing
    # for correctness now that every fixture is kept, but still worth having.
    events = sorted(events, key=lambda ev: ev.get('commence_time') or '')

    fpl_names = dict(zip(teams_df['id'], teams_df['name']))
    out = {}
    n_fixtures = 0
    priced = []
    now = datetime.utcnow()
    for ev in events:
        # In-play prices already carry the score so far — not a forecast
        ko = _to_utc_naive(ev.get('commence_time'))
        if ko is not None and ko <= now:
            continue
        home_id = match_odds_team_to_fpl(ev.get('home_team'), fpl_names)
        away_id = match_odds_team_to_fpl(ev.get('away_team'), fpl_names)
        # Dedup by the (team, opponent) PAIR, not by team alone — this is
        # the change that lets a team carry more than one priced fixture.
        if not home_id or not away_id or away_id in out.get(home_id, {}):
            continue
        # Consensus across every bookmaker listed, not whichever came first:
        # each book's prices are de-vigged, then the median taken.
        h2h_all, totals_by_line = [], {}
        for bm in ev.get('bookmakers', []):
            for mk in bm.get('markets', []):
                if mk.get('key') == 'h2h' and len(mk.get('outcomes', [])) == 3:
                    prices = {o['name']: o['price'] for o in mk['outcomes']}
                    ph = prices.get(ev.get('home_team'))
                    pa = prices.get(ev.get('away_team'))
                    pd_ = prices.get('Draw')
                    if ph and pa and pd_:
                        probs = _devig([ph, pd_, pa])
                        if probs:
                            h2h_all.append(probs)
                if mk.get('key') == 'totals':
                    # Pair Over and Under on the SAME line
                    by_pt = {}
                    for o in mk.get('outcomes', []):
                        if o.get('point') is not None and o.get('name') in ('Over', 'Under'):
                            by_pt.setdefault(float(o['point']), {})[o['name']] = o.get('price')
                    for pt, side in by_pt.items():
                        if side.get('Over') and side.get('Under'):
                            probs = _devig([side['Over'], side['Under']])
                            if probs:
                                totals_by_line.setdefault(pt, []).append(probs[0])
        if not h2h_all or not totals_by_line:
            continue
        h2h = tuple(np.median(np.array(h2h_all), axis=0))
        h2h = tuple(v / sum(h2h) for v in h2h)
        # The most-quoted line (2.5 on ties): most books, most liquid
        line = max(totals_by_line, key=lambda pt: (len(totals_by_line[pt]), -abs(pt - 2.5)))
        lam_h, lam_a = derive_match_lambdas(h2h, line, float(np.median(totals_by_line[line])))
        out.setdefault(home_id, {})[away_id] = {'lam_for': lam_h, 'lam_against': lam_a}
        out.setdefault(away_id, {})[home_id] = {'lam_for': lam_a, 'lam_against': lam_h}
        n_fixtures += 1
        priced.append((fpl_names[home_id], fpl_names[away_id], ev.get('commence_time'), lam_h, lam_a))
    if out:
        print(f"  Market lambdas derived for {n_fixtures} fixtures "
              f"across {len(out)} teams")
    save_market_prices(priced, _season_start_year(), 'odds-api')
    return out


# -----------------------------------------------------------------------------
# Stored bookmaker prices — the team ratings' market data
# -----------------------------------------------------------------------------
# Every priced match is kept (one row per match: the last price before
# kick-off), so the ratings can learn from the market's view of every past
# round, not just the next one. Sources: the odds API above (when a key is
# set) and football-data.co.uk, which publishes pre-match odds for every
# Premier League match (this season and last) and for the coming round —
# free, no key, one small CSV each.
FOOTBALL_DATA_SEASON_URL = 'https://www.football-data.co.uk/mmz4281/{code}/E0.csv'
FOOTBALL_DATA_FIXTURES_URL = 'https://www.football-data.co.uk/fixtures.csv'
FOOTBALL_DATA_REFRESH = float(os.environ.get('FOOTBALL_DATA_REFRESH_HOURS', '12')) * 3600
_FD_1X2 = (('AvgH', 'AvgD', 'AvgA'), ('B365H', 'B365D', 'B365A'), ('PSH', 'PSD', 'PSA'),
           ('BbAvH', 'BbAvD', 'BbAvA'))
_FD_OU = (('Avg>2.5', 'Avg<2.5'), ('B365>2.5', 'B365<2.5'), ('P>2.5', 'P<2.5'),
          ('BbAv>2.5', 'BbAv<2.5'))


def _market_prices_conn():
    conn = sqlite3.connect(SNAPSHOT_DB_PATH, timeout=30)
    conn.execute("""CREATE TABLE IF NOT EXISTS market_prices (
        season INTEGER, home TEXT, away TEXT, kickoff TEXT,
        lam_h REAL, lam_a REAL, source TEXT, fetched_at TEXT,
        PRIMARY KEY (season, home, away))""")
    return conn


def save_market_prices(rows, season, source):
    """Store (home, away, kickoff, lam_h, lam_a) rows. A newer price replaces
    an older one for the same match, except that a football-data price never
    replaces the odds API's (the API's is the later, sharper one)."""
    if not rows:
        return
    now = datetime.utcnow().isoformat(timespec='seconds')
    try:
        conn = _market_prices_conn()
        with conn:
            conn.executemany(
                """INSERT INTO market_prices VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(season, home, away) DO UPDATE SET
                     kickoff = excluded.kickoff, lam_h = excluded.lam_h, lam_a = excluded.lam_a,
                     source = excluded.source, fetched_at = excluded.fetched_at
                   WHERE excluded.source = 'odds-api' OR market_prices.source != 'odds-api'""",
                [(int(season), h, a, str(ko or ''), float(lh), float(la), source, now)
                 for h, a, ko, lh, la in rows])
        conn.close()
    except Exception as e:
        print(f"  Market prices not stored ({type(e).__name__}: {e})")


def _fd_float(v):
    try:
        f = float(v)
        return f if np.isfinite(f) and f > 1.0 else None
    except (TypeError, ValueError):
        return None


def parse_football_data_csv(text):
    """football-data.co.uk CSV -> [(home, away, kickoff, lam_h, lam_a)] for
    Premier League rows with 1X2 and over/under 2.5 prices (the market
    average where given, else Bet365 / Pinnacle). Pre-match prices only."""
    import csv
    out = []
    for r in csv.DictReader(io.StringIO(text.lstrip('\ufeff'))):
        r = {(k or '').strip(): (v or '').strip() for k, v in r.items()}
        if r.get('Div', 'E0') != 'E0' or not r.get('HomeTeam') or not r.get('AwayTeam'):
            continue
        h2h = ou = None
        for cols in _FD_1X2:
            prices = [_fd_float(r.get(c)) for c in cols]
            if all(prices):
                h2h = _devig(prices)
                break
        for cols in _FD_OU:
            prices = [_fd_float(r.get(c)) for c in cols]
            if all(prices):
                ou = _devig(prices)
                break
        if not h2h or not ou:
            continue
        ko = None
        stamp = f"{r.get('Date', '')} {r.get('Time') or '15:00'}"
        for fmt in ('%d/%m/%Y %H:%M', '%d/%m/%y %H:%M'):
            try:
                ko = datetime.strptime(stamp, fmt)
                break
            except ValueError:
                continue
        if ko is None:
            continue
        lam_h, lam_a = derive_match_lambdas(tuple(h2h), 2.5, ou[0])
        # UK local time; the ratings only need the day
        out.append((r['HomeTeam'], r['AwayTeam'], ko.isoformat(timespec='minutes'), lam_h, lam_a))
    return out


def _fd_get(url):
    r = requests.get(url, timeout=20, headers={'User-Agent': 'Mozilla/5.0 (fpl-dashboard)'})
    r.raise_for_status()
    return r.content.decode('utf-8-sig', errors='replace')


def sync_football_data_prices():
    """Pull football-data.co.uk's odds: this season's played matches, the
    coming round, and last season once. At most every
    FOOTBALL_DATA_REFRESH; fails soft (the ratings just use fewer prices)."""
    last = DATA.get('football_data_last_sync', 0)
    if time.time() - last < FOOTBALL_DATA_REFRESH:
        return
    season = _season_start_year()
    code = lambda y: f"{y % 100:02d}{(y + 1) % 100:02d}"
    counts = {}
    try:
        conn = _market_prices_conn()
        have_last = conn.execute("SELECT COUNT(*) FROM market_prices WHERE season = ?",
                                 (season - 1,)).fetchone()[0]
        conn.close()
        jobs = [(season, FOOTBALL_DATA_SEASON_URL.format(code=code(season))),
                (season, FOOTBALL_DATA_FIXTURES_URL)]
        if have_last < 300:
            jobs.append((season - 1, FOOTBALL_DATA_SEASON_URL.format(code=code(season - 1))))
        for yr, url in jobs:
            try:
                rows = parse_football_data_csv(_fd_get(url))
            except Exception as e:
                print(f"  {url} unavailable ({type(e).__name__}: {e})")
                continue
            save_market_prices(rows, yr, 'football-data')
            counts[url.rsplit('/', 1)[-1] if 'fixtures' in url else code(yr)] = len(rows)
    except Exception as e:
        print(f"  football-data.co.uk sync failed ({type(e).__name__}: {e})")
        return
    # Nothing came back: try again in an hour rather than in 12
    DATA['football_data_last_sync'] = (time.time() if counts
                                       else time.time() - FOOTBALL_DATA_REFRESH + 3600)
    if counts:
        print("  Bookmaker prices from football-data.co.uk: "
              + ', '.join(f"{k}: {v}" for k, v in counts.items()))


def _market_team_id(name, lookup):
    """Bookmaker team name -> FPL team id: exact (with the usual aliases),
    or the only FPL name it's a whole-word prefix of ('Hull' -> 'Hull
    City'). No fuzzy matching: a relegated side must not land on a current
    team."""
    n = _norm_team_name(name)
    if n in lookup:
        return lookup[n]
    hits = {t for nm, t in lookup.items() if nm.startswith(n + ' ') or n.startswith(nm + ' ')}
    return hits.pop() if len(hits) == 1 else None


def load_market_records(fixtures_data, teams_df):
    """Stored prices -> rating records flagged 'market' (the market's expected
    goals for each side, in place of xG). This season's are matched to FPL
    fixtures (for their round and whether they've been played); last
    season's are kept where both sides are current Premier League teams."""
    season = _season_start_year()
    try:
        conn = _market_prices_conn()
        rows = conn.execute("SELECT season, home, away, kickoff, lam_h, lam_a FROM market_prices "
                            "WHERE season IN (?, ?)", (season, season - 1)).fetchall()
        conn.close()
    except Exception as e:
        print(f"  Market prices unavailable ({type(e).__name__}: {e})")
        return []
    lookup = {_norm_team_name(n): int(t) for t, n in zip(teams_df['id'], teams_df['name'])}
    by_pair = {(f['team_h'], f['team_a']): f for f in fixtures_data or []}
    now = datetime.utcnow()
    recs = []
    for yr, home, away, ko, lam_h, lam_a in rows:
        h, a = _market_team_id(home, lookup), _market_team_id(away, lookup)
        if h is None or a is None or h == a or lam_h is None or lam_a is None:
            continue
        date = _to_utc_naive(ko)
        if yr == season:
            f = by_pair.get((h, a))
            if f is None:
                continue
            fdate = _to_utc_naive(f.get('kickoff_time')) or date
            played = bool(f.get('finished') or f.get('finished_provisional')
                          or (fdate is not None and fdate < now - timedelta(hours=3)))
            recs.append({'season': 'cur', 'round': f.get('event'), 'date': fdate,
                         'home': h, 'away': a, 'hg': float(lam_h), 'ag': float(lam_a),
                         'market': True, 'played': played})
        else:
            recs.append({'season': 'last', 'round': None, 'date': date, 'home': h, 'away': a,
                         'hg': float(lam_h), 'ag': float(lam_a), 'market': True, 'played': True})
    return recs


# -----------------------------------------------------------------------------
# Player odds — anytime goalscorer prices (optional, needs ODDS_API_KEY)
# -----------------------------------------------------------------------------
# Per-player markets come one match at a time from the odds API's event
# endpoint (1 credit per match per region), so they're pulled at most twice
# per gameweek: once inside 3 days of the deadline and a final time inside
# the last 30 hours, after the press conferences. A 10-match round costs ~20
# credits a gameweek on top of the team odds. If the plan or region doesn't
# carry the market, the pulls stop for a week and projections carry on
# without it.
ODDS_EVENTS_URL = "https://api.the-odds-api.com/v4/sports/soccer_epl/events"
ODDS_EVENT_ODDS_URL = ("https://api.the-odds-api.com/v4/sports/soccer_epl/events/{event_id}/odds"
                       "?regions={regions}&markets=player_goal_scorer_anytime&oddsFormat=decimal")
PLAYER_ODDS_ENABLED = os.environ.get('PLAYER_ODDS', '1') != '0'
PLAYER_ODDS_REGIONS = os.environ.get('PLAYER_ODDS_REGIONS', 'uk')
# Share of next gameweek's expected goals taken from the scorer market (the
# rest from the model). There is no free archive of player odds to test
# this on, so it's an even split rather than a tuned number.
PLAYER_ODDS_WEIGHT = float(os.environ.get('PLAYER_ODDS_WEIGHT', '0.5'))
PLAYER_ODDS_MIN_CREDITS = int(os.environ.get('PLAYER_ODDS_MIN_CREDITS', '60'))
OWN_GOAL_SHARE = 0.03   # of a team's goals, not credited to any scorer


def scorer_odds_due(state, gw, deadline, now=None):
    """Whether to pull scorer prices now for gameweek `gw` (deadline: naive
    UTC). First pull inside 72h of the deadline, final pull inside 30h."""
    now = now or datetime.utcnow()
    state = state or {}
    if deadline is None or state.get('blocked_until', 0) > time.time():
        return False
    hours_left = (deadline - now).total_seconds() / 3600
    if hours_left <= 0 or hours_left > 72:
        return False
    if state.get('gw') != gw or not state.get('fetched_at'):
        return True
    last = _to_utc_naive(state['fetched_at'])
    last_left = (deadline - last).total_seconds() / 3600 if last else 999
    return hours_left <= 30 < last_left


def _scorer_prices(event_odds):
    """Event-odds payload -> {player name: median decimal price}."""
    prices, books = {}, set()
    for bm in event_odds.get('bookmakers') or []:
        for mk in bm.get('markets') or []:
            if mk.get('key') != 'player_goal_scorer_anytime':
                continue
            books.add(bm.get('key'))
            for o in mk.get('outcomes') or []:
                label = str(o.get('name') or '')
                if label.lower() == 'no':
                    continue
                name = o.get('description') or (label if label.lower() != 'yes' else None)
                price = o.get('price')
                if name and price and float(price) > 1.0:
                    prices.setdefault(name, []).append(float(price))
    return {n: float(np.median(v)) for n, v in prices.items()}, books


def scorer_goal_lambdas(prices, home_id, away_id, df_players, team_lams):
    """Anytime-scorer prices for one match -> {fpl id: expected goals}.
    Each price becomes an expected-goals figure (P(scores) = 1 - e^-x), then
    each side's figures are scaled so they add up to the market's expected
    goals for that side, less own goals — which strips out the bookmaker's
    margin. team_lams: {team id: market expected goals} (may be empty)."""
    cands = _person_candidates(df_players[df_players['team'].isin([home_id, away_id])])
    raw = {home_id: {}, away_id: {}}
    unmatched = 0
    for nm, price in prices.items():
        # The price doesn't say which side he plays for: try both squads and
        # keep the clearly better match (a tie is left out)
        found = sorted((lvl, tid, pid) for tid in (home_id, away_id)
                       for pid, lvl in [_match_person(nm, cands.get(tid, []))] if pid is not None)
        if not found or (len(found) > 1 and found[0][0] == found[1][0]):
            unmatched += 1
            continue
        _, tid, pid = found[0]
        p = min(1.0 / price, 0.95)
        raw[tid][int(pid)] = -np.log(1.0 - p)
    out = {}
    for tid, lams in raw.items():
        total = sum(lams.values())
        if total <= 0:
            continue
        target = team_lams.get(tid)
        scale = (float(np.clip(target * (1 - OWN_GOAL_SHARE) / total, 0.5, 1.0))
                 if target else 0.8)
        for pid, lam in lams.items():
            out[pid] = lam * scale
    return out, unmatched


def fetch_scorer_odds(df_players, teams_df, fixtures_data, gw, odds_lambdas):
    """Pull anytime-scorer prices for gameweek `gw`. Returns a state dict:
    {'gw', 'fetched_at', 'lams' {fpl id: expected goals, summed over the
    gameweek}, 'matches', 'books', 'unmatched', 'remaining'} — or one with
    'blocked_until' and 'error' when the plan/region doesn't carry it."""
    now_iso = datetime.utcnow().isoformat(timespec='seconds')
    state = {'gw': gw, 'fetched_at': now_iso, 'lams': {}, 'matches': 0, 'books': [],
             'unmatched': 0, 'remaining': None}
    try:
        r = requests.get(f"{ODDS_EVENTS_URL}?apiKey={ODDS_API_KEY}", timeout=15)
        r.raise_for_status()
        events = r.json()
    except Exception as e:
        print(f"  Scorer odds: event list unavailable ({type(e).__name__}: {e})")
        return None
    teams = {}
    fx_pairs = {(f['team_h'], f['team_a']) for f in fixtures_data or [] if f.get('event') == gw}
    names = dict(zip(teams_df['id'], teams_df['name']))
    for ev in events:
        h = match_odds_team_to_fpl(ev.get('home_team'), names)
        a = match_odds_team_to_fpl(ev.get('away_team'), names)
        if (h, a) in fx_pairs:
            teams[ev['id']] = (h, a)
    books = set()
    for ev_id, (h, a) in teams.items():
        if state['remaining'] is not None and state['remaining'] < PLAYER_ODDS_MIN_CREDITS:
            print(f"  Scorer odds: stopping, {state['remaining']} credits left")
            break
        try:
            rr = requests.get(ODDS_EVENT_ODDS_URL.format(event_id=ev_id, regions=PLAYER_ODDS_REGIONS)
                              + f"&apiKey={ODDS_API_KEY}", timeout=15)
        except Exception as e:
            print(f"  Scorer odds: request failed ({type(e).__name__}: {e})")
            continue
        if rr.status_code in (401, 429) and _odds_out_of_credits(rr):
            print("  Scorer odds: monthly odds credits used up — resuming on the 1st")
            return {**state, 'blocked_until': _next_month_start_ts(),
                    'error': "this month's odds credits are used up; they reset on the 1st"}
        if rr.status_code in (401, 403, 422):
            msg = (rr.text or '')[:200]
            print(f"  Scorer odds not available on this odds API plan/region "
                  f"(HTTP {rr.status_code}: {msg}) — retrying in a week")
            return {**state, 'blocked_until': time.time() + 7 * 86400,
                    'error': f"HTTP {rr.status_code}: {msg}"}
        if rr.status_code != 200:
            print(f"  Scorer odds: HTTP {rr.status_code} for one match")
            continue
        _note_odds_credits(rr.headers)
        rem = rr.headers.get('x-requests-remaining')
        if rem is not None:
            try:
                state['remaining'] = int(float(rem))
            except ValueError:
                pass
        prices, bks = _scorer_prices(rr.json())
        if not prices:
            continue
        books |= bks
        mk_h = (odds_lambdas or {}).get(h, {}).get(a) or {}
        team_lams = {h: mk_h.get('lam_for'), a: mk_h.get('lam_against')} if mk_h else {}
        lams, unmatched = scorer_goal_lambdas(prices, h, a, df_players, team_lams)
        for pid, lam in lams.items():
            state['lams'][pid] = state['lams'].get(pid, 0.0) + lam
        state['matches'] += 1
        state['unmatched'] += unmatched
    state['books'] = sorted(b for b in books if b)
    if teams and not state['matches']:
        # Nothing priced in this region: once per gameweek is enough
        state['blocked_until'] = time.time() + 3 * 86400
        state['error'] = f"no anytime-scorer prices from '{PLAYER_ODDS_REGIONS}' bookmakers"
        print(f"  Scorer odds: {state['error']} — next try in 3 days")
    else:
        print(f"  Scorer odds for GW{gw}: {len(state['lams'])} players in {state['matches']} "
              f"matches from {len(state['books'])} bookmakers ({state['unmatched']} names "
              f"unmatched); credits left: {state['remaining']}")
    return state


# -----------------------------------------------------------------------------
# Odds credits: pacing, and keeping fetched odds through restarts
# -----------------------------------------------------------------------------
# The free plan is 500 credits a month. Every restart used to fetch the odds
# again (and, inside 3 days of a deadline, every match's scorer odds), so a
# month with many deploys or out-of-memory restarts ran dry. Now the odds are
# saved to the log repo (when set up) and read back on start-up, match-odds
# pulls are spaced out by the credits left this month (keeping
# ODDS_SCORER_RESERVE back for scorer odds), and running out waits for the
# monthly reset instead of a fixed number of days.
ODDS_SCORER_RESERVE = int(os.environ.get('ODDS_SCORER_RESERVE', '50'))
ODDS_STATE_PATH = 'odds/state.json'


def _next_month_start_ts():
    now = datetime.utcnow()
    nxt = datetime(now.year + (now.month == 12), now.month % 12 + 1, 1, 0, 5)
    return (nxt - datetime(1970, 1, 1)).total_seconds()


def _odds_out_of_credits(resp):
    t = (getattr(resp, 'text', '') or '')
    return 'OUT_OF_USAGE_CREDITS' in t or 'quota' in t.lower()


def _note_odds_credits(headers):
    rem = (headers or {}).get('x-requests-remaining')
    try:
        if rem is not None:
            DATA['odds_credits'] = {'remaining': int(float(rem)), 'at': time.time(),
                                    'month': datetime.utcnow().strftime('%Y-%m')}
    except (TypeError, ValueError):
        pass


def odds_refresh_interval():
    """Seconds between match-odds pulls: the usual ODDS_REFRESH_INTERVAL, or
    longer when this month's remaining credits (less the scorer reserve)
    wouldn't last at that pace. None = don't pull until the reset."""
    if DATA.get('odds_blocked_until', 0) > time.time():
        return None
    cr = DATA.get('odds_credits') or {}
    if cr.get('month') != datetime.utcnow().strftime('%Y-%m') or cr.get('remaining') is None:
        return ODDS_REFRESH_INTERVAL
    spare = cr['remaining'] - ODDS_SCORER_RESERVE
    if spare < 2:
        return None
    secs_left = max(_next_month_start_ts() - time.time(), 3600)
    return max(ODDS_REFRESH_INTERVAL, secs_left * 2 / spare)


def _int_keys(d):
    return {int(k): v for k, v in (d or {}).items()}


def _gh_put_json(path, payload, message):
    """Create or replace one JSON file in the log repo."""
    import base64
    body = {'message': message, 'content': base64.b64encode(json.dumps(payload).encode('utf-8')).decode('ascii')}
    if MODEL_LOG_BRANCH:
        body['branch'] = MODEL_LOG_BRANCH
    for attempt in range(2):
        r = requests.get(_gh_url(path), headers=_gh_headers(), params=_gh_params(), timeout=20)
        if r.status_code == 200:
            body['sha'] = r.json().get('sha')
        elif r.status_code != 404:
            r.raise_for_status()
        r = requests.put(_gh_url(path), headers=_gh_headers(), json=body, timeout=30)
        if r.status_code in (200, 201):
            return
        if r.status_code != 409 or attempt:
            r.raise_for_status()


def _gh_get_json(path):
    """One JSON file from the log repo, or None when it isn't there."""
    import base64
    r = requests.get(_gh_url(path), headers=_gh_headers(), params=_gh_params(), timeout=20)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return json.loads(base64.b64decode(r.json()['content']).decode('utf-8'))


def save_odds_state_github():
    """Write the latest odds (match and scorer) to the log repo."""
    sc = dict(DATA.get('scorer_odds') or {})
    if sc.get('lams'):
        sc['lams'] = {str(k): float(v) for k, v in sc['lams'].items()}
    lam = {str(t): {str(o): {k: float(v) for k, v in vv.items()} for o, vv in opp.items()}
           for t, opp in (DATA.get('odds_lambdas') or {}).items()}
    payload = {'saved_at': datetime.utcnow().isoformat(timespec='seconds'),
               'odds_lambdas': lam, 'odds_last_refresh': DATA.get('odds_last_refresh', 0),
               'scorer_odds': sc, 'odds_credits': DATA.get('odds_credits'),
               'odds_blocked_until': DATA.get('odds_blocked_until', 0)}
    _gh_put_json(ODDS_STATE_PATH, payload, f"Odds {payload['saved_at']} UTC")



def restore_odds_state_github():
    """Read the saved odds back after a restart. Anything blocked by an
    earlier month's quota is cleared once the month has turned."""
    r = requests.get(_gh_url(ODDS_STATE_PATH), params=_gh_params(), timeout=20,
                     headers={**_gh_headers(), 'Accept': 'application/vnd.github.raw'})
    if r.status_code == 404:
        return False
    r.raise_for_status()
    st = json.loads(r.content.decode('utf-8'))
    now = time.time()
    lam = {int(t): _int_keys(opp) for t, opp in (st.get('odds_lambdas') or {}).items()}
    sc = dict(st.get('scorer_odds') or {})
    if sc.get('lams'):
        sc['lams'] = _int_keys(sc['lams'])
    if sc.get('blocked_until', 0) <= now:
        sc.pop('blocked_until', None)
        sc.pop('error', None)
    with DATA_LOCK:
        if lam and not DATA.get('odds_lambdas'):
            DATA['odds_lambdas'] = lam
            DATA['odds_last_refresh'] = float(st.get('odds_last_refresh') or 0)
        if sc and not DATA.get('scorer_odds'):
            DATA['scorer_odds'] = sc
        if st.get('odds_credits') and not DATA.get('odds_credits'):
            DATA['odds_credits'] = st['odds_credits']
        if (st.get('odds_blocked_until') or 0) > now:
            DATA['odds_blocked_until'] = st['odds_blocked_until']
    print(f"  Odds restored from GitHub (saved {st.get('saved_at')}): {len(lam)} teams priced"
          + (f", scorer odds for GW{sc.get('gw')}" if sc.get('lams') else ''))
    return True


# =============================================================================
# GOAL ENVIRONMENT — fixture-specific expected-goals scaling
# =============================================================================

# Why this exists: a linear "±12% per FDR step" multiplier compresses fixture
# reality. Against a newly promoted side at home, an elite striker's goal
# expectation can be ~1.5-1.8x his average — a 1.18x cap lets one recent
# hattrick outrank the fixture of the season. This model scales attacking
# output by the actual goals a fixture should produce: Poisson-style
# lambda = league_avg x own-attack factor x opponent-defence weakness, with
# both factors blending static strengths and recent results (same machinery
# and same fallbacks as the Expected Clean Sheets model), optionally
# sharpened by bookmaker lambdas when ODDS_API_KEY is set.

ATT_ENV_CLIP = (0.55, 1.80)
_FDR_ENV_FALLBACK = {1: 1.40, 2: 1.18, 3: 1.00, 4: 0.85, 5: 0.72}


def calculate_goal_environment(fixtures_data, teams_df, anchor_gw, num_gws=5,
                               form_weight=0.6, form_window=6, odds_lambdas=None,
                               xg_ledger=None, ratings=None):
    """
    Per-team attacking environment over the next `num_gws` gameweeks. With
    `ratings` (the normal case) a fixture's expected goals come from the
    fitted attack/defence/home ratings; otherwise from the static + form
    blend below.
    Returns {team_id: {'att_env_next', 'att_env_avg', 'opp_next',
    'venue_next', 'n_fixtures'}} where env is expected-goals-scored divided
    by the league average (1.0 = neutral fixture, 1.5 = a fixture that
    should produce 50% more goals than average for this team).
    """
    if teams_df.empty:
        return {}
    strength_cols = ['strength_attack_home', 'strength_attack_away',
                     'strength_defence_home', 'strength_defence_away']
    st = teams_df.set_index('id').reindex(columns=strength_cols)
    st = st.apply(pd.to_numeric, errors='coerce')
    st = st.where(np.isfinite(st) & (st > 100))
    valid_teams = int(st.notna().all(axis=1).sum())
    strengths_ok = valid_teams >= max(2, len(teams_df) // 2)
    if strengths_ok:
        st = st.fillna(st.mean())
        strengths = st.to_dict('index')
        mean_att = float(np.mean([[v['strength_attack_home'], v['strength_attack_away']]
                                  for v in strengths.values()]))
        mean_def = float(np.mean([[v['strength_defence_home'], v['strength_defence_away']]
                                  for v in strengths.values()]))
    else:
        strengths, mean_att, mean_def = {}, 1.0, 1.0

    short = dict(zip(teams_df['id'], teams_df.get('short_name', teams_df['name'])))
    recent = calculate_team_recent_form(fixtures_data, window=form_window,
                                        xg_ledger=xg_ledger)
    played_vals = [v['scored_pm'] for v in recent.values() if v['played'] > 0]
    league_avg = float(np.mean(played_vals)) if played_vals else 1.40
    if not np.isfinite(league_avg) or league_avg <= 0:
        league_avg = 1.40
    if ratings:
        league_avg = ratings['league_avg']

    def _w(tid):
        # Fallback path only: same n/(n+k) shrinkage as the clean-sheet model.
        played = recent.get(tid, {}).get('played', 0)
        if played <= 0:
            return 0.0
        return min(form_weight, played / (played + TEAM_FORM_SHRINK_K))

    def _att_factor(tid, venue):
        static = (strengths[tid][f'strength_attack_{venue}'] / mean_att) if strengths_ok else 1.0
        w = _w(tid)
        # Clip: a single 4-goal fluke shouldn't double a team's rating
        form_f = float(np.clip(
            recent.get(tid, {}).get('scored_pm', league_avg) / league_avg, 0.5, 1.7))
        return (1 - w) * static + w * form_f

    def _opp_def_weakness(opp_id, opp_venue):
        static = (mean_def / strengths[opp_id][f'strength_defence_{opp_venue}']) if strengths_ok else 1.0
        w = _w(opp_id)
        form_f = float(np.clip(
            recent.get(opp_id, {}).get('conceded_pm', league_avg) / league_avg, 0.5, 1.7))
        return (1 - w) * static + w * form_f

    def _own_attack_neutral(tid):
        """The team's own attacking level against an average opponent at a
        neutral venue, relative to the league average — what a player's own
        xG rate already reflects."""
        if ratings:
            return rating_lambda(ratings, tid, None, 'neutral') / league_avg
        if strengths_ok:
            return 0.5 * (_att_factor(tid, 'home') + _att_factor(tid, 'away'))
        w = _w(tid)
        return (1 - w) + w * recent.get(tid, {}).get('scored_pm', league_avg) / league_avg

    upcoming_gws = set(range(anchor_gw + 1, anchor_gw + num_gws + 1))
    upcoming = sorted([f for f in fixtures_data if f.get('event') in upcoming_gws],
                      key=lambda f: (f.get('event') or 0, f.get('kickoff_time') or ''))

    envs = {tid: [] for tid in teams_df['id']}
    mults = {tid: [] for tid in teams_df['id']}
    meta = {tid: {'opp_next': '', 'venue_next': ''} for tid in teams_df['id']}

    def _env_for(tid, opp_id, venue, opp_venue, own_difficulty):
        """(team env, player fixture multiplier) for one fixture.

        env = the team's expected goals in this fixture / league average —
        right for showing a TEAM's goal expectation. A player's xG rate
        already carries his own team's attacking level, so scaling it by env
        would count that level twice. The player multiplier divides it back
        out: this fixture relative to the team's own average fixture, which
        leaves only the opponent and the venue."""
        if ratings:
            lam = rating_lambda(ratings, tid, opp_id, venue)
        elif strengths_ok:
            lam = league_avg * _att_factor(tid, venue) * _opp_def_weakness(opp_id, opp_venue)
        else:
            d = own_difficulty if own_difficulty in (1, 2, 3, 4, 5) else 3
            lam = league_avg * _FDR_ENV_FALLBACK[d]
            # form still bends the fallback
            wT, wO = _w(tid), _w(opp_id)
            own_f = recent.get(tid, {}).get('scored_pm', league_avg) / league_avg
            opp_f = recent.get(opp_id, {}).get('conceded_pm', league_avg) / league_avg
            lam = lam * ((1 - wT) + wT * own_f) * ((1 - wO) + wO * opp_f)
        # Market blend for whichever fixtures are actually priced
        if odds_lambdas:
            mk = odds_lambdas.get(tid, {}).get(opp_id)
            if mk:
                mw = market_blend_weight(ratings)
                lam = (1 - mw) * lam + mw * mk['lam_for']
        if not np.isfinite(lam):
            lam = league_avg
        own = _own_attack_neutral(tid)
        mult = lam / (league_avg * own) if own and np.isfinite(own) and own > 0 else lam / league_avg
        return (float(np.clip(lam / league_avg, *ATT_ENV_CLIP)),
                float(np.clip(mult, *ATT_ENV_CLIP)))

    # Per-fixture detail as well as the aggregate. The clean-sheet model
    # already emits this; the attacking side needs it too so a grid can show
    # gameweek-by-gameweek expected goals rather than one averaged multiplier.
    per_fixture = {tid: [] for tid in envs}

    for f in upcoming:
        h, a = f['team_h'], f['team_a']
        gw = f.get('event')
        if h in envs:
            env, mult = _env_for(h, a, 'home', 'away', f.get('team_h_difficulty'))
            if not envs[h]:
                meta[h] = {'opp_next': short.get(a, '???'), 'venue_next': 'H'}
            envs[h].append(env)
            mults[h].append(mult)
            per_fixture[h].append((gw, short.get(a, '???'), 'H', env))
        if a in envs:
            env, mult = _env_for(a, h, 'away', 'home', f.get('team_a_difficulty'))
            if not envs[a]:
                meta[a] = {'opp_next': short.get(h, '???'), 'venue_next': 'A'}
            envs[a].append(env)
            mults[a].append(mult)
            per_fixture[a].append((gw, short.get(h, '???'), 'A', env))

    out = {}
    for tid, vals in envs.items():
        mv = mults[tid]
        out[tid] = {
            'att_env_next': round(vals[0], 3) if vals else 1.0,
            'att_env_avg': round(float(np.mean(vals)), 3) if vals else 1.0,
            # Player-level fixture multipliers (see _env_for)
            'fix_mult_next': round(mv[0], 3) if mv else 1.0,
            'fix_mult_avg': round(float(np.mean(mv)), 3) if mv else 1.0,
            'n_fixtures': len(vals),
            'fixtures': per_fixture.get(tid, []),
            'league_avg_goals': round(float(league_avg), 3),
            **meta[tid],
        }
    return out


# =============================================================================
# MODEL CALIBRATION — log projections, score them once results are in
# =============================================================================

def log_projections(df_active, target_gw):
    """
    Record this refresh's next-GW projections (ours and FPL's ep_next) for
    the gameweek being planned. INSERT OR REPLACE means the last write
    before the deadline is the one that gets scored — exactly the number a
    user would have acted on.
    """
    conn = _snapshot_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS projection_log (
            gw        INTEGER NOT NULL,
            player_id INTEGER NOT NULL,
            proj      REAL,
            fpl_ep    REAL,
            PRIMARY KEY (gw, player_id)
        )""")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS actual_points (
            gw        INTEGER NOT NULL,
            player_id INTEGER NOT NULL,
            pts       INTEGER,
            PRIMARY KEY (gw, player_id)
        )""")
    rows = []
    for r in df_active.itertuples():
        proj = getattr(r, 'proj_pts_next', None)
        ep = getattr(r, 'ep_next', None)
        rows.append((int(target_gw), int(r.id),
                     None if pd.isna(proj) else float(proj),
                     None if pd.isna(ep) else float(ep)))
    with conn:
        conn.executemany("INSERT OR REPLACE INTO projection_log VALUES (?,?,?,?)", rows)
    conn.close()


def log_actual_points(df_active, current_gw_num):
    """
    Record realised points for the in-flight gameweek from bootstrap's
    event_points. Overwritten each refresh while the GW runs, so the stored
    values converge to finals without needing to detect 'finished'.
    """
    if 'event_points' not in df_active.columns:
        return
    conn = _snapshot_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS actual_points (
            gw INTEGER NOT NULL, player_id INTEGER NOT NULL, pts INTEGER,
            PRIMARY KEY (gw, player_id))""")
    rows = [(int(current_gw_num), int(r.id),
             int(r.event_points) if pd.notna(r.event_points) else None)
            for r in df_active.itertuples()]
    with conn:
        conn.executemany("INSERT OR REPLACE INTO actual_points VALUES (?,?,?)", rows)
    conn.close()


def _rate(total, minutes):
    """Per-90 rate, safe at zero minutes."""
    return (total / minutes * 90.0) if minutes and minutes > 0 else 0.0


def reconstruct_player_frame(histories, meta, upto_round, recent_window=None):
    """
    Rebuild every player's state EXACTLY as it stood before `upto_round`.

    This is what lets the model be scored without any stored logs. Each
    element-summary history row carries that player's minutes, xG, xA,
    bonus, saves, conceded, clean sheets and defensive contribution for one
    match, tagged with its round. Filtering to rounds strictly BELOW the
    target and re-deriving the per-90 rates reproduces the inputs the engine
    would have had at that deadline.

    The one rule that matters: `round < upto_round`, everywhere, with no
    exceptions. A single leaked row turns the whole exercise into nonsense
    that looks impressive.

    Not reconstructable: `avail_pct`. FPL does not archive
    chance_of_playing per round, so injury flags as they stood at the time
    are gone. Everyone is treated as fully available, which means the
    backtest is mildly pessimistic — it projects points for players who were
    flagged and did not play. That inflates error for every model equally,
    so comparisons between models stay fair even though the absolute MAE is
    a little worse than live performance would be.
    """
    rows = []
    for pid, hist in histories.items():
        prior = [h for h in hist if (h.get('round') or 0) < upto_round]
        if not prior:
            continue
        m = meta.get(pid)
        if not m:
            continue

        mins = sum((h.get('minutes') or 0) for h in prior)
        if mins <= 0:
            continue

        f = lambda k: sum(float(h.get(k) or 0) for h in prior)
        # Same start-rate / minutes-share logic as the live app
        sec = minutes_security_one(prior, recent_window) or {}

        dc_vals = [float(h.get('defensive_contribution') or 0) for h in prior
                   if (h.get('minutes') or 0) > 0]
        dc_mean = (sum(dc_vals) / len(dc_vals)) if dc_vals else 0.0
        dc_var = (sum((v - dc_mean) ** 2 for v in dc_vals) / (len(dc_vals) - 1)
                  ) if len(dc_vals) > 1 else 0.0
        thr = 10 if m['position'] in ('GKP', 'DEF') else 12
        full = [h for h in prior if (h.get('minutes') or 0) >= 60]

        rows.append({
            'id': pid,
            'position': m['position'],
            'team': m['team'],
            'web_name': m['web_name'],
            'pen_rank': m.get('pen_rank'),
            'price': m.get('price'),
            'minutes': mins,
            # Season totals to date: the engine's position priors are pooled
            # from these, so without them every prior but saves read zero.
            'expected_goals': f('expected_goals'),
            'expected_assists': f('expected_assists'),
            'bonus': f('bonus'),
            'clean_sheets': f('clean_sheets'),
            'goals_conceded': f('goals_conceded'),
            'defensive_contribution': f('defensive_contribution'),
            'xg_per_90': _rate(f('expected_goals'), mins),
            'xa_per_90': _rate(f('expected_assists'), mins),
            'bonus_per_90': _rate(f('bonus'), mins),
            'cs_per_90': _rate(f('clean_sheets'), mins),
            'gc_per_90': _rate(f('goals_conceded'), mins),
            'saves': f('saves'),
            'defcon_per_90': _rate(f('defensive_contribution'), mins),
            'defcon_per_90_games': _rate(f('defensive_contribution'), mins),
            'defcon_var': dc_var,
            'qualifying_games': len(dc_vals),
            'starts_60': len(full),
            'bonus_games_60': sum(1 for h in full
                                  if (h.get('defensive_contribution') or 0) >= thr),
            'bonus_threshold': thr,
            # Availability is unknowable after the fact — see docstring.
            'avail_pct': 100.0,
            'recent_minutes_pct': sec.get('recent_minutes_pct'),
            'start_rate': sec.get('start_rate'),
            'p60_rate': sec.get('p60_rate'),
            'p_any_rate': sec.get('p_any_rate'),
        })
    return pd.DataFrame(rows)


def _fixtures_as_of(fixtures_data, upto_round):
    """
    Fixture list as it looked before `upto_round`: results from earlier
    rounds stay finished, everything from the target round onward is marked
    unplayed so team-form functions cannot see the future.
    """
    out = []
    for f in fixtures_data:
        g = dict(f)
        if (g.get('event') or 0) >= upto_round:
            g['finished'] = False
            g['finished_provisional'] = False
            g['team_h_score'] = None
            g['team_a_score'] = None
        out.append(g)
    return out


def _backtest_fixture_context(g, fixtures_data, teams_df, xg_ledger=None, team_records=None):
    """
    Everything fixture-related the backtest needs for gameweek `g`, built
    only from what was known before it: refitted team ratings, clean-sheet
    and goal-environment models, FDRs and fixture counts. Split out so the
    parameter sweep can build it once per gameweek and reuse it for every
    setting it tries.
    """
    hist_fx = _fixtures_as_of(fixtures_data, g)
    rat = None
    if team_records:
        kicks = [_to_utc_naive(f.get('kickoff_time')) for f in fixtures_data
                 if (f.get('event') or 0) == g]
        kicks = [k for k in kicks if k is not None]
        try:
            rat = fit_team_ratings(team_records, list(teams_df['id']), before_round=g,
                                   as_of=min(kicks) if kicks else None,
                                   fdr_strength=fpl_fdr_strength(fixtures_data))
        except Exception as e:
            print(f"  backtest GW{g} ratings failed: {e}")
    try:
        xcs = calculate_expected_clean_sheets(hist_fx, teams_df, g - 1, num_gws=1,
                                              xg_ledger=xg_ledger, ratings=rat)
        genv = calculate_goal_environment(hist_fx, teams_df, g - 1, num_gws=1,
                                          xg_ledger=xg_ledger, ratings=rat)
    except Exception as e:
        print(f"  backtest GW{g} team models failed: {e}")
        xcs, genv = {}, {}

    tgt = [f for f in fixtures_data if (f.get('event') or 0) == g]
    fdr_h = {f['team_h']: f.get('team_a_difficulty', 3) for f in tgt}
    fdr_a = {f['team_a']: f.get('team_h_difficulty', 3) for f in tgt}
    att_fdr = {**fdr_h, **fdr_a}
    counts = Counter()
    for f in tgt:
        counts[f['team_h']] += 1
        counts[f['team_a']] += 1
    return {'xcs': xcs, 'genv': genv, 'tgt': tgt, 'att_fdr': att_fdr, 'counts': counts}


def _apply_fixture_context(frame, ctx):
    """Write a gameweek's fixture context onto a reconstructed frame (in place)."""
    genv, xcs, att_fdr, counts = ctx['genv'], ctx['xcs'], ctx['att_fdr'], ctx['counts']
    team_env = lambda t, k, d: (genv.get(t, {}) or {}).get(k, d)
    frame['next_att_fdr'] = frame['team'].map(att_fdr).fillna(3.0)
    frame['next_def_fdr'] = frame['next_att_fdr']
    frame['att_env_next'] = frame['team'].map(lambda t: team_env(t, 'att_env_avg', 1.0)).fillna(1.0)
    frame['fix_mult_next'] = frame['team'].map(lambda t: team_env(t, 'fix_mult_avg', 1.0)).fillna(1.0)
    frame['cs_prob_next'] = frame['team'].map(
        lambda t: ((xcs.get(t, {}) or {}).get('avg_cs_prob') or 0) / 100.0).replace(0, np.nan)
    frame['cs_prob_neutral'] = frame['team'].map(
        lambda t: (xcs.get(t, {}) or {}).get('cs_prob_neutral'))
    frame['gc_pen_next'] = frame['team'].map(lambda t: (xcs.get(t, {}) or {}).get('gc_pen_avg'))
    frame['gc_pen_neutral'] = frame['team'].map(lambda t: (xcs.get(t, {}) or {}).get('gc_pen_neutral'))
    frame['next_fixture_count'] = frame['team'].map(counts).fillna(0)
    frame['fixture_count'] = frame['next_fixture_count']
    for c in ('att_fdr_5', 'def_fdr_5'):
        frame[c] = 3.0
    frame['att_env_5'] = 1.0
    frame['cs_prob_5'] = 0.25
    frame['fixture_count_8'] = 8
    return frame


def run_projection_backtest(histories, meta, fixtures_data, teams_df,
                            gws, priors=None, recent_window=None, xg_ledger=None,
                            team_records=None):
    """
    Walk forward one gameweek at a time: rebuild the inputs, project, then
    score against what actually happened — using the SAME fixture model the
    live projection uses (player fixture multiplier, clean-sheet model, xG
    ledger, blank/double counts).

    Reported alongside the model, and this is the part that matters, are two
    naive baselines — predict each player's points-per-game to date, and
    predict the positional average. If the model cannot beat "just use his
    PPG", the modelling layer is not earning its place.

    Error is reported as RMSE (squared error) first and MAE second. The
    projection is an AVERAGE (expected points), and squared error is the
    measure an average minimises; MAE is minimised by the median, and most
    FPL scores are 1-2, so tuning on MAE rewards flat projections that
    underrate hauls. Rank metrics (Spearman, top-20) are included because
    every decision the app makes is a ranking decision.

    Calibration checks the two sub-models directly: predicted vs actual
    goals, and clean-sheet probability vs how often clean sheets happened
    (with a Brier score against a "league-average rate" baseline).

    The xG ledger is safe to pass whole: team form only reads fixtures that
    had finished before the target round (see _fixtures_as_of). Team
    ratings are refitted for every gameweek from `team_records` (last
    season + this season's matches BEFORE that round, dated at its first
    kickoff), so they never see the result being predicted.
    Known limits: availability flags and penalty order are today's (FPL
    doesn't archive them), and market odds aren't replayed.

    Returns (per_gw_rows, player_rows, calibration).
    """
    results, player_rows = [], []
    goal_pairs, cs_pairs = [], []
    for g in gws:
        frame = reconstruct_player_frame(histories, meta, g, recent_window)
        if frame.empty or len(frame) < 30:
            continue

        ctx = _backtest_fixture_context(g, fixtures_data, teams_df, xg_ledger, team_records)
        _apply_fixture_context(frame, ctx)
        xcs, tgt = ctx['xcs'], ctx['tgt']

        parts = {}
        try:
            _, proj, _, _, _, _ = compute_expected_points(
                frame, gw_elapsed=max(g - 1, 1), priors=priors or {}, components_out=parts)
        except Exception as e:
            print(f"  backtest GW{g} projection failed: {e}")
            continue

        rows_g = {pid: [h for h in hist if (h.get('round') or 0) == g]
                  for pid, hist in histories.items()}
        actual = {pid: sum(h.get('total_points') or 0 for h in rs) for pid, rs in rows_g.items()}
        goals_act = {pid: sum(h.get('goals_scored') or 0 for h in rs) for pid, rs in rows_g.items()}

        frame = frame.assign(proj=proj.values)
        gpts = frame['position'].map(GOAL_POINTS).fillna(4)
        frame['pred_goals'] = (pd.to_numeric(parts.get('xp_goals'), errors='coerce')
                               .fillna(0).values / gpts.values)
        frame['actual'] = frame['id'].map(actual)
        frame['goals_actual'] = frame['id'].map(goals_act).fillna(0)
        frame['gw_label'] = f"GW{g}"
        frame['mins_played'] = frame['id'].map(
            {pid: sum(h.get('minutes') or 0 for h in rs) for pid, rs in rows_g.items()}).fillna(0)
        # Only players whose team actually had a fixture that week
        frame = frame[(frame['next_fixture_count'] > 0) & frame['actual'].notna()]
        if len(frame) < 30:
            continue
        goal_pairs += list(zip(frame['pred_goals'], frame['goals_actual']))

        # Clean sheets, team level: every fixture this week, with the
        # league's clean-sheet rate to date as the naive baseline.
        prior_fin = [f for f in fixtures_data if (f.get('event') or 0) < g
                     and f.get('team_h_score') is not None and f.get('team_a_score') is not None]
        base_cs = (sum((f['team_a_score'] == 0) + (f['team_h_score'] == 0) for f in prior_fin)
                   / (2 * len(prior_fin))) if prior_fin else 0.25
        for f in tgt:
            if f.get('team_h_score') is None or f.get('team_a_score') is None:
                continue
            for tid, conceded in ((f['team_h'], f['team_a_score']),
                                  (f['team_a'], f['team_h_score'])):
                fx_list = (xcs.get(tid, {}) or {}).get('fixtures') or []
                p = [q for (_gw, _o, _v, q) in fx_list]
                if p:
                    cs_pairs.append((float(np.mean(p)), 1.0 if conceded == 0 else 0.0, base_cs))

        # Naive baselines
        frame['base_ppg'] = frame.apply(
            lambda r: sum(h.get('total_points') or 0
                          for h in histories[r['id']] if (h.get('round') or 0) < g)
            / max(sum(1 for h in histories[r['id']] if (h.get('round') or 0) < g), 1), axis=1)
        # Positional baseline must come from PRIOR rounds. Averaging this
        # gameweek's actuals would hand the baseline the answers and make
        # the model look worse than it is by comparison.
        _prior_pos = {}
        for _pos in frame['position'].unique():
            _ids = set(frame[frame['position'] == _pos]['id'])
            _pts = [h.get('total_points') or 0 for pid in _ids
                    for h in histories.get(pid, []) if (h.get('round') or 0) < g]
            _prior_pos[_pos] = (sum(_pts) / len(_pts)) if _pts else 0.0
        frame['base_pos'] = frame['position'].map(_prior_pos)
        # Baselines are per match; a double counts twice
        frame['base_ppg'] = frame['base_ppg'] * frame['next_fixture_count']
        frame['base_pos'] = frame['base_pos'] * frame['next_fixture_count']

        err = (frame['proj'] - frame['actual'])
        rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
        top20_proj = set(frame.nlargest(20, 'proj')['id'])
        top20_act = set(frame.nlargest(20, 'actual')['id'])
        spear = frame[['proj', 'actual']].corr(method='spearman').iloc[0, 1]

        # Per-player detail: what the model said, what he actually got.
        for _r in frame.itertuples():
            player_rows.append({
                'gw': _r.gw_label,
                'web_name': _r.web_name,
                'position': _r.position,
                'proj': round(float(_r.proj), 2),
                'actual': int(_r.actual),
                'diff': round(float(_r.actual) - float(_r.proj), 2),
                'minutes_played': int(_r.mins_played),
            })

        results.append({
            'gw': g,
            'players': len(frame),
            'rmse': round(rmse(err), 3),
            'mae': round(err.abs().mean(), 3),
            'bias': round(err.mean(), 3),
            'spearman': round(float(spear) if pd.notna(spear) else 0, 3),
            'top20': len(top20_proj & top20_act),
            'rmse_ppg': round(rmse(frame['base_ppg'] - frame['actual']), 3),
            'rmse_pos': round(rmse(frame['base_pos'] - frame['actual']), 3),
            'mae_ppg': round((frame['base_ppg'] - frame['actual']).abs().mean(), 3),
            'mae_pos': round((frame['base_pos'] - frame['actual']).abs().mean(), 3),
        })
    return results, player_rows, _backtest_calibration(goal_pairs, cs_pairs)


def _backtest_calibration(goal_pairs, cs_pairs):
    """Bucketed predicted-vs-actual tables for goals and clean sheets."""
    out = {'goals': [], 'cs': [], 'n_goals': len(goal_pairs), 'n_cs': len(cs_pairs)}
    if goal_pairs:
        gp = pd.DataFrame(goal_pairs, columns=['pred', 'act'])
        out['goals_pred_total'] = round(float(gp['pred'].sum()), 1)
        out['goals_act_total'] = int(gp['act'].sum())
        bins = [-0.001, 0.1, 0.25, 0.5, 10]
        labels = ['under 0.10', '0.10-0.25', '0.25-0.50', '0.50+']
        gp['bucket'] = pd.cut(gp['pred'], bins=bins, labels=labels)
        for lab, grp in gp.groupby('bucket', observed=True):
            out['goals'].append({'bucket': str(lab), 'n': len(grp),
                                 'pred': round(float(grp['pred'].mean()), 3),
                                 'actual': round(float(grp['act'].mean()), 3)})
    if cs_pairs:
        cp = pd.DataFrame(cs_pairs, columns=['p', 'cs', 'base'])
        out['cs_brier'] = round(float(np.mean((cp['p'] - cp['cs']) ** 2)), 4)
        out['cs_brier_base'] = round(float(np.mean((cp['base'] - cp['cs']) ** 2)), 4)
        bins = [-0.001, 0.2, 0.3, 0.4, 1.0]
        labels = ['under 20%', '20-30%', '30-40%', '40%+']
        cp['bucket'] = pd.cut(cp['p'], bins=bins, labels=labels)
        for lab, grp in cp.groupby('bucket', observed=True):
            out['cs'].append({'bucket': str(lab), 'n': len(grp),
                              'pred': round(float(grp['p'].mean()) * 100, 1),
                              'actual': round(float(grp['cs'].mean()) * 100, 1)})
    return out


# =============================================================================
# MODEL LAB — feature store, replay engine, parameter sweep
# =============================================================================
# The engine's constants (FDR ratio, shrinkage k) are judgement calls. This
# stores the exact inputs behind every logged projection so they can be
# REPLAYED under different constants and scored against realised points —
# converting the model from "plausible" to "measured".

FEATURE_COLS = ['id', 'position', 'minutes', 'avail_pct', 'recent_minutes_pct',
                'start_rate', 'p60_rate', 'p_any_rate', 'xg_per_90', 'xa_per_90', 'cs_per_90', 'gc_per_90',
                'bonus_threshold', 'defcon_per_90', 'hit_rate', 'qualifying_games',
                'cs_prob_next', 'cs_prob_5',
                'saves', 'bonus_per_90', 'next_att_fdr', 'next_def_fdr',
                'att_env_next', 'fix_mult_next', 'next_fixture_count', 'cs_prob_neutral',
                'gc_pen_next', 'gc_pen_neutral',
                'pen_rank', 'expected_goals', 'expected_assists',
                'clean_sheets', 'goals_conceded', 'bonus', 'defensive_contribution', 'price']


# =============================================================================
# MODEL vs FPL — saved projections and their scoring
# =============================================================================
# Before each deadline the app saves, for every player, its own next-GW
# projection and FPL's (ep_next). When the gameweek has finished both are
# scored against the points actually scored, read from FPL's live endpoint
# (re-fetchable at any time, so only the projections need keeping — FPL
# doesn't archive its old xP). Render wipes the server's disk on every
# deploy, so the projections are also kept in a private GitHub repo when
# FPL_LOG_GITHUB_TOKEN and FPL_LOG_REPO are set: one small CSV per
# gameweek, read back on every start-up.
MODEL_LOG_TOKEN = os.environ.get('FPL_LOG_GITHUB_TOKEN', '').strip()
MODEL_LOG_REPO = os.environ.get('FPL_LOG_REPO', '').strip()
MODEL_LOG_BRANCH = os.environ.get('FPL_LOG_BRANCH', '').strip()
MODEL_LOG_DIR = 'projections'
MODEL_LOG_FINAL_HOURS = 24      # save after every refresh this close to the deadline
MODEL_SCORE_MIN_PLAYERS = 50
# While a saved gameweek is waiting for its results, check this often
# (one small fixtures request) instead of only on the 3-hourly refresh
MODEL_SCORE_CHECK_SECONDS = 20 * 60
GITHUB_API = 'https://api.github.com'
_PRED_FIELDS = ['player_id', 'web_name', 'team', 'position', 'proj', 'fpl_ep', 'logged_at']


def model_log_enabled():
    return bool(MODEL_LOG_TOKEN and MODEL_LOG_REPO)


def _gh_headers():
    return {'Authorization': f'Bearer {MODEL_LOG_TOKEN}', 'Accept': 'application/vnd.github+json',
            'X-GitHub-Api-Version': '2022-11-28'}


def _gh_url(path):
    return f"{GITHUB_API}/repos/{MODEL_LOG_REPO}/contents/{path}"


def _gh_params():
    return {'ref': MODEL_LOG_BRANCH} if MODEL_LOG_BRANCH else None


def prediction_rows(df_active):
    """{player id: (app projection, FPL ep_next)} plus names, for one gameweek."""
    rows, names = {}, {}
    for r in df_active.itertuples():
        proj, ep = getattr(r, 'proj_pts_next', None), getattr(r, 'ep_next', None)
        rows[int(r.id)] = (None if proj is None or pd.isna(proj) else round(float(proj), 3),
                           None if ep is None or pd.isna(ep) else round(float(ep), 3))
        names[int(r.id)] = (r.web_name, getattr(r, 'team_name', ''), r.position)
    return rows, names


def save_predictions_github(gw, rows, names, logged_at):
    """Write projections/gwNN.csv to the log repo (create or update)."""
    import base64
    import csv
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=_PRED_FIELDS)
    w.writeheader()
    for pid, (proj, ep) in rows.items():
        nm, team, pos = names.get(pid, ('', '', ''))
        w.writerow({'player_id': pid, 'web_name': nm, 'team': team, 'position': pos,
                    'proj': '' if proj is None else proj, 'fpl_ep': '' if ep is None else ep,
                    'logged_at': logged_at})
    path = f"{MODEL_LOG_DIR}/gw{int(gw):02d}.csv"
    body = {'message': f"GW{gw} projections ({logged_at} UTC)",
            'content': base64.b64encode(buf.getvalue().encode('utf-8')).decode('ascii')}
    if MODEL_LOG_BRANCH:
        body['branch'] = MODEL_LOG_BRANCH
    for attempt in range(2):      # a second worker may have written in between
        r = requests.get(_gh_url(path), headers=_gh_headers(), params=_gh_params(), timeout=20)
        if r.status_code == 200:
            body['sha'] = r.json().get('sha')
        elif r.status_code != 404:
            r.raise_for_status()
        r = requests.put(_gh_url(path), headers=_gh_headers(), json=body, timeout=20)
        if r.status_code in (200, 201):
            return
        if r.status_code != 409 or attempt:
            r.raise_for_status()


def _parse_prediction_csv(text):
    import csv
    rows, logged_at = {}, None
    num = lambda v: float(v) if v not in (None, '') else None
    for r in csv.DictReader(io.StringIO(text)):
        try:
            rows[int(r['player_id'])] = (num(r.get('proj')), num(r.get('fpl_ep')))
        except (TypeError, ValueError):
            continue
        logged_at = logged_at or r.get('logged_at')
    return rows, logged_at


def load_predictions_github(known_shas):
    """New or changed gameweek files from the log repo: {gw: {rows, logged_at,
    sha}}. known_shas skips files already loaded."""
    import base64
    r = requests.get(_gh_url(MODEL_LOG_DIR), headers=_gh_headers(), params=_gh_params(), timeout=20)
    if r.status_code == 404:
        return {}
    r.raise_for_status()
    out = {}
    for item in r.json() or []:
        m = re.match(r'gw(\d+)\.csv$', item.get('name', ''))
        if not m or item.get('type') != 'file':
            continue
        gw = int(m.group(1))
        if known_shas.get(gw) == item.get('sha'):
            continue
        f = requests.get(_gh_url(item['path']), headers=_gh_headers(), params=_gh_params(), timeout=20)
        f.raise_for_status()
        rows, logged_at = _parse_prediction_csv(base64.b64decode(f.json()['content']).decode('utf-8'))
        out[gw] = {'rows': rows, 'logged_at': logged_at, 'sha': item.get('sha'), 'source': 'github'}
    return out


def load_predictions_local():
    """Projections in the server's own database (lost on deploy)."""
    try:
        conn = _snapshot_conn()
        got = conn.execute("SELECT gw, player_id, proj, fpl_ep FROM projection_log").fetchall()
        conn.close()
    except Exception:
        return {}
    out = {}
    for gw, pid, proj, ep in got:
        out.setdefault(int(gw), {'rows': {}, 'logged_at': None, 'sha': None, 'source': 'server'})
        out[int(gw)]['rows'][int(pid)] = (proj, ep)
    return out


def fetch_gw_actuals(gw):
    """{player id: (points, minutes)} for a gameweek, from FPL's live endpoint."""
    r = requests.get(f"{FPL_BASE_URL}/event/{int(gw)}/live/", timeout=20)
    r.raise_for_status()
    out = {}
    for e in (r.json() or {}).get('elements') or []:
        st = e.get('stats') or {}
        out[int(e['id'])] = (int(st.get('total_points') or 0), int(st.get('minutes') or 0))
    return out


def _spearman(x, y):
    if len(x) < 5:
        return None
    v = pd.DataFrame({'x': x, 'y': y}).corr(method='spearman').iloc[0, 1]
    return None if pd.isna(v) else round(float(v), 3)


# "Catching hauls": how many 10+ point scores were among each side's top
# HAUL_TOP_N projections, set before the deadline.
HAUL_PTS = 10
HAUL_TOP_N = 20


def score_model_vs_fpl(pred_logs, actuals, names):
    """Both projections against what happened, per finished gameweek and
    overall. Players are those with both projections and a result."""
    rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
    per_gw, pool = [], {'pm': [], 'pf': [], 'a': []}
    for gw in sorted(pred_logs):
        if gw not in actuals:
            continue
        res = actuals[gw]['points']
        rows = [(pid, p, f, res[pid][0], res[pid][1]) for pid, (p, f) in pred_logs[gw]['rows'].items()
                if pid in res and p is not None and f is not None]
        if len(rows) < MODEL_SCORE_MIN_PLAYERS:
            continue
        pid_, P, F, A, M = (np.array(c) for c in zip(*rows))
        em, ef = P - A, F - A
        played = M > 0
        top_m, top_f = np.argsort(-P, kind='stable')[:10], np.argsort(-F, kind='stable')[:10]
        cap_m, cap_f = int(np.argmax(P)), int(np.argmax(F))
        g = {'gw': int(gw), 'n': len(rows), 'final': actuals[gw].get('final', True),
             'rmse_model': round(rmse(em), 3), 'rmse_fpl': round(rmse(ef), 3),
             'mae_model': round(float(np.mean(np.abs(em))), 3), 'mae_fpl': round(float(np.mean(np.abs(ef))), 3),
             'closer_model': round(float(np.mean(np.abs(em) < np.abs(ef))) * 100, 1),
             'closer_fpl': round(float(np.mean(np.abs(ef) < np.abs(em))) * 100, 1),
             'rank_model': _spearman(P[played], A[played]), 'rank_fpl': _spearman(F[played], A[played]),
             'top10_model': round(float(A[top_m].mean()), 2), 'top10_fpl': round(float(A[top_f].mean()), 2),
             'cap_model': names.get(int(pid_[cap_m]), f"#{int(pid_[cap_m])}"), 'cap_model_pts': int(A[cap_m]),
             'cap_fpl': names.get(int(pid_[cap_f]), f"#{int(pid_[cap_f])}"), 'cap_fpl_pts': int(A[cap_f])}
        haul = A >= HAUL_PTS
        top20_m, top20_f = np.argsort(-P, kind='stable')[:HAUL_TOP_N], np.argsort(-F, kind='stable')[:HAUL_TOP_N]
        nm = lambda k: names.get(int(pid_[k]), f"#{int(pid_[k])}")
        g.update({'hauls': int(haul.sum()),
                  'hauls_model': int(haul[top20_m].sum()), 'hauls_fpl': int(haul[top20_f].sum()),
                  'hauls_chance': round(float(haul.sum()) * min(HAUL_TOP_N, len(A)) / len(A), 2),
                  'haul_names_model': [f"{nm(k)} ({int(A[k])})" for k in top20_m if haul[k]],
                  'haul_names_fpl': [f"{nm(k)} ({int(A[k])})" for k in top20_f if haul[k]]})
        g['winner'] = ('model' if g['rmse_model'] < g['rmse_fpl'] else
                       'fpl' if g['rmse_fpl'] < g['rmse_model'] else 'tie')
        per_gw.append(g)
        pool['pm'] += list(em)
        pool['pf'] += list(ef)
    if not per_gw:
        return {'per_gw': [], 'gws': 0}
    em, ef = np.array(pool['pm']), np.array(pool['pf'])
    avg = lambda k: (round(float(np.mean([g[k] for g in per_gw if g[k] is not None])), 3)
                     if any(g[k] is not None for g in per_gw) else None)
    return {'per_gw': per_gw, 'gws': len(per_gw), 'n': int(len(em)),
            'rmse_model': round(rmse(em), 3), 'rmse_fpl': round(rmse(ef), 3),
            'mae_model': round(float(np.mean(np.abs(em))), 3), 'mae_fpl': round(float(np.mean(np.abs(ef))), 3),
            'closer_model': avg('closer_model'), 'closer_fpl': avg('closer_fpl'),
            'rank_model': avg('rank_model'), 'rank_fpl': avg('rank_fpl'),
            'top10_model': avg('top10_model'), 'top10_fpl': avg('top10_fpl'),
            'cap_model_pts': int(sum(g['cap_model_pts'] for g in per_gw)),
            'cap_fpl_pts': int(sum(g['cap_fpl_pts'] for g in per_gw)),
            'won_model': sum(g['winner'] == 'model' for g in per_gw),
            'won_fpl': sum(g['winner'] == 'fpl' for g in per_gw),
            'hauls': sum(g['hauls'] for g in per_gw),
            'hauls_model': sum(g['hauls_model'] for g in per_gw),
            'hauls_fpl': sum(g['hauls_fpl'] for g in per_gw),
            'hauls_chance': round(sum(g['hauls_chance'] for g in per_gw), 1)}


def record_predictions(df_active, bootstrap_data, target_gw):
    """Save this refresh's final projections for the gameweek being planned:
    always on the server, and to the GitHub log the first time this process
    sees the gameweek and after every refresh in the last 24 hours."""
    rows, names = prediction_rows(df_active)
    logged_at = datetime.utcnow().isoformat(timespec='seconds')
    try:
        log_projections(df_active, target_gw)
    except Exception as e:
        print(f"  Server projection log failed: {e}")
    with DATA_LOCK:
        logs = dict(DATA.get('pred_logs') or {})
        prev = logs.get(int(target_gw)) or {}
        logs[int(target_gw)] = {'rows': rows, 'logged_at': logged_at, 'sha': prev.get('sha'),
                                'source': prev.get('source') if prev.get('source') == 'github' else 'server'}
        DATA['pred_logs'] = logs
    if not model_log_enabled():
        return
    ev = next((e for e in (bootstrap_data or {}).get('events') or [] if e.get('id') == int(target_gw)), None)
    deadline = _to_utc_naive(ev.get('deadline_time')) if ev else None
    hours_left = (deadline - datetime.utcnow()).total_seconds() / 3600 if deadline else None
    saved = DATA.setdefault('model_log_saved', {})
    if hours_left is not None and hours_left <= 0:
        return                                  # past the deadline: the saved copy stands
    if int(target_gw) in saved and (hours_left is None or hours_left > MODEL_LOG_FINAL_HOURS):
        return
    try:
        save_predictions_github(int(target_gw), rows, names, logged_at)
        saved[int(target_gw)] = logged_at
        with DATA_LOCK:
            DATA['pred_logs'][int(target_gw)]['source'] = 'github'
            DATA['model_log_status'] = {'ok': True, 'at': logged_at, 'gw': int(target_gw)}
        print(f"  GW{target_gw} projections saved to GitHub ({MODEL_LOG_REPO})")
    except Exception as e:
        with DATA_LOCK:
            DATA['model_log_status'] = {'ok': False, 'at': logged_at, 'gw': int(target_gw),
                                        'error': f"{type(e).__name__}: {e}"[:200]}
        print(f"  GitHub projection save failed (kept on the server): {e}")


def _deadline_passed(ev):
    dl = _to_utc_naive((ev or {}).get('deadline_time'))
    return bool(dl and dl < datetime.utcnow())


def _gw_matches_over(gw):
    """True once every match in the gameweek has reached full time. FPL's
    gameweek-level 'finished' flag can stay off for hours after that."""
    try:
        r = requests.get(f"{FPL_BASE_URL}/fixtures/", params={'event': int(gw)}, timeout=15)
        r.raise_for_status()
        fx = [f for f in (r.json() or []) if f.get('event') == int(gw)]
    except Exception as e:
        print(f"  GW{gw} fixture status unavailable ({e})")
        return False
    return bool(fx) and all(f.get('finished') or f.get('finished_provisional') for f in fx)


def model_scoreboard_due():
    """A saved gameweek is past its deadline but not yet scored as final,
    and the last check was long enough ago."""
    if DATA.get('model_score_running') or time.time() < DATA.get('model_score_next', 0):
        return False
    events = {e.get('id'): e for e in (DATA.get('bootstrap_data') or {}).get('events') or []}
    actuals = DATA.get('gw_actuals') or {}
    return any(_deadline_passed(events.get(gw)) and not (actuals.get(gw) or {}).get('final')
               for gw in (DATA.get('pred_logs') or {}))


def _run_model_scoreboard_check():
    with DATA_LOCK:
        DATA['model_score_running'] = True
        DATA['model_score_next'] = time.time() + MODEL_SCORE_CHECK_SECONDS
    try:
        refresh_model_scoreboard()
    except Exception as e:
        print(f"  Model vs FPL check failed (non-fatal): {e}")
    finally:
        DATA['model_score_running'] = False


def refresh_model_scoreboard():
    """Pull any saved projections we don't have, fetch results for finished
    gameweeks we haven't scored, and rebuild the Model vs FPL scoreboard."""
    with DATA_LOCK:
        logs = dict(DATA.get('pred_logs') or {})
        actuals = dict(DATA.get('gw_actuals') or {})
        boot = DATA.get('bootstrap_data') or {}
        df_all = DATA.get('df')
    if model_log_enabled():
        try:
            fresh = load_predictions_github({gw: v.get('sha') for gw, v in logs.items()
                                             if v.get('source') == 'github'})
            for gw, v in fresh.items():
                # a newer server copy of the gameweek being logged wins
                if logs.get(gw, {}).get('source') == 'server' and (logs[gw].get('logged_at') or '') > \
                        (v.get('logged_at') or ''):
                    continue
                logs[gw] = v
            with DATA_LOCK:
                DATA['model_log_read'] = {'ok': True, 'at': datetime.utcnow().isoformat(timespec='seconds')}
        except Exception as e:
            with DATA_LOCK:
                DATA['model_log_read'] = {'ok': False, 'error': f"{type(e).__name__}: {e}"[:200]}
            print(f"  Couldn't read saved projections from GitHub: {e}")
    # The server's own database only stands in when there's no GitHub log:
    # it can hold old rows (e.g. a database file committed to the repo)
    # that weren't locked in at a deadline by this logger.
    if not model_log_enabled():
        for gw, v in load_predictions_local().items():
            logs.setdefault(gw, v)
    events = {e.get('id'): e for e in boot.get('events') or []}
    played = {}
    for gw in sorted(logs):
        ev = events.get(gw) or {}
        # Scored once every match has reached full time (provisional), then
        # again as final once FPL marks the gameweek finished and checked
        played[gw] = bool(ev.get('finished') or (_deadline_passed(ev) and _gw_matches_over(gw)))
        if not played[gw]:
            continue
        final = bool(ev.get('finished') and ev.get('data_checked', True))
        if gw in actuals and actuals[gw].get('final'):
            continue
        try:
            actuals[gw] = {'points': fetch_gw_actuals(gw), 'final': final}
        except Exception as e:
            print(f"  GW{gw} results unavailable ({e})")
    names = dict(zip(df_all['id'].astype(int), df_all['web_name'])) if df_all is not None else {}
    board = score_model_vs_fpl(logs, actuals, names)
    nxt = next((e for e in boot.get('events') or [] if e.get('is_next')), None)
    pending = sorted(gw for gw in logs if not played.get(gw))
    board.update({'pending': pending, 'next_gw': nxt.get('id') if nxt else None,
                  'next_deadline': nxt.get('deadline_time') if nxt else None,
                  'logged_at': {gw: logs[gw].get('logged_at') for gw in logs},
                  'sources': {gw: logs[gw].get('source') for gw in logs},
                  'built_at': time.time()})
    with DATA_LOCK:
        DATA['pred_logs'] = logs
        DATA['gw_actuals'] = actuals
        DATA['model_scoreboard'] = board
        DATA['model_score_version'] = int(DATA.get('model_score_version') or 0) + 1
    if board.get('gws'):
        print(f"  Model vs FPL over {board['gws']} GW(s): error {board['rmse_model']} vs {board['rmse_fpl']}")
    return board


def log_model_features(df_active, target_gw, priors):
    """Store the engine's raw inputs (and priors) for the GW being planned —
    last write before the deadline wins, mirroring projection_log."""
    conn = _snapshot_conn()
    conn.execute("""CREATE TABLE IF NOT EXISTS feature_log (
        gw INTEGER NOT NULL, player_id INTEGER NOT NULL, feats TEXT,
        PRIMARY KEY (gw, player_id))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS priors_log (
        gw INTEGER PRIMARY KEY, priors TEXT)""")
    cols = [c for c in FEATURE_COLS if c in df_active.columns]
    sub = df_active[cols].replace([np.inf, -np.inf], np.nan)
    rows = [(int(target_gw), int(rec['id']), json.dumps(
                {k: (None if (isinstance(v, float) and pd.isna(v)) else v)
                 for k, v in rec.items()}))
            for rec in json.loads(sub.to_json(orient='records'))]
    with conn:
        conn.executemany("INSERT OR REPLACE INTO feature_log VALUES (?,?,?)", rows)
        conn.execute("INSERT OR REPLACE INTO priors_log VALUES (?,?)",
                     (int(target_gw), json.dumps(priors or {})))
    conn.close()


SWEEP_BUDGET = float(os.environ.get('FPL_SWEEP_BUDGET', '70'))


def _sweep_label(cfg):
    m = ('Old (equal-weighted last 6)' if cfg['model'] == 'v1'
         else f"New, half-life {cfg['half_life']:g}")
    return m


def run_backtest_sweep(histories, meta, fixtures_data, teams_df, gws, priors=None,
                       xg_ledger=None, team_records=None, budget=None):
    """
    Parameter sweep on the walk-forward backtest — no stored logs needed,
    so it works on Render's wiped-at-deploy disk.

    Stage 1 compares minutes models (the original equal-weighted last-6
    against the recency-weighted start/bench split at three half-lives) at
    the live shrinkage. Stage 2 takes the best minutes model and tries
    shrinkage strengths. Each setting is scored over every finished
    gameweek: RMSE first (projections are averages, which squared error
    rewards), then MAE, rank correlation, the captaincy test (actual points
    of the top projection each week) and the average miss on minutes.

    Fixture models are built once per gameweek and reused; only the player
    frame is rebuilt per setting, because the minutes inputs change with it.
    Mutates the module constants under try/finally — single-threaded use only.
    Returns {'stage1', 'stage2', 'best', 'live', 'gws', 'players'} or None.
    """
    global SHRINK_K, MINUTES_MODEL, MINS_HALFLIFE, MINS_WINDOW
    budget = SWEEP_BUDGET if budget is None else budget
    t0 = time.time()

    # Built once: fixture context and actual points/minutes per gameweek
    prep = []
    for g in gws:
        ctx = _backtest_fixture_context(g, fixtures_data, teams_df, xg_ledger, team_records)
        rows_g = {pid: [h for h in hist if (h.get('round') or 0) == g]
                  for pid, hist in histories.items()}
        act = {pid: sum(h.get('total_points') or 0 for h in rs) for pid, rs in rows_g.items()}
        mins = {pid: sum(h.get('minutes') or 0 for h in rs) for pid, rs in rows_g.items()}
        prep.append((g, ctx, act, mins))

    saved = (SHRINK_K, MINUTES_MODEL, MINS_HALFLIFE, MINS_WINDOW)
    live = {'model': MINUTES_MODEL, 'half_life': MINS_HALFLIFE,
            'window': MINS_WINDOW, 'shrink_k': SHRINK_K}

    def score(cfg):
        global SHRINK_K, MINUTES_MODEL, MINS_HALFLIFE, MINS_WINDOW
        SHRINK_K = float(cfg['shrink_k'])
        MINUTES_MODEL = cfg['model']
        MINS_HALFLIFE = float(cfg['half_life'] or 3)
        MINS_WINDOW = int(cfg['window'])
        sq = ab = mins_ab = 0.0
        n = 0
        spear_w, top20, cap = [], [], []
        for g, ctx, act, mins in prep:
            frame = reconstruct_player_frame(histories, meta, g,
                                             cfg['window'] if cfg['model'] == 'v1' else None)
            if frame.empty or len(frame) < 30:
                continue
            _apply_fixture_context(frame, ctx)
            try:
                exp_mins, proj = compute_expected_points(
                    frame, gw_elapsed=max(g - 1, 1), priors=priors or {})[:2]
            except Exception as e:
                print(f"  sweep GW{g} failed: {e}")
                continue
            frame = frame.assign(proj=pd.Series(proj).values,
                                 exp_mins=pd.Series(exp_mins).values)
            frame['actual'] = frame['id'].map(act)
            frame['mins_act'] = frame['id'].map(mins).fillna(0)
            frame = frame[(frame['next_fixture_count'] > 0) & frame['actual'].notna()]
            if len(frame) < 30:
                continue
            err = frame['proj'] - frame['actual']
            sq += float((err ** 2).sum())
            ab += float(err.abs().sum())
            mins_ab += float((frame['exp_mins'] * frame['next_fixture_count']
                              - frame['mins_act']).abs().sum())
            n += len(frame)
            sp = frame[['proj', 'actual']].corr(method='spearman').iloc[0, 1]
            if pd.notna(sp):
                spear_w.append((float(sp), len(frame)))
            top20.append(len(set(frame.nlargest(20, 'proj')['id'])
                             & set(frame.nlargest(20, 'actual')['id'])))
            cap.append(float(frame.loc[frame['proj'].idxmax(), 'actual']))
        if not n:
            return None
        return {**cfg, 'label': _sweep_label(cfg),
                'rmse': round(float(np.sqrt(sq / n)), 4),
                'mae': round(ab / n, 4),
                'spearman': round(sum(v * w for v, w in spear_w) / max(sum(w for _, w in spear_w), 1), 3),
                'top20': round(float(np.mean(top20)), 1) if top20 else None,
                'captain': round(float(np.mean(cap)), 2) if cap else None,
                'mins_miss': round(mins_ab / n, 1),
                'n': n}

    stage1, stage2 = [], []
    try:
        k_live = live['shrink_k']
        minutes_cfgs = [{'model': 'v1', 'half_life': None, 'window': 6, 'shrink_k': k_live}] + \
                       [{'model': 'v2', 'half_life': hl, 'window': 8, 'shrink_k': k_live}
                        for hl in (2, 3, 5)]
        for cfg in minutes_cfgs:
            if time.time() - t0 > budget:
                break
            r = score(cfg)
            if r:
                stage1.append(r)
        if stage1:
            best_m = min(stage1, key=lambda r: r['rmse'])
            for k in (200, 300, 450, 700, 1000):
                if time.time() - t0 > budget:
                    break
                if float(k) == float(k_live):
                    stage2.append(best_m)
                    continue
                r = score({'model': best_m['model'], 'half_life': best_m['half_life'],
                           'window': best_m['window'], 'shrink_k': k})
                if r:
                    stage2.append(r)
    finally:
        SHRINK_K, MINUTES_MODEL, MINS_HALFLIFE, MINS_WINDOW = saved

    if not stage1:
        return None
    pool = stage1 + stage2
    best = min(pool, key=lambda r: r['rmse'])
    live_row = next((r for r in stage1
                     if r['model'] == live['model']
                     and (r['model'] == 'v1' or float(r['half_life']) == float(live['half_life']))),
                    None)
    print(f"[sweep] {len(pool)} settings scored in {time.time() - t0:.0f}s")
    return {'stage1': stage1, 'stage2': sorted(stage2, key=lambda r: r['shrink_k']),
            'best': best, 'live': live, 'live_row': live_row,
            'gws': len(gws), 'players': len(histories)}


def _load_replay_frames():
    """GWs with both stored features and realised points, as
    [(gw, features_df, priors_dict, actuals_dict)]."""
    conn = _snapshot_conn()
    try:
        gws = [r[0] for r in conn.execute(
            """SELECT DISTINCT f.gw FROM feature_log f
               JOIN actual_points a ON a.gw = f.gw LIMIT 20""")]
    except Exception:
        conn.close()
        return []
    frames = []
    for gw in gws:
        feats = [json.loads(r[0]) for r in conn.execute(
            "SELECT feats FROM feature_log WHERE gw = ?", (gw,))]
        pri_row = conn.execute("SELECT priors FROM priors_log WHERE gw = ?", (gw,)).fetchone()
        priors = {int(k): v for k, v in json.loads(pri_row[0]).items()} if pri_row else {}
        actuals = {pid: pts for pid, pts in conn.execute(
            "SELECT player_id, pts FROM actual_points WHERE gw = ? AND pts IS NOT NULL", (gw,))}
        if feats and actuals:
            frames.append((gw, pd.DataFrame(feats), priors, actuals))
    conn.close()
    return frames


def run_parameter_sweep(shrink_ks=(150, 300, 450, 700, 1000)):
    """
    Replay every scoreable gameweek under each shrinkage strength (how many
    minutes of evidence it takes for a player's own numbers to outweigh his
    prior) and score projections against realised points. Ranked by RMSE:
    projections are averages, and squared error is what an average
    minimises — MAE would reward flat projections that underrate hauls.

    The FDR ratio is no longer swept: fixtures now come from the goal-
    environment multiplier and the clean-sheet model, so it only affects
    frames that lack them. Single-threaded, mutates SHRINK_K under a
    try/finally restore — do not call from concurrent contexts (Dash
    callbacks are fine; they serialise per worker).
    Returns sorted results + how the current live setting ranks.
    """
    global SHRINK_K
    frames = _load_replay_frames()
    if not frames:
        return None
    saved = SHRINK_K
    results = []
    try:
        for k in shrink_ks:
            SHRINK_K = k
            errs = []
            for gw, fdf, priors, actuals in frames:
                proj = compute_expected_points(fdf, gw_elapsed=max(gw - 1, 1),
                                               priors=priors)[1]
                for pid, p in zip(fdf['id'], proj):
                    a = actuals.get(int(pid))
                    if a is not None and pd.notna(p):
                        errs.append(float(p) - a)
            if errs:
                results.append({'shrink_k': k,
                                'rmse': round(float(np.sqrt(np.mean(np.square(errs)))), 4),
                                'mae': round(float(np.mean(np.abs(errs))), 4),
                                'n': len(errs)})
    finally:
        SHRINK_K = saved
    results.sort(key=lambda r: r['rmse'])
    current = next((r for r in results if r['shrink_k'] == saved), None)
    return {'results': results, 'current': current,
            'gws': len(frames), 'live': {'shrink_k': saved}}


# =============================================================================
# EFFECTIVE OWNERSHIP — sampled from the top of the overall league
# =============================================================================

OVERALL_LEAGUE_ID = 314
# How many of the overall leaders to sample. Picks are fixed once a deadline
# passes, so the sample is taken once per gameweek (and again at most every
# EO_REFRESH_HOURS for changes in who is in the top) rather than on every
# refresh: 1,000 squads a gameweek is about the same load as the old 100 on
# every 3-hourly refresh.
EO_SAMPLE_SIZE = int(os.environ.get('FPL_EO_SAMPLE', '1000'))
EO_REFRESH_HOURS = float(os.environ.get('FPL_EO_REFRESH_HOURS', '24'))
EO_TIME_BUDGET = float(os.environ.get('FPL_EO_TIME_BUDGET', '180'))   # seconds


def fetch_top_manager_entry_ids(sample_size=EO_SAMPLE_SIZE):
    """Entry IDs of the current overall-league leaders (paged, 50/page)."""
    ids = []
    page = 1
    while len(ids) < sample_size and page <= (sample_size // 50) + 1:
        try:
            r = requests.get(
                f"{FPL_BASE_URL}/leagues-classic/{OVERALL_LEAGUE_ID}/standings/"
                f"?page_standings={page}", timeout=15
            )
            r.raise_for_status()
            results = (r.json().get('standings') or {}).get('results') or []
        except Exception as e:
            print(f"  Error fetching overall standings page {page}: {e}")
            break
        if not results:
            break
        ids.extend(e['entry'] for e in results)
        page += 1
    return ids[:sample_size]


def calculate_effective_ownership(entry_ids, gw, max_workers=6, time_budget=None):
    """
    Effective ownership among sampled top managers, using pick multipliers
    (0 = benched, 1 = starting, 2 = captain, 3 = triple captain). Overall
    `selected_by_percent` includes millions of abandoned teams; what moves
    rank is ownership among managers you're actually racing.
    Returns (dict of player_id -> EO%, number of squads sampled).
    Stops early, keeping what it has, when the time budget runs out or FPL
    starts refusing requests (so a big sample can't stall the refresh).
    """
    eo_counts = Counter()
    n_ok, n_fail = 0, 0
    t0 = time.time()
    budget = EO_TIME_BUDGET if time_budget is None else time_budget
    max_fail = max(30, len(entry_ids) // 5)

    def _fetch(eid):
        return fetch_team_picks(eid, gw)

    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = [executor.submit(_fetch, eid) for eid in entry_ids]
        for future in as_completed(futures):
            picks_data = future.result()
            if not picks_data or 'picks' not in picks_data:
                n_fail += 1
            else:
                n_ok += 1
                for p in picks_data['picks']:
                    eo_counts[p['element']] += p.get('multiplier', 1)
            if n_fail > max_fail or time.time() - t0 > budget:
                print(f"  EO sampling stopped early ({n_ok} squads, {n_fail} failed, "
                      f"{time.time() - t0:.0f}s)")
                break
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    if n_ok == 0:
        return {}, 0
    return {pid: round(cnt / n_ok * 100, 1) for pid, cnt in eo_counts.items()}, n_ok


def estimate_price_change_likelihood(row, total_managers):
    """
    Heuristic price-change likelihood based on net transfers relative to ownership.
    Returns a score from -100 (very likely to fall) to +100 (very likely to rise).
    """
    ownership_count = (row.get('ownership', 0) / 100) * total_managers
    if ownership_count <= 0:
        ownership_count = 1

    net = row.get('net_transfers_gw', 0)
    ratio = net / ownership_count

    score = np.clip(ratio * 2000, -100, 100)
    return round(score, 1)


PRICE_TRACKER_INTERVAL = int(os.environ.get('FPL_PRICE_TRACKER_MINUTES', '20')) * 60
PRICE_TRACKER_COLS = ['price_progress', 'price_predicted', 'price_status', 'price_likelihood']


def _num_or_none(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _tonight_projection(proj):
    """
    FPL's price_change_projections: one entry per upcoming change window
    (offset 0 = tonight). The fields are new and undocumented and ship
    numbers as strings, so read defensively: accept a list of entries or a
    dict keyed by offset, and a few plausible key names for the percent.
    Returns (percent, likelihood) for tonight, or (None, None).
    """
    if not proj:
        return None, None
    entries = []
    if isinstance(proj, dict):
        for k, v in proj.items():
            entries.append({'offset': k, **v} if isinstance(v, dict) else {'offset': k, 'percent': v})
    elif isinstance(proj, list):
        entries = [e for e in proj if isinstance(e, dict)]
    for e in entries:
        off = _num_or_none(e.get('offset', e.get('day', 0)))
        if off is None or int(off) != 0:
            continue
        pct = None
        for key in ('percent', 'projected_percent', 'progress', 'value', 'projection'):
            pct = _num_or_none(e.get(key))
            if pct is not None:
                break
        if pct is None:
            continue
        return pct, _num_or_none(e.get('likelihood'))
    return None, None


# Status thresholds on FPL's predicted progress, matched to FPL's own Price
# Changes page: +97.8% and +96.6% show "Likely to rise", while +88.6%,
# +87.9%, +83.7% and +5.0% show "Unlikely to change". So "Likely" starts
# somewhere between 88.6 and 96.6; 95 is used. At 100 the change is due.
PRICE_LIKELY_PCT = float(os.environ.get('FPL_PRICE_LIKELY_PCT', '95'))
PRICE_VERY_LIKELY_PCT = 100.0


def _price_status(predicted, progress, likelihood, locked, calibrating):
    """
    FPL-style status label from FPL's predicted progress.

    The feed's 'likelihood' field is NOT FPL's status: it tracks the size of
    the projection in bands (+5% came through as 'likely', -19% as 'likely
    to drop', -33% as 'very likely'), so using it labelled Gakpo at +5% as
    'Likely to rise' while FPL's page said 'Unlikely to change'. It's kept
    in the data but no longer drives the label.
    """
    if locked:
        return 'Locked'
    if calibrating and predicted is None:
        return 'Calibrating'
    ref = predicted if predicted is not None else progress
    if ref is None:
        return ''
    if ref >= PRICE_VERY_LIKELY_PCT:
        return 'Very likely to rise'
    if ref >= PRICE_LIKELY_PCT:
        return 'Likely to rise'
    if ref <= -PRICE_VERY_LIKELY_PCT:
        return 'Very likely to drop'
    if ref <= -PRICE_LIKELY_PCT:
        return 'Likely to drop'
    return 'Unlikely to change'


def read_fpl_price_tracker(elements):
    """
    FPL's official price-change tracker, as published in bootstrap-static:
    price_change_percent (progress now; a change happens at +/-100),
    price_change_projections (tonight's projected progress and FPL's own
    likelihood), price_change_locked_until, price_change_calibrating.
    Returns a DataFrame indexed by player id, or None if the feed doesn't
    carry the fields.
    """
    if not elements or not any('price_change_percent' in e for e in elements[:50]):
        return None
    now = datetime.now().astimezone()
    rows = []
    for e in elements:
        progress = _num_or_none(e.get('price_change_percent'))
        predicted, likelihood = _tonight_projection(e.get('price_change_projections'))
        calibrating = bool(e.get('price_change_calibrating'))
        locked = False
        lu = e.get('price_change_locked_until')
        if lu:
            try:
                locked = datetime.fromisoformat(str(lu).replace('Z', '+00:00')) > now
            except ValueError:
                locked = False
        if calibrating:
            predicted = None
        rows.append({'id': e['id'], 'price_progress': progress, 'price_predicted': predicted,
                     'price_likelihood': likelihood,
                     'price_status': _price_status(predicted, progress, likelihood, locked, calibrating)})
    return pd.DataFrame(rows).set_index('id')


def apply_price_tracker(df, tracker):
    """Attach tracker columns. price_change_likelihood (also used by the
    Deadline Dashboard) becomes FPL's own tonight projection, falling back to
    current progress, then to the old transfer-based estimate."""
    if tracker is None or df is None or df.empty:
        return df
    df = df.drop(columns=[c for c in PRICE_TRACKER_COLS if c in df.columns])
    df = df.join(tracker, on='id')
    official = df['price_predicted'].fillna(df['price_progress'])
    if 'price_change_likelihood' in df.columns:
        df['price_change_likelihood'] = official.fillna(df['price_change_likelihood'])
    else:
        df['price_change_likelihood'] = official
    return df


def refresh_price_tracker():
    """Between the 3-hour full refreshes, re-read just FPL's price tracker
    (one bootstrap call) so the columns keep up with FPL's own updates."""
    with DATA_LOCK:
        if DATA.get('price_tracker_running'):
            return
        DATA['price_tracker_running'] = True
    try:
        tracker = read_fpl_price_tracker(fetch_bootstrap_data().get('elements', []))
        if tracker is not None and DATA.get('df_active') is not None:
            updated = apply_price_tracker(DATA['df_active'].copy(), tracker)
            with DATA_LOCK:
                DATA['df_active'] = updated
                DATA['price_tracker_at'] = time.time()
    except Exception as e:
        print(f"  Price tracker refresh failed (non-fatal): {e}")
    finally:
        with DATA_LOCK:
            DATA['price_tracker_running'] = False
            DATA['price_tracker_next'] = time.time() + PRICE_TRACKER_INTERVAL


# =============================================================================
# DATA PROCESSING
# =============================================================================

def process_player_data(data):
    elements = data['elements']
    teams = {t['id']: t['name'] for t in data['teams']}
    positions = {p['id']: p['singular_name_short'] for p in data['element_types']}

    df = pd.DataFrame(elements)

    df['team_name'] = df['team'].map(teams)
    df['position'] = df['element_type'].map(positions)
    df['price'] = df['now_cost'] / 10

    numeric_cols = ['influence', 'creativity', 'threat', 'ict_index',
                    'expected_goals', 'expected_assists', 'expected_goal_involvements',
                    'expected_goals_conceded']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['minutes_safe'] = df['minutes'].replace(0, np.nan)

    def per_90(api_col, numerator_col, decimals=2):
        """
        Prefer the per-90 value the API now ships; fall back to computing it.
        The API rounds to 2dp and returns 0 (not NaN) for zero-minute players,
        so we blank those out to keep the old NaN semantics.
        """
        if api_col in df.columns:
            vals = pd.to_numeric(df[api_col], errors='coerce')
            return vals.where(df['minutes'] > 0).round(decimals)
        return ((pd.to_numeric(df[numerator_col], errors='coerce')
                 / df['minutes_safe']) * 90).round(decimals)

    # Defensive Contribution calculations
    df['defcon'] = df['defensive_contribution'].fillna(0).astype(int)
    # API now supplies defensive_contribution_per_90 directly
    df['defcon_per_90'] = per_90('defensive_contribution_per_90', 'defcon')

    df['games_played'] = df['minutes_safe'] / 90
    # Threshold map comes from SEASON (GKP is excluded — GKPs score 0 for defcon)
    df['bonus_threshold'] = df['position'].map(SEASON['thresholds'])
    df['defcon_vs_bonus'] = df['defcon_per_90'] - df['bonus_threshold']
    df['bonus_rate'] = (df['defcon_per_90'] / df['bonus_threshold']) * 100

    # Season-aware baseline pool: 450 minutes is impossible in the first
    # weeks and an empty pool makes expected_defcon NaN for everyone
    _gws_done = sum(1 for e in data.get('events', []) if e.get('finished'))
    if _gws_done == 0 and any(e.get('is_current') for e in data.get('events', [])):
        _gws_done = 1
    _defcon_pool_mins = adaptive_min_minutes(450, _gws_done) if _gws_done else 450
    position_defcon_rates = df[df['minutes'] >= _defcon_pool_mins].groupby('position')['defcon_per_90'].mean()
    df['position_avg_defcon_rate'] = df['position'].map(position_defcon_rates)
    df['expected_defcon'] = (df['minutes_safe'] / 90) * df['position_avg_defcon_rate']
    df['defcon_diff'] = df['defcon'] - df['expected_defcon']

    df['points_per_million'] = df['total_points'] / df['price']
    df['xg_diff'] = df['goals_scored'] - df['expected_goals']
    df['xa_diff'] = df['assists'] - df['expected_assists']

    df['form'] = pd.to_numeric(df['form'], errors='coerce')
    df['ppg'] = pd.to_numeric(df['points_per_game'], errors='coerce')
    df['form_vs_season'] = (df['form'] - df['ppg']).round(1)
    df['ownership'] = pd.to_numeric(df['selected_by_percent'], errors='coerce')

    # API now supplies clean_sheets_per_90 / goals_conceded_per_90
    df['cs_per_90'] = per_90('clean_sheets_per_90', 'clean_sheets')
    df['gc_per_90'] = per_90('goals_conceded_per_90', 'goals_conceded')

    # Transfer columns
    df['transfers_in_gw'] = df['transfers_in_event']
    df['transfers_out_gw'] = df['transfers_out_event']
    df['net_transfers_gw'] = df['transfers_in_gw'] - df['transfers_out_gw']
    df['transfer_ratio'] = np.where(
        df['transfers_out_gw'] > 0,
        df['transfers_in_gw'] / df['transfers_out_gw'],
        df['transfers_in_gw']
    )
    df['cost_change_start'] = df['cost_change_start'] / 10
    df['cost_change_event'] = df['cost_change_event'] / 10
    df['cost_change_start_fall'] = df['cost_change_start_fall'] / 10

    # BPS columns
    df['bps_per_90'] = (df['bps'] / df['minutes_safe']) * 90
    df['bonus_per_90'] = (df['bonus'] / df['minutes_safe']) * 90

    # Underlying per-90 columns — xG/xA/xGI now come from the API
    df['xgi_per_90'] = per_90('expected_goal_involvements_per_90', 'expected_goal_involvements')
    df['xg_per_90'] = per_90('expected_goals_per_90', 'expected_goals')
    df['xa_per_90'] = per_90('expected_assists_per_90', 'expected_assists')
    # ICT components have no API per-90 equivalent — still computed
    df['threat_per_90'] = (df['threat'] / df['minutes_safe'] * 90).round(1)
    df['creativity_per_90'] = (df['creativity'] / df['minutes_safe'] * 90).round(1)
    df['ict_per_90'] = (df['ict_index'] / df['minutes_safe'] * 90).round(1)
    df['gi'] = df['goals_scored'] + df['assists']
    df['gi_per_90'] = (df['gi'] / df['minutes_safe'] * 90).round(2)
    df['xgi_diff'] = (df['gi'] - df['expected_goal_involvements']).round(2)
    df['xgi_diff_per_90'] = (df['gi_per_90'] - df['xgi_per_90']).round(2)

    # --- Availability & FPL's own expected points ---
    # chance_of_playing_next_round is None for unflagged players = fully fit
    if 'chance_of_playing_next_round' in df.columns:
        df['avail_pct'] = pd.to_numeric(
            df['chance_of_playing_next_round'], errors='coerce').fillna(100)
    else:
        df['avail_pct'] = 100.0
    df['news'] = df['news'].fillna('') if 'news' in df.columns else ''
    df['ep_next'] = pd.to_numeric(df['ep_next'], errors='coerce') if 'ep_next' in df.columns else np.nan
    df['event_points'] = pd.to_numeric(df['event_points'], errors='coerce') \
        if 'event_points' in df.columns else np.nan

    # --- Set-piece duties (P=penalties, C=corners/indirect FKs, F=direct FKs) ---
    # First or second in a duty order is a real xGI driver hiding in the payload.
    def _duty(col, tag):
        if col not in df.columns:
            return pd.Series('', index=df.index)
        order = pd.to_numeric(df[col], errors='coerce')
        return order.map(lambda v: f"{tag}{int(v)}" if pd.notna(v) and v <= 2 else '')

    # Numeric penalty rank for the projection engine (1 = first choice)
    df['pen_rank'] = pd.to_numeric(df['penalties_order'], errors='coerce') \
        if 'penalties_order' in df.columns else np.nan

    duties = pd.concat([
        _duty('penalties_order', 'P'),
        _duty('corners_and_indirect_freekicks_order', 'C'),
        _duty('direct_freekicks_order', 'F'),
    ], axis=1)
    df['set_pieces'] = duties.apply(lambda r: ' '.join(x for x in r if x), axis=1)

    return df


def get_current_gameweek(data):
    for event in data['events']:
        if event['is_current']:
            return event
    return None


def get_next_gameweek(data):
    for event in data['events']:
        if event['is_next']:
            return event
    return None


def season_has_started(data):
    """
    True once the season is live. IMPORTANT: FPL only marks a gameweek
    `finished` after ALL its matches are played and bonus is confirmed —
    often days after football has actually happened. `is_current` flips at
    the deadline, and player histories populate match by match from then on.
    Waiting for `finished` made Phase 2 skip the entire history fetch all
    weekend, blanking the consistency tab while GW1 was mid-flight.
    """
    return any(e.get('finished') or e.get('is_current')
               for e in data.get('events', []))


def get_target_gw_num(data):
    """
    The gameweek the user is planning FOR — i.e. the next deadline.

    Pre-season nothing is `is_current`, so the old `current_gw['id'] + 1`
    pattern silently resolved to GW2 and skipped GW1 entirely. FPL flips
    `is_next` correctly at every deadline, so read it directly.
    """
    nxt = get_next_gameweek(data)
    if nxt:
        return nxt['id']
    cur = get_current_gameweek(data)
    if cur:
        return cur['id']
    # Season over (or events missing) — fall back to the last event we know of
    events = data.get('events', [])
    return events[-1]['id'] if events else 1


# =============================================================================
# STYLING
# =============================================================================

# Fantasy Premier League's own palette: deep purple, electric green, cyan
# and their magenta-red. The bright colours are for fills (bars, pills,
# markers); the *_text variants are darker versions that stay readable as
# text on white, since #00ff87 or #04f5ff text on white is almost invisible.
COLORS = {
    'primary': '#37003c',       # FPL purple
    'secondary': '#00ff87',     # FPL green
    'accent': '#e90052',        # FPL magenta-red
    'cyan': '#04f5ff',          # FPL cyan
    'background': '#f5f5f5',
    'card_bg': '#ffffff',
    'text_dark': '#37003c',
    'text_light': '#6b5c70',
    'success': '#12a866',
    'warning': '#eda100',
    'danger': '#e90052',
    'info': '#1795a8',
    'success_text': '#00813f',
    'warning_text': '#8a5300',
    'danger_text': '#c4003f',
    'info_text': '#00717f',
}
import plotly.io as pio
# One chart look everywhere: transparent background (the card shows through),
# hairline grid, muted axis text and a white hover label. Figures name
# 'plotly_white', so the house style is applied to that template.
_tpl = pio.templates['plotly_white']
_tpl.layout.font = dict(family="Archivo, Arial, sans-serif", color='#37003c', size=13)
_tpl.layout.colorway = ['#37003c', '#12a866', '#e90052', '#1795a8', '#eda100', '#8e44ad', '#6b7c93']
_tpl.layout.margin = dict(t=44, r=16, b=48, l=56)
_tpl.layout.paper_bgcolor = 'rgba(0,0,0,0)'
_tpl.layout.plot_bgcolor = 'rgba(0,0,0,0)'
for _ax in ('xaxis', 'yaxis'):
    _tpl.layout[_ax].update(gridcolor='#efe9f2', linecolor='#e2dae6', zerolinecolor='#e2dae6',
                            tickfont=dict(color='#6b5c70', size=12),
                            title=dict(font=dict(color='#6b5c70', size=13)))
_tpl.layout.hoverlabel = dict(bgcolor='#ffffff', bordercolor='#e2dae6',
                              font=dict(family="Archivo, Arial, sans-serif", color='#37003c', size=13))
_tpl.layout.legend = dict(font=dict(size=12, color='#6b5c70'))
_tpl.layout.title = dict(font=dict(size=16, color='#37003c'))
pio.templates['plotly_white'] = _tpl
pio.templates.default = 'plotly_white'

# FPL's typeface, Premier Sans, is a bespoke licensed font that can't be
# served from here; Archivo has the width range to do both jobs: condensed for
# titles and figures, normal for reading.
FONT_FAMILY = "Archivo, Arial, sans-serif"

CARD_STYLE = {
    # A section, not a box: a rule above and room to breathe
    'padding': '30px 0 34px',
    'borderTop': '1px solid #e0d6e4',
}

# --- How charts are drawn ----------------------------------------------------
MUTED_BAR = '#bfa3c9'
_HOVER_WORDS = {'team_name': 'Team', 'price': 'Price', 'form': 'Form', 'ppg': 'Points per game', 'minutes': 'Minutes',
                'ownership': 'Owned %', 'total_points': 'Points', 'points_per_million': 'Points per £m',
                'defcon': 'Defcons', 'defcon_per_90': 'Defcons per 90', 'defcon_vs_bonus': 'Above the threshold',
                'bonus_games': 'Bonus games', 'qualifying_games': 'Games', 'hit_rate': 'Hit rate %',
                'avg_defcon_qualifying': 'Average defcons', 'assists': 'Assists', 'expected_assists': 'xA',
                'xgi_diff_per_90': 'Above xGI per 90', 'threat_per_90': 'Threat per 90',
                'creativity_per_90': 'Creativity per 90', 'clean_sheets': 'Clean sheets',
                'goals_conceded': 'Goals conceded', 'next_opponent': 'Next', 'next_venue': 'Venue',
                'away_ppg': 'Away', 'home_ppg': 'Home', 'fixture_string': 'Fixtures', 'avg_fdr_5': 'Average difficulty',
                'net_transfers_gw': 'Net transfers', 'cost_change_start': 'Price change', 'transfers_in_gw': 'In',
                'transfers_out_gw': 'Out', 'position': 'Position'}


def ranked_bars(fig, ref=None):
    """A column chart redrawn as a ranked list: names level down the left,
    each value at the end of its bar, no axes to read across from.
    ref: (value, label) for a line to compare against."""
    t = fig.data[0]
    names, vals = [str(x) for x in t.x], [float(v) for v in t.y]
    n = len(vals)
    if not n:
        return fig
    if max(vals) <= 0:                       # all losses: the length is the size of the loss
        vals = [-v for v in vals]
    hover = (t.hovertemplate or '%{x}: %{y}<extra></extra>').replace('%{x', '%{hovertext').replace('%{y', '%{x')
    out = go.Figure(go.Bar(
        x=vals, y=list(range(n)), orientation='h', marker=dict(color=t.marker.color), text=t.text,
        textposition='outside', textfont=dict(size=14, color=COLORS['primary']), cliponaxis=False,
        customdata=t.customdata, hovertext=names, hovertemplate=hover))
    lo, hi = min(vals + [0]), max(vals + [ref[0] if ref else 0, 0.01])
    out.update_layout(
        template='plotly_white', height=30 * n + (58 if ref else 26), bargap=0.32, showlegend=False,
        margin=dict(l=min(8 * max(len(x) for x in names) + 14, 150), r=10, t=36 if ref else 6, b=6),
        xaxis=dict(visible=False, fixedrange=True, range=[lo * 1.25, hi * (1.06 + 0.032 * max(len(str(x)) for x in (t.text if t.text is not None else [''])))]),
        yaxis=dict(range=[n - 0.4, -0.6], tickmode='array', tickvals=list(range(n)), ticktext=names, showgrid=False,
                   zeroline=False, fixedrange=True, tickfont=dict(size=14, color=COLORS['primary'])))
    if ref:
        out.add_vline(x=ref[0], line_width=1.5, line_color=COLORS['primary'], line_dash='dot')
        out.add_annotation(x=ref[0], y=1, yref='paper', yshift=20, text=ref[1], showarrow=False,
                           font=dict(size=13, color=COLORS['text_light']))
    return out


def tidy_scatter(fig, x_title, y_title, line=None, score=None, n=7):
    """A scatter that says who's who: the players who stand out are named on
    the chart, the key sits above it and the axes say what they measure.
    line: words for the diagonal. score: f(x, y) for who to name (default:
    the highest)."""
    dots = [t for t in fig.data if t.mode == 'markers' and t.x is not None and len(t.x)]
    tag = None
    pts = [(float(x), float(y), str(nm)) for t in dots
           for x, y, nm in zip(t.x, t.y, t.hovertext if t.hovertext is not None else [''] * len(t.x))
           if x is not None and y is not None and not (pd.isna(x) or pd.isna(y))]
    for t in fig.data:
        if t.mode == 'markers':
            h = t.hovertemplate or ''
            for k in re.findall(r'(?:^|<br>)([a-z_0-9]+)=', h):
                h = h.replace(f'{k}=', f"{_HOVER_WORDS.get(k, k.replace('_', ' ').capitalize())}: ")
            t.hovertemplate = re.sub(r'([A-Za-z0-9%)])=%', r'\1: %', re.sub(r'(<br>|^)(?:P|p)osition[=:] ?[A-Z]+', '', h))
            t.marker.line = dict(width=1, color='#ffffff')
            t.marker.opacity = 0.8
            if t.marker.sizeref:
                t.marker.sizeref = t.marker.sizeref * 2.6
            else:
                t.marker.size = 9
        elif t.mode == 'lines':
            t.line = dict(dash='dot', color=COLORS['text_light'], width=1.5)
            t.showlegend = False
            if line:
                tag = (float(t.x[-1]), float(t.y[0]) + 0.6 * (float(t.y[-1]) - float(t.y[0])))
                fig.add_annotation(x=tag[0], y=tag[1], text=line, showarrow=False, xanchor='right',
                                   font=dict(size=13, color=COLORS['text_light']))
    if pts:
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        x0, y0 = min(xs), min(ys)
        w, h = (max(xs) - x0) or 1, (max(ys) - y0) or 1
        # Room is judged for a phone (about 290 x 310 for the plot), so a name
        # never lands on another name or on somebody else's dot at any width
        at = [((q[0] - x0) / w * 290, (q[1] - y0) / h * 310) for q in pts]
        used = [((tag[0] - x0) / w * 290 - 45, (tag[1] - y0) / h * 310, 45)] if tag else []
        named = 0
        for x, y, nm in sorted(pts, key=lambda q: -(score(q[0], q[1]) if score else q[1])):
            px_, py_, half = (x - x0) / w * 290, (y - y0) / h * 310, len(nm) * 3.5 + 3
            for dx, dy, anchor in ((9, 0, 'left'), (-9, 0, 'right'), (0, 15, 'center'), (0, -15, 'center')):
                cx = px_ + (dx + half if dx > 0 else dx - half if dx < 0 else 0)
                cy = py_ + dy
                if (not nm or cx - half < -12 or cx + half > 304
                        or any(abs(cx - u) < half + v and abs(cy - q) < 17 for u, q, v in used)
                        or any(abs(cx - u) < half + 4 and abs(cy - q) < 11 and (abs(u - px_) > 0.5 or abs(q - py_) > 0.5)
                               for u, q in at)):
                    continue
                used.append((cx, cy, half))
                named += 1
                fig.add_annotation(x=x, y=y, text=nm, showarrow=False, xanchor=anchor, xshift=dx, yshift=dy,
                                   font=dict(size=13, color=COLORS['primary']))
                break
            if named >= n:
                break
    fig.update_layout(
        template='plotly_white', height=460, margin=dict(l=44, r=14, t=74, b=52), font=dict(family=FONT_FAMILY),
        legend=dict(title=None, orientation='h', x=0, xanchor='left', y=1, yanchor='top', yref='container',
                    font=dict(size=14), itemsizing='constant', bgcolor='rgba(0,0,0,0)'),
        xaxis=dict(title=dict(text=x_title, font=dict(size=14, color=COLORS['primary'])), showgrid=False, zeroline=False,
                   showline=True, linecolor='#cdbfd3', ticks='outside', tickcolor='#cdbfd3', fixedrange=True),
        yaxis=dict(title=None, zeroline=False, fixedrange=True, gridcolor='#efe9f2'))
    fig.add_annotation(x=0, y=1, xref='paper', yref='paper', yshift=16, xshift=-34, text=y_title, showarrow=False,
                       xanchor='left', font=dict(size=14, color=COLORS['primary']))
    return fig


STAT_CARD_STYLE = {'padding': '0'}

TABLE_STYLE_CELL = {
    'textAlign': 'left',
    'padding': '11px 14px',
    'fontFamily': FONT_FAMILY,
    'fontSize': '14px',
    'color': COLORS['text_dark'],
}

TABLE_STYLE_HEADER = {
    'backgroundColor': '#ffffff',
    'color': COLORS['text_dark'],
    'fontWeight': '600',
    'fontSize': '13.5px',
    'padding': '12px 14px'
}

TABLE_STYLE_DATA = {
    'backgroundColor': 'white',
}

# Signals in tables are shown as bold coloured text rather than pale cell shading.
_SIGNAL_TEXT = {'#e6fff2': '#0b7a4d', '#b9f5d3': '#0b7a4d', '#fde8ef': '#b3261e', '#fff8e1': '#8a5a00'}
_STRIPES = {'#fafafa', '#f8f9fa'}


def _table(**kw):
    """DataTable with the app's shared polish: no zebra stripes, signals as bold coloured text,
    numbers right-aligned, and on wide tables the first column fixed while the rest scroll."""
    cols = kw.get('columns') or []
    numeric = [c['id'] for c in cols if c.get('type') == 'numeric']

    sdc = []
    for rule in kw.get('style_data_conditional') or []:
        cond = rule.get('if', {})
        bg = str(rule.get('backgroundColor', '')).lower()
        if cond.get('row_index') == 'odd' and bg in _STRIPES:
            continue
        if 'column_id' in cond and bg in _SIGNAL_TEXT:
            rule = {k: v for k, v in rule.items() if k != 'backgroundColor'}
            rule.setdefault('color', _SIGNAL_TEXT[bg])
            rule['fontWeight'] = '700'
        sdc.append(rule)
    if 'style_data_conditional' in kw:
        kw['style_data_conditional'] = sdc

    scc = list(kw.get('style_cell_conditional') or [])
    aligned = {r.get('if', {}).get('column_id') for r in scc if 'textAlign' in r}
    scc += [{'if': {'column_id': c}, 'textAlign': 'right'} for c in numeric if c not in aligned]
    if scc:
        kw['style_cell_conditional'] = scc

    if len(cols) >= 7 and 'fixed_columns' not in kw:
        kw['fixed_columns'] = {'headers': True, 'data': 1}
        kw['style_table'] = {'minWidth': '100%', **(kw.get('style_table') or {})}
    return dash_table.DataTable(**kw)

# =============================================================================
# FETCH AND PROCESS DATA €” WRAPPED FOR AUTO-REFRESH
# =============================================================================

import time
import threading

# =============================================================================
# SHOT INTELLIGENCE — where chances are created and conceded (Understat)
# =============================================================================
# The FPL API has no location data, so this pulls shot-level data from
# Understat's JSON endpoints: every shot with pitch coordinates, xG, situation
# (open play / corner / free kick / penalty), body part and the action that
# set it up (cross, through ball, ...), plus per-match rosters for minutes and
# left/right positions.
#
# Fetch-once-per-match: a finished match never changes, so each one is
# downloaded once, stored in the snapshot SQLite DB and never re-requested.
# Current FPL season only. Understat is an unofficial source, so every fetch
# fails soft — nothing else in the app depends on it.

UNDERSTAT_BASE = 'https://understat.com/'
UNDERSTAT_HEADERS = {
    # Understat's data endpoints only answer JSON to requests that look like
    # its own page's XHR calls — without these the response is HTML or a 404.
    'User-Agent': ('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                   '(KHTML, like Gecko) Chrome/126.0 Safari/537.36'),
    'X-Requested-With': 'XMLHttpRequest',
    'Referer': UNDERSTAT_BASE,
    'Accept': 'application/json, text/javascript, */*; q=0.01',
}
SHOTS_REFRESH_INTERVAL = float(os.environ.get('SHOTS_REFRESH_INTERVAL_HOURS', '6')) * 3600
# Cap per sync so a from-scratch catch-up late in the season is spread over a
# few runs (10 minutes apart) instead of one long burst of requests.
SHOTS_MAX_PER_RUN = int(os.environ.get('SHOTS_MAX_MATCHES_PER_RUN', '60'))
SHOTS_REQUEST_GAP = 1.5          # seconds between match requests — be polite
# Matches of league-average "prior" each team's zone profile is shrunk toward.
# Same idea as FPL_TEAM_FORM_K: early-season profiles lean on the league,
# and earn their way out as real matches accumulate.
SHOT_PROFILE_K = float(os.environ.get('FPL_SHOT_PROFILE_K', '6'))

# Pitch geometry on Understat's 0-1 grid: X runs towards the goal being
# attacked (1 = goal line), Y runs across the pitch.
SHOT_BOX_X, SHOT_SIX_X = 0.83, 0.945
SHOT_BOX_Y = (0.211, 0.789)
SHOT_CENTRE_Y = (0.368, 0.632)   # six-yard-box width = the central channel
SHOT_BIG_CHANCE_XG = 0.30        # "high-quality chance" threshold

SET_PIECE_SITUATIONS = {'FromCorner', 'SetPiece', 'DirectFreekick'}
# Mutually exclusive split of every non-penalty shot. Flanks are always in
# the ATTACKING team's frame: 'op_left' = attacking down their own left.
SHOT_COMPONENTS = ['set_piece', 'cross', 'op_centre', 'op_left', 'op_right']
COMP_LABEL_ATT = {
    'set_piece': 'Set pieces', 'cross': 'Crosses', 'op_centre': 'Open play: central',
    'op_left': 'Open play: down their left', 'op_right': 'Open play: down their right',
}
# A defence conceding down ITS left is being attacked down the attacker's right.
COMP_LABEL_DEF = {
    'set_piece': 'Set pieces', 'cross': 'Crosses', 'op_centre': 'Open play: central',
    'op_left': 'Open play: down their right', 'op_right': 'Open play: down their left',
}
COMP_TAG = {'set_piece': 'Set pcs', 'cross': 'Crosses', 'op_centre': 'Central',
            'op_left': 'Left', 'op_right': 'Right'}

# Understat roster positions carry a side, which gives each player's flank
# directly and lets the app check Understat's Y orientation from the data.
_US_POS_SIDE = {
    'DL': 'left', 'DML': 'left', 'ML': 'left', 'AML': 'left', 'FWL': 'left',
    'DR': 'right', 'DMR': 'right', 'MR': 'right', 'AMR': 'right', 'FWR': 'right',
}


def _season_start_year():
    """FPL season start year (2026/27 -> 2026), which is also how Understat
    keys its seasons."""
    try:
        return int(str(SEASON.get('label', ''))[:4])
    except (TypeError, ValueError):
        now = datetime.now()
        return now.year if now.month >= 7 else now.year - 1


def _us_float(v, default=0.0):
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _us_int(v, default=0):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _shots_conn():
    conn = sqlite3.connect(SNAPSHOT_DB_PATH, timeout=30)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS us_matches (
            match_id INTEGER PRIMARY KEY, season INTEGER, kickoff TEXT,
            h_team TEXT, a_team TEXT, h_short TEXT, a_short TEXT,
            h_goals INTEGER, a_goals INTEGER, fetched_at REAL
        );
        CREATE TABLE IF NOT EXISTS us_shots (
            shot_id INTEGER PRIMARY KEY, match_id INTEGER, season INTEGER,
            minute INTEGER, result TEXT, x REAL, y REAL, xg REAL,
            player TEXT, player_id INTEGER, side TEXT, team TEXT, opponent TEXT,
            situation TEXT, shot_type TEXT, last_action TEXT, assisted_by TEXT
        );
        CREATE TABLE IF NOT EXISTS us_rosters (
            match_id INTEGER, player_id INTEGER, season INTEGER, team TEXT,
            player TEXT, position TEXT, minutes INTEGER, key_passes INTEGER,
            xa REAL, PRIMARY KEY (match_id, player_id)
        );
        CREATE INDEX IF NOT EXISTS ix_us_shots_season ON us_shots(season);
        CREATE INDEX IF NOT EXISTS ix_us_rosters_season ON us_rosters(season);
    """)
    return conn


# --- Backup to GitHub -------------------------------------------------------
# Render resets the server's disk on every deploy and every restart (including
# the ones caused by running out of memory), which would throw away every match
# downloaded since. When the projections log repo is set up, the season's shot
# data is also kept there as one compressed file and read back on start-up, so
# only genuinely new matches are fetched from Understat.
SHOTS_BACKUP_DIR = 'shots'
_SHOT_TABLES = ('us_matches', 'us_shots', 'us_rosters')


def _shots_backup_path(season):
    return f"{SHOTS_BACKUP_DIR}/{int(season)}.json.gz"


def save_shots_github(conn, season):
    """Write the season's matches, shots and rosters to the log repo."""
    import base64
    import gzip
    data = {'season': int(season), 'saved_at': datetime.utcnow().isoformat(timespec='seconds')}
    for t in _SHOT_TABLES:
        cur = conn.execute(f"SELECT * FROM {t} WHERE season = ?", (int(season),))
        data[t] = {'cols': [c[0] for c in cur.description], 'rows': cur.fetchall()}
    blob = gzip.compress(json.dumps(data, separators=(',', ':')).encode('utf-8'))
    path = _shots_backup_path(season)
    n = len(data['us_matches']['rows'])
    body = {'message': f"Shot data {season}: {n} matches",
            'content': base64.b64encode(blob).decode('ascii')}
    if MODEL_LOG_BRANCH:
        body['branch'] = MODEL_LOG_BRANCH
    for attempt in range(2):
        r = requests.get(_gh_url(path), headers=_gh_headers(), params=_gh_params(), timeout=20)
        if r.status_code == 200:
            body['sha'] = r.json().get('sha')
        elif r.status_code != 404:
            r.raise_for_status()
        r = requests.put(_gh_url(path), headers=_gh_headers(), json=body, timeout=60)
        if r.status_code in (200, 201):
            return n
        if r.status_code != 409 or attempt:
            r.raise_for_status()


def restore_shots_github(conn, season):
    """Add any matches from the backup that this server doesn't have yet.
    Returns how many matches were added (0 if there's no backup)."""
    import gzip
    r = requests.get(_gh_url(_shots_backup_path(season)), params=_gh_params(), timeout=60,
                     headers={**_gh_headers(), 'Accept': 'application/vnd.github.raw'})
    if r.status_code == 404:
        return 0
    r.raise_for_status()
    data = json.loads(gzip.decompress(r.content).decode('utf-8'))
    have = {row[0] for row in conn.execute("SELECT match_id FROM us_matches WHERE season = ?",
                                           (int(season),))}
    m = data.get('us_matches') or {}
    mid_at = m.get('cols', []).index('match_id') if 'match_id' in m.get('cols', []) else None
    new_ids = {row[mid_at] for row in m.get('rows', []) if mid_at is not None and row[mid_at] not in have}
    if not new_ids:
        return 0
    with conn:
        for t in ('us_shots', 'us_rosters', 'us_matches'):   # matches last: marks it complete
            block = data.get(t) or {}
            cols = block.get('cols') or []
            if 'match_id' not in cols:
                continue
            i = cols.index('match_id')
            rows = [row for row in block.get('rows') or [] if row[i] in new_ids]
            if rows:
                conn.executemany(f"INSERT OR REPLACE INTO {t} ({', '.join(cols)}) "
                                 f"VALUES ({', '.join('?' * len(cols))})", rows)
    return len(new_ids)


_US_SESSION = None


def _us_page_vars(html_text):
    """Data Understat embeds in its pages as  var x = JSON.parse('...');
    (hex-escaped). Returns {name: parsed value}."""
    out = {}
    for name, raw in re.findall(r"var\s+(\w+)\s*=\s*JSON\.parse\('(.*?)'\)", html_text, flags=re.S):
        try:
            txt = raw.encode('utf-8').decode('unicode_escape')
            try:   # \xC3\x98-style escapes are UTF-8 bytes: put them back together
                txt = txt.encode('latin-1').decode('utf-8')
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass
            out[name] = json.loads(txt)
        except Exception:
            pass
    return out


def _us_describe(r):
    """Short description of a non-JSON reply, for the sync notice."""
    t = r.text or ''
    m = re.search(r'<title>(.*?)</title>', t, flags=re.S | re.I)
    what = f'page "{m.group(1).strip()[:60]}"' if m else (repr(t[:60]) if t.strip() else 'empty reply')
    return f"HTTP {r.status_code}, {r.headers.get('Content-Type', '?').split(';')[0]}, {what}"


def _understat_get(path):
    """JSON from Understat's data endpoints. If Understat answers with a web
    page instead (it has changed how it serves data before), read the same
    data from the page itself; failing that, raise with what came back."""
    global _US_SESSION
    parts = path.split('/')
    page = (f"league/{parts[1]}/{parts[2]}" if parts[0] == 'getLeagueData' and len(parts) >= 3 else
            f"match/{parts[1]}" if parts[0] == 'getMatchData' and len(parts) >= 2 else '')
    if _US_SESSION is None:
        _US_SESSION = requests.Session()
        _US_SESSION.headers.update(UNDERSTAT_HEADERS)
        try:   # an ordinary page visit first, for any cookies the data calls need
            _US_SESSION.get(UNDERSTAT_BASE + (page or ''), timeout=20,
                            headers={'X-Requested-With': None, 'Accept': 'text/html,*/*;q=0.8'})
        except Exception:
            pass
    r = _US_SESSION.get(UNDERSTAT_BASE + path, timeout=20,
                        headers={'Referer': UNDERSTAT_BASE + page} if page else None)
    if r.ok:
        try:
            return r.json()
        except ValueError:
            pass
    first = _us_describe(r)
    if page:
        try:
            p = _US_SESSION.get(UNDERSTAT_BASE + page, timeout=20,
                                headers={'X-Requested-With': None, 'Accept': 'text/html,*/*;q=0.8'})
            v = _us_page_vars(p.text) if p.ok else {}
            if parts[0] == 'getLeagueData' and v.get('datesData'):
                return {'dates': v['datesData'], 'teams': v.get('teamsData'), 'players': v.get('playersData')}
            if parts[0] == 'getMatchData' and v.get('shotsData'):
                return {'shots': v['shotsData'], 'rosters': v.get('rostersData') or {}}
        except Exception:
            pass
    raise ValueError(first)


def parse_understat_match(match_id, payload, season, meta):
    """getMatchData payload -> (shot rows, roster rows) for the DB. Own goals
    are dropped: they aren't a chance the scoring side created."""
    payload = payload or {}
    shot_rows, roster_rows = [], []
    teams = {'h': meta.get('h_team'), 'a': meta.get('a_team')}
    shots = payload.get('shots') or {}
    for side in ('h', 'a'):
        team = teams[side]
        opp = teams['a' if side == 'h' else 'h']
        for s in (shots.get(side) or []):
            if s.get('result') == 'OwnGoal':
                continue
            shot_rows.append((
                _us_int(s.get('id')), match_id, season, _us_int(s.get('minute')),
                s.get('result'), _us_float(s.get('X')), _us_float(s.get('Y')),
                _us_float(s.get('xG')), s.get('player'), _us_int(s.get('player_id')),
                side, team, opp, s.get('situation'), s.get('shotType'),
                s.get('lastAction'), s.get('player_assisted') or None,
            ))
    rosters = payload.get('rosters') or {}
    for side in ('h', 'a'):
        block = rosters.get(side) or {}
        entries = block.values() if isinstance(block, dict) else block
        for r in entries:
            roster_rows.append((
                match_id, _us_int(r.get('player_id')), season, teams[side],
                r.get('player'), r.get('position'), _us_int(r.get('time')),
                _us_int(r.get('key_passes')), _us_float(r.get('xA')),
            ))
    return shot_rows, roster_rows


def sync_understat_shots():
    """Download any newly finished matches, then rebuild the shot model.
    Runs in a background thread; never raises."""
    with DATA_LOCK:
        if DATA.get('shots_syncing'):
            return
        DATA['shots_syncing'] = True
    error, fetched, pending = None, 0, 0
    backup = DATA.get('shots_backup')
    try:
        season = _season_start_year()
        conn = _shots_conn()
        try:
            if model_log_enabled() and not DATA.get('shots_restored'):
                try:
                    added = restore_shots_github(conn, season)
                    DATA['shots_restored'] = True
                    backup = f"restored {added} match(es) from backup" if added else backup
                    print(f"  Shot data: {added} match(es) restored from GitHub backup")
                except Exception as e:
                    backup = f"backup read failed ({type(e).__name__})"
                    print(f"  Shot data: backup read failed: {e}")
            try:
                league = _understat_get(f'getLeagueData/EPL/{season}')
                dates = league.get('dates') or []
            except Exception as e:
                dates = []
                error = f"Understat unreachable ({type(e).__name__}{': ' + str(e)[:110] if isinstance(e, ValueError) else ''})"
                print(f"  Shot data: {error}: {e}")
            finished = [d for d in dates if str(d.get('isResult')).lower() in ('true', '1')]
            have = {row[0] for row in conn.execute(
                "SELECT match_id FROM us_matches WHERE season = ?", (season,))}
            todo = sorted((d for d in finished if _us_int(d.get('id')) not in have),
                          key=lambda d: d.get('datetime') or '')
            pending = max(0, len(todo) - SHOTS_MAX_PER_RUN)
            if todo:
                print(f"  Shot data: fetching {min(len(todo), SHOTS_MAX_PER_RUN)} new "
                      f"match(es){f', {pending} queued for the next run' if pending else ''}")
            for d in todo[:SHOTS_MAX_PER_RUN]:
                mid = _us_int(d.get('id'))
                h, a = d.get('h') or {}, d.get('a') or {}
                meta = {'h_team': h.get('title'), 'a_team': a.get('title')}
                try:
                    payload = _understat_get(f'getMatchData/{mid}')
                except Exception as e:
                    error = f"Match fetch failed ({type(e).__name__}); will retry"
                    print(f"  Shot data: match {mid} failed: {e}")
                    pending += 1
                    break
                shot_rows, roster_rows = parse_understat_match(mid, payload, season, meta)
                goals = d.get('goals') or {}
                with conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO us_shots VALUES "
                        "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", shot_rows)
                    conn.executemany(
                        "INSERT OR REPLACE INTO us_rosters VALUES (?,?,?,?,?,?,?,?,?)",
                        roster_rows)
                    conn.execute(
                        "INSERT OR REPLACE INTO us_matches VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (mid, season, d.get('datetime'), meta['h_team'], meta['a_team'],
                         h.get('short_title'), a.get('short_title'),
                         _us_int(goals.get('h')), _us_int(goals.get('a')), time.time()))
                fetched += 1
                time.sleep(SHOTS_REQUEST_GAP)

            if fetched and model_log_enabled():
                try:
                    n = save_shots_github(conn, season)
                    backup = f"backed up ({n} matches)"
                    print(f"  Shot data: backed up {n} matches to GitHub")
                except Exception as e:
                    backup = f"backup save failed ({type(e).__name__})"
                    print(f"  Shot data: backup save failed: {e}")

            shots = pd.read_sql_query("SELECT * FROM us_shots WHERE season = ?", conn,
                                      params=(season,))
            rosters = pd.read_sql_query("SELECT * FROM us_rosters WHERE season = ?", conn,
                                        params=(season,))
            matches = pd.read_sql_query("SELECT * FROM us_matches WHERE season = ?", conn,
                                        params=(season,))
        finally:
            conn.close()

        changed = fetched > 0 or DATA.get('shot_intel') is None
        # While Understat can't be reached this runs every 10 minutes: only
        # rebuild for new matches, or when the FPL data has refreshed since
        if changed or DATA.get('shot_intel_from') != DATA.get('last_refresh'):
            built_from = DATA.get('last_refresh')
            intel = build_shot_intel(shots, rosters, matches, DATA.get('teams_df'),
                                     DATA.get('fixtures_data'), DATA.get('df_active'))
        else:
            built_from, intel = DATA.get('shot_intel_from'), DATA.get('shot_intel')
        with DATA_LOCK:
            DATA['shot_intel'], DATA['shot_intel_from'] = intel, built_from
            if changed and intel is not None:
                DATA['shots_version'] = int(time.time())
            DATA['shots_status'] = {
                'synced_at': time.time(), 'matches': int(len(matches)),
                'pending': pending, 'error': error, 'fetched': fetched,
            }
            DATA['shots_backup'] = backup
        if intel is not None:
            print(f"  Shot data: {len(matches)} matches, {len(shots)} shots stored "
                  f"({fetched} new). Orientation: {intel['orientation_note']}")
            if intel.get('unmatched_teams'):
                print(f"  Shot data WARNING: unmatched Understat teams "
                      f"{intel['unmatched_teams']} — add them to _ODDS_TEAM_ALIASES")
    except Exception as e:
        error = f"Shot model failed ({type(e).__name__})"
        print(f"  Shot data ERROR: {e}")
        with DATA_LOCK:
            DATA['shots_status'] = {'synced_at': time.time(), 'error': error,
                                    'pending': pending, 'fetched': fetched}
    finally:
        with DATA_LOCK:
            DATA['shots_syncing'] = False
            retry_soon = pending > 0 or error is not None
            DATA['shots_next_due'] = time.time() + (600 if retry_soon else SHOTS_REFRESH_INTERVAL)


def check_shots_sync():
    """Kick off a background shot sync when due. Cheap to call often."""
    if DATA.get('shots_syncing') or time.time() < DATA.get('shots_next_due', 0):
        return
    if DATA.get('teams_df') is None:
        return   # FPL data not loaded yet — team mapping needs it
    with DATA_LOCK:
        DATA['shots_next_due'] = time.time() + 600   # debounce concurrent callers
    threading.Thread(target=sync_understat_shots, daemon=True).start()


# --- Model ------------------------------------------------------------------

def _classify_shots(shots, y0_is_right):
    """Add zone / channel / component columns in the attacking team's frame."""
    s = shots.copy()
    x, y = s['x'], s['y']
    in_centre = (y >= SHOT_CENTRE_Y[0]) & (y <= SHOT_CENTRE_Y[1])
    in_box_w = (y >= SHOT_BOX_Y[0]) & (y <= SHOT_BOX_Y[1])
    s['zone'] = np.select(
        [(x >= SHOT_SIX_X) & in_centre, (x >= SHOT_BOX_X) & in_centre,
         (x >= SHOT_BOX_X) & in_box_w],
        ['six_yard', 'central_box', 'wide_box'], 'outside_box')
    low, high = y < SHOT_CENTRE_Y[0], y > SHOT_CENTRE_Y[1]
    right = low if y0_is_right else high
    left = high if y0_is_right else low
    s['channel'] = np.select([left, right], ['left', 'right'], 'centre')
    # Horizontal plot coordinate with the attacked goal at the top: the
    # attacker's right is on the right of the picture.
    s['hx'] = (1 - y) if y0_is_right else y
    sit = s['situation'].fillna('')
    pen = sit == 'Penalty'
    sp = sit.isin(SET_PIECE_SITUATIONS)
    cross = (~sp) & (~pen) & (s['last_action'].fillna('') == 'Cross')
    s['component'] = np.select(
        [pen, sp, cross, s['channel'] == 'left', s['channel'] == 'right'],
        ['penalty', 'set_piece', 'cross', 'op_left', 'op_right'], 'op_centre')
    s['is_goal'] = s['result'].fillna('') == 'Goal'
    return s


def _detect_orientation(shots, rosters):
    """Which way does Understat's Y axis run? Measured, not assumed: players
    listed on the right (AMR, MR, DR, ...) should shoot from right of centre.
    Falls back to 'Y=0 is the attacker's right' until there's enough data."""
    if rosters is None or rosters.empty or shots.empty:
        return True, 'default (not enough data yet to check)'
    side = rosters[['match_id', 'player_id', 'position']].copy()
    side['pside'] = side['position'].map(_US_POS_SIDE)
    m = shots.merge(side[['match_id', 'player_id', 'pside']],
                    on=['match_id', 'player_id'], how='left')
    r_y = m.loc[m['pside'] == 'right', 'y']
    l_y = m.loc[m['pside'] == 'left', 'y']
    if len(r_y) < 25 or len(l_y) < 25:
        return True, 'default (not enough data yet to check)'
    y0_right = bool(r_y.mean() < l_y.mean())
    gap = abs(r_y.mean() - l_y.mean())
    return y0_right, f"measured from {len(r_y) + len(l_y)} wide-player shots (separation {gap:.2f})"


def _match_counts(matches, team_map, match_ids=None):
    mm = matches if match_ids is None else matches[matches['match_id'].isin(match_ids)]
    ids = pd.concat([mm['h_team'], mm['a_team']]).map(team_map).dropna().astype(int)
    return ids.value_counts().to_dict()


def _profiles_from(np_shots, n_by_team):
    """Shrunk per-match xG rates by component, created and conceded."""
    n_team_matches = sum(n_by_team.values())
    if n_team_matches == 0 or np_shots.empty:
        return None, None
    tot = np_shots.groupby('component')['xg'].sum()
    league = {c: float(tot.get(c, 0.0)) / n_team_matches for c in SHOT_COMPONENTS}
    made = np_shots.groupby(['team_id', 'component'])['xg'].sum()
    conc = np_shots.groupby(['opp_id', 'component'])['xg'].sum()
    K = SHOT_PROFILE_K
    profiles = {}
    for tid, n in n_by_team.items():
        cr, cc = {}, {}
        for c in SHOT_COMPONENTS:
            cr[c] = (float(made.get((tid, c), 0.0)) + K * league[c]) / (n + K)
            cc[c] = (float(conc.get((tid, c), 0.0)) + K * league[c]) / (n + K)
        profiles[tid] = {'n': int(n), 'created': cr, 'conceded': cc,
                         'created_total': sum(cr.values()), 'conceded_total': sum(cc.values())}
    return profiles, league


def shot_matchup(att, dfn, league):
    """
    Style-aware expected npxG for `att` attacking `dfn`, vs a strength-only
    baseline. Each component: attack rate x defence leak rate / league rate.
    If both sides have league-typical mixes the two agree exactly; the gap is
    the matchup — an attack built on crosses meeting a defence that leaks
    them. Returns (baseline, style_total, per-component xG, per-component
    edge vs what a league-typical mix would give).
    """
    lt = sum(league.values())
    if not att or not dfn or lt <= 0:
        return None
    base = att['created_total'] * dfn['conceded_total'] / lt
    comps, edges = {}, {}
    for c in SHOT_COMPONENTS:
        if league[c] <= 0:
            continue
        comps[c] = att['created'][c] * dfn['conceded'][c] / league[c]
        edges[c] = comps[c] - base * league[c] / lt
    return base, sum(comps.values()), comps, edges


def _validate_matchups(np_shots, matches, team_map, fixtures):
    """
    Out-of-sample check: for each gameweek, build profiles only from earlier
    gameweeks, predict each team's npxG in that gameweek both ways, and
    compare with what actually happened. Tells you whether the style model
    earns its keep before you lean on it.
    """
    if not fixtures or matches.empty:
        return None
    ev = {(f.get('team_h'), f.get('team_a')): f.get('event') for f in fixtures}
    mm = matches.copy()
    mm['h_id'] = mm['h_team'].map(team_map)
    mm['a_id'] = mm['a_team'].map(team_map)
    mm['gw'] = [ev.get((h, a)) for h, a in zip(mm['h_id'], mm['a_id'])]
    mm = mm.dropna(subset=['gw', 'h_id', 'a_id'])
    if mm.empty:
        return None
    actual = np_shots.groupby(['match_id', 'team_id'])['xg'].sum()
    err_b, err_s, closer = [], [], 0
    for g in sorted(mm['gw'].unique()):
        train = mm[mm['gw'] < g]
        test = mm[mm['gw'] == g]
        if train.empty:
            continue
        n_by = _match_counts(train, team_map)
        if len(n_by) < 16 or min(n_by.values()) < 3:
            continue   # too early: most teams need 3+ matches of history
        prof, league = _profiles_from(np_shots[np_shots['match_id'].isin(train['match_id'])], n_by)
        if not prof:
            continue
        for _, r in test.iterrows():
            for att_id, def_id in ((r['h_id'], r['a_id']), (r['a_id'], r['h_id'])):
                res = shot_matchup(prof.get(att_id), prof.get(def_id), league)
                if res is None:
                    continue
                base, style = res[0], res[1]
                act = float(actual.get((r['match_id'], att_id), 0.0))
                eb, es = abs(base - act), abs(style - act)
                err_b.append(eb)
                err_s.append(es)
                closer += es < eb
    if not err_b:
        return None
    n = len(err_b)
    return {'n': n, 'mae_base': float(np.mean(err_b)), 'mae_style': float(np.mean(err_s)),
            'closer_pct': 100.0 * closer / n}


def _norm_person(s):
    import unicodedata
    import re
    s = unicodedata.normalize('NFKD', str(s or '')).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r"[^a-z ]", " ", s.replace('-', ' ').replace("'", ''))
    return ' '.join(s.split())


# Letters that don't split into a base letter plus accent, spelled the way
# people type them (Ødegaard -> Odegaard).
_SEARCH_LETTERS = str.maketrans({'Ø': 'O', 'ø': 'o', 'Æ': 'Ae', 'æ': 'ae', 'ß': 'ss', 'Ł': 'L', 'ł': 'l',
                                 'Đ': 'D', 'đ': 'd', 'Þ': 'Th', 'þ': 'th', 'ı': 'i', 'Œ': 'Oe', 'œ': 'oe'})


def _player_search_text(data, pid, label):
    """Hidden search text for a player dropdown option, so typing a first name,
    full name or a name without accents ("Josko Gvardiol") finds the player.
    The visible label is unchanged."""
    boot = data.get('bootstrap_data') or {}
    cached = data.get('_search_names')
    if cached and cached[0] is boot:
        names = cached[1]
    else:
        names = {}
        for e in boot.get('elements') or []:
            first, second, web = e.get('first_name') or '', e.get('second_name') or '', e.get('web_name') or ''
            raw = f"{first} {second} {web}"
            plain = _norm_person(raw.translate(_SEARCH_LETTERS))
            names[e.get('id')] = f"{raw} {plain}"
        data['_search_names'] = (boot, names)   # rebuilt after each refresh
    return f"{label} {names.get(int(pid), '')}"


def _person_candidates(df_fpl):
    """{team id: [(fpl id, full name, web name, first, second)]}, normalised."""
    cands = {}
    for r in df_fpl.itertuples(index=False):
        first = _norm_person(getattr(r, 'first_name', '') or '')
        second = _norm_person(getattr(r, 'second_name', '') or '')
        web = _norm_person(r.web_name)
        full = f"{first} {second}".strip() or web
        cands.setdefault(r.team, []).append((r.id, full, web, first, second))
    return cands


def _match_person(name, pool):
    """(fpl id, level) for a name within one club's candidates — level 0 is
    an exact full-name match, higher is looser — or (None, None). Ambiguous
    matches are left out rather than guessed."""
    import difflib
    nm = _norm_person(name)
    toks = set(nm.split())
    if not nm or not pool:
        return None, None
    strategies = (
        lambda c: c[1] == nm,
        lambda c: c[2] == nm,
        lambda c: toks <= set(c[1].split()) or set(c[1].split()) <= toks,
        lambda c: bool(c[4]) and nm.split()[-1] == c[4].split()[-1]
                  and c[3][:1] == nm[:1],
        lambda c: bool(c[2]) and set(c[2].split()) <= toks,
    )
    for level, test in enumerate(strategies):
        m = [c for c in pool if test(c)]
        if len(m) == 1:
            return m[0][0], level
        if len(m) > 1:
            return None, None   # ambiguous at this level — don't guess
    best = difflib.get_close_matches(nm, [c[1] for c in pool], n=2, cutoff=0.85)
    if len(best) == 1:
        return next(c[0] for c in pool if c[1] == best[0]), len(strategies)
    return None, None


def _map_players_to_fpl(us_players, df_fpl):
    """Understat player -> FPL element id, matched within the same club.
    Returns {understat_player_id: fpl_id}. Ambiguous matches are left out
    rather than guessed."""
    if df_fpl is None or df_fpl.empty:
        return {}
    cands = _person_candidates(df_fpl)
    out = {}
    for pid, name, tid in us_players[['player_id', 'player', 'team_id']].itertuples(index=False):
        if pd.isna(tid):
            continue
        hit, _ = _match_person(name, cands.get(int(tid), []))
        if hit is not None:
            out[int(pid)] = int(hit)
    return out


def _player_shot_table(s, rosters, team_map, df_fpl):
    """Per-player chance quality, chance creation and flank, FPL-linked."""
    if rosters is None or rosters.empty:
        return pd.DataFrame()
    ro = rosters.copy()
    ro['team_id'] = ro['team'].map(team_map)
    mins = ro.groupby('player_id')['minutes'].sum()
    latest = ro.sort_values('match_id').groupby('player_id').tail(1).set_index('player_id')
    started = ro[ro['position'].fillna('Sub') != 'Sub']
    side_mode = started.groupby('player_id')['position'].agg(
        lambda p: Counter(_US_POS_SIDE.get(x, 'centre') for x in p).most_common(1)[0][0])

    np_s = s[s['component'] != 'penalty']
    g = np_s.groupby('player_id')
    t = pd.DataFrame({
        'shots': g.size(),
        'npxg': g['xg'].sum(),
        'box_shots': g['zone'].apply(lambda z: (z != 'outside_box').sum()),
        'big_chances': g['xg'].apply(lambda x: (x >= SHOT_BIG_CHANCE_XG).sum()),
        'headers': g['shot_type'].apply(lambda x: (x == 'Head').sum()),
        'sp_npxg': g.apply(lambda d: d.loc[d['component'] == 'set_piece', 'xg'].sum()),
        'np_goals': g['is_goal'].sum(),
    })
    # Chances created: shots a player set up, linked back to his roster id
    ast = np_s.dropna(subset=['assisted_by'])[['match_id', 'team', 'assisted_by', 'xg',
                                                'component']]
    ast = ast.merge(ro[['match_id', 'team', 'player', 'player_id']].rename(
        columns={'player': 'assisted_by', 'player_id': 'creator_id'}),
        on=['match_id', 'team', 'assisted_by'], how='inner')
    ga = ast.groupby('creator_id')
    created = pd.DataFrame({
        'chances_created': ga.size(),
        'xa': ga['xg'].sum(),
        'crosses_created': ga['component'].apply(lambda c: (c == 'cross').sum()),
        'sp_created': ga['component'].apply(lambda c: (c == 'set_piece').sum()),
        'sp_xa': ga.apply(lambda d: d.loc[d['component'] == 'set_piece', 'xg'].sum()),
    })
    base = pd.DataFrame({'minutes': mins})
    base = base.join(latest[['player', 'team_id']]).join(t).join(created)
    base['side'] = side_mode.reindex(base.index).fillna('centre')
    base = base.reset_index().rename(columns={'index': 'player_id'})
    fill0 = ['shots', 'npxg', 'box_shots', 'big_chances', 'headers', 'sp_npxg', 'np_goals',
             'chances_created', 'xa', 'crosses_created', 'sp_created', 'sp_xa']
    base[fill0] = base[fill0].fillna(0)
    base = base[(base['shots'] > 0) | (base['chances_created'] > 0)]
    m90 = base['minutes'].where(base['minutes'] > 0) / 90
    base['shots_90'] = base['shots'] / m90
    base['npxg_90'] = base['npxg'] / m90
    base['xa_90'] = base['xa'] / m90
    base['chances_90'] = base['chances_created'] / m90
    base['big_90'] = base['big_chances'] / m90
    base['sp_threat_90'] = (base['sp_npxg'] + base['sp_xa']) / m90
    base['xg_per_shot'] = base['npxg'] / base['shots'].where(base['shots'] > 0)
    base['box_pct'] = 100 * base['box_shots'] / base['shots'].where(base['shots'] > 0)
    base['head_pct'] = 100 * base['headers'] / base['shots'].where(base['shots'] > 0)
    base['cross_pct'] = 100 * base['crosses_created'] / base['chances_created'].where(
        base['chances_created'] > 0)
    fmap = _map_players_to_fpl(base, df_fpl)
    base['fpl_id'] = base['player_id'].map(fmap)
    return base


def build_shot_intel(shots, rosters, matches, teams_df, fixtures, df_active):
    """Everything the Shot Intelligence pages need, computed once per sync."""
    if shots is None or shots.empty or matches is None or matches.empty \
            or teams_df is None or teams_df.empty:
        return None
    fpl_names = dict(zip(teams_df['id'], teams_df['name']))
    id_by_short = {str(v).upper(): k for k, v in zip(teams_df['id'], teams_df['short_name'])}
    shorts = dict(zip(matches['h_team'], matches['h_short']))
    shorts.update(zip(matches['a_team'], matches['a_short']))
    team_map, unmatched = {}, []
    for title in sorted(set(matches['h_team']) | set(matches['a_team'])):
        tid = match_odds_team_to_fpl(title, fpl_names)
        if tid is None:
            tid = id_by_short.get(str(shorts.get(title) or '').upper())
        if tid is None:
            unmatched.append(title)
        else:
            team_map[title] = int(tid)

    y0_right, orient_note = _detect_orientation(shots, rosters)
    s = _classify_shots(shots, y0_right)
    s['team_id'] = s['team'].map(team_map)
    s['opp_id'] = s['opponent'].map(team_map)
    s = s.dropna(subset=['team_id', 'opp_id'])
    s['team_id'] = s['team_id'].astype(int)
    s['opp_id'] = s['opp_id'].astype(int)
    np_s = s[s['component'] != 'penalty']

    n_by = _match_counts(matches, team_map)
    profiles, league = _profiles_from(np_s, n_by)
    if not profiles:
        return None

    # Raw (unshrunk) descriptors for the team table
    team_rows = []
    for tid, p in profiles.items():
        n = max(p['n'], 1)
        mine = np_s[np_s['team_id'] == tid]
        vs = np_s[np_s['opp_id'] == tid]
        op_vs = vs[vs['component'] != 'set_piece']
        op_mine = mine[mine['component'] != 'set_piece']
        tot_vs_op = op_vs['xg'].sum()
        def _pct(num, den):
            return round(100 * num / den, 1) if den > 0 else None
        team_rows.append({
            'team_id': tid, 'team': fpl_names.get(tid, str(tid)), 'matches': p['n'],
            'npxg_for_pm': round(mine['xg'].sum() / n, 2),
            'npxg_against_pm': round(vs['xg'].sum() / n, 2),
            'sp_for_pm': round(mine.loc[mine['component'] == 'set_piece', 'xg'].sum() / n, 2),
            'sp_against_pm': round(vs.loc[vs['component'] == 'set_piece', 'xg'].sum() / n, 2),
            'cross_pct_for': _pct(op_mine.loc[op_mine['component'] == 'cross', 'xg'].sum(),
                                  op_mine['xg'].sum()),
            'box_pct_for': _pct(mine.loc[mine['zone'] != 'outside_box', 'xg'].sum(),
                                mine['xg'].sum()),
            'box_pct_against': _pct(vs.loc[vs['zone'] != 'outside_box', 'xg'].sum(),
                                    vs['xg'].sum()),
            # Defender's perspective: attacker's right = the defence's left
            'conc_their_left_pct': _pct(op_vs.loc[op_vs['channel'] == 'right', 'xg'].sum(), tot_vs_op),
            'conc_centre_pct': _pct(op_vs.loc[op_vs['channel'] == 'centre', 'xg'].sum(), tot_vs_op),
            'conc_their_right_pct': _pct(op_vs.loc[op_vs['channel'] == 'left', 'xg'].sum(), tot_vs_op),
        })

    players = _player_shot_table(s, rosters, team_map, df_active)
    validation = _validate_matchups(np_s, matches, team_map, fixtures)
    last_kick = str(matches['kickoff'].dropna().max() or '')[:10]
    s = s.merge(matches[['match_id', 'kickoff']], on='match_id', how='left')
    return {
        'shots': s[['match_id', 'kickoff', 'team_id', 'opp_id', 'player', 'player_id', 'minute', 'x', 'hx',
                    'xg', 'result', 'is_goal', 'situation', 'shot_type', 'last_action',
                    'zone', 'channel', 'component']].reset_index(drop=True),
        'profiles': profiles, 'league': league, 'team_table': pd.DataFrame(team_rows),
        'players': players, 'validation': validation, 'team_map': team_map,
        'unmatched_teams': unmatched, 'y0_is_right': y0_right,
        'orientation_note': orient_note, 'n_matches': int(len(matches)),
        'last_match_date': last_kick,
    }


# Global data store
DATA = {
    'last_refresh': 0,
    'refreshing': False,
    'odds_last_refresh': 0,
}
DATA_LOCK = threading.Lock()
REFRESH_INTERVAL = 3 * 60 * 60  # 3 hours in seconds

# The-odds-api free tier is 500 credits/month, and an h2h+totals call costs
# markets x regions = 2 credits. Polling it on the same 3-hour cadence as
# core stats (8x/day) burns ~480-496 credits/month on the routine cycle
# alone, before a single Render restart or local dev run — i.e. it silently
# exhausts the free quota most months (fetch_market_lambdas fails soft, so
# this would never surface as an error, just as the market blend quietly
# stopping). Odds also don't move hour-to-hour the way stats do; the value
# is in catching team news that lands well before kickoff, not in polling
# every 3 hours. Override via ODDS_REFRESH_INTERVAL_HOURS if needed.
ODDS_REFRESH_INTERVAL = int(os.environ.get('ODDS_REFRESH_INTERVAL_HOURS', 6)) * 60 * 60
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fpl_cache.pkl')

# Keys to persist in cache (excludes transient flags like 'refreshing')
_CACHE_KEYS = [
    'bootstrap_data', 'df', 'df_active', 'current_gw', 'next_gw',
    'total_managers', 'fixtures_data', 'teams_df', 'fixture_difficulty',
    'player_histories', 'sorted_teams', 'next_gw_num', 'last_refresh',
    'heavy_loaded', 'fixture_anchor_gw', 'season_started', 'season_label',
    'last_season_priors',
    'xg_ledger', 'odds_lambdas', 'odds_last_refresh', 'football_data_last_sync', 'scorer_odds',
    'xcs_next', 'delta_basis', 'deadline_owners',
    'pred_logs', 'gw_actuals', 'model_scoreboard', 'model_log_status',
    'team_ratings', 'team_match_records', 'top_eo_cache', 'top_eo_n',
]

# Bump whenever the shape of cached data changes, or at a season rollover.
# A mismatch (or an over-age cache) forces a clean fetch instead of serving
# last season's teams and players from disk.
CACHE_VERSION = 14
# Render sets RENDER_GIT_COMMIT on every deploy. Stamping the cache with it
# means a new deploy never reuses data pickled by an older build (or a local
# run that ended up in the repo), so "Updated" always resets on deploy.
BUILD_ID = os.environ.get('RENDER_GIT_COMMIT', 'local')
MAX_CACHE_AGE = REFRESH_INTERVAL


def save_cache():
    """Persist current DATA to disk so next startup is instant."""
    try:
        payload = {k: DATA[k] for k in _CACHE_KEYS if k in DATA}
        payload['_cache_version'] = CACHE_VERSION
        payload['_season_label'] = SEASON['label']
        payload['_build'] = BUILD_ID
        with open(CACHE_PATH, 'wb') as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        size_mb = os.path.getsize(CACHE_PATH) / (1024 * 1024)
        print(f"  Cache saved ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"  Warning: failed to save cache: {e}")


def load_cache():
    """
    Load cached DATA from disk. Returns True if cache was loaded successfully.
    """
    if not os.path.exists(CACHE_PATH):
        print("  No cache file found — will fetch from API")
        return False
    try:
        with open(CACHE_PATH, 'rb') as f:
            cached = pickle.load(f)

        age = time.time() - cached.get('last_refresh', 0)
        age_hrs = age / 3600

        # Reject a cache written by an older build or a previous season —
        # otherwise startup silently serves last season's teams and players.
        if cached.get('_cache_version') != CACHE_VERSION:
            print(f"  Cache version mismatch "
                  f"(found {cached.get('_cache_version')}, need {CACHE_VERSION}) — refetching")
            return False
        if age > MAX_CACHE_AGE:
            print(f"  Cache is {age_hrs:.1f}h old (limit {MAX_CACHE_AGE / 3600:.0f}h) — refetching")
            return False
        if cached.get('_build', 'local') != BUILD_ID:
            print(f"  Cache is from build {str(cached.get('_build'))[:7]}, this is "
                  f"{BUILD_ID[:7]} — new deploy, refetching")
            return False

        print(f"  Cache found ({age_hrs:.1f}h old, season {cached.get('_season_label')}) — loading...")
        cached.pop('_cache_version', None)
        cached.pop('_season_label', None)
        cached.pop('_build', None)
        with DATA_LOCK:
            DATA.update(cached)
            DATA['refreshing'] = False
        # Rebuild SEASON from the cached bootstrap so photo URLs, thresholds
        # and the season label match what the cache was built against.
        if cached.get('bootstrap_data'):
            build_season_config(cached['bootstrap_data'])
        print(f"  Cache loaded — all tabs ready")
        return True
    except Exception as e:
        print(f"  Warning: failed to load cache: {e}")
        return False


def refresh_core_data():
    """
    Phase 1: Fetch bootstrap + fixtures only (2 API calls).
    Gives us team names, player stats, fixture difficulty, next-fixture info,
    transfers, differentials — everything EXCEPT individual player histories.
    Fast enough to run synchronously at startup (~2-3 seconds).
    """
    with DATA_LOCK:
        if DATA.get('refreshing'):
            return
        DATA['refreshing'] = True

    try:
        print(f"\n{'=' * 60}")
        print(f"  Phase 1: Core data refresh ({datetime.now().strftime('%H:%M:%S')})")
        print(f"{'=' * 60}")

        print("Fetching FPL data...")
        bootstrap_data = fetch_bootstrap_data()
        build_season_config(bootstrap_data)
        df = process_player_data(bootstrap_data)
        current_gw = get_current_gameweek(bootstrap_data)
        next_gw = get_next_gameweek(bootstrap_data)
        started = season_has_started(bootstrap_data)

        # Pre-season FPL zeroes every player's minutes, so a `minutes > 0` filter
        # empties df_active and blanks the whole app. Fall back to the API's
        # `can_select` flag until the first gameweek has actually been played.
        if started:
            df_active = df[df['minutes'] > 0].copy()
        elif 'can_select' in df.columns:
            df_active = df[df['can_select'].fillna(True)].copy()
        else:
            df_active = df[df['status'] != 'u'].copy()
        print(f"  Season started: {started} | active players: {len(df_active)}")

        # Initialise consistency columns as NaN (Phase 2 will populate these)
        for col in ['p_10', 'p_15', 'sim_mean',
                    'qualifying_games', 'bonus_games', 'hit_rate', 'starts_60',
                    'bonus_games_60', 'defcon_per_90_games', 'defcon_var',
                    'avg_defcon_qualifying', 'max_defcon_game', 'min_defcon_game']:
            df_active[col] = np.nan

        # Fetch fixture difficulty data
        print("Fetching fixture data...")
        fixtures_data = fetch_fixtures()
        teams_df = pd.DataFrame(bootstrap_data['teams'])
        # The GW we're planning for (GW1 pre-season, not GW2)
        next_gw_num = get_target_gw_num(bootstrap_data)
        # Fixture look-ahead starts AT the target GW, so anchor one behind it
        fixture_anchor_gw = next_gw_num - 1
        # Next 5 GWs only. A season-long average FDR converges to ~3 for every
        # team (useless for ranking), and a 30-fixture string swamps every table
        # that shows it. 5 GWs is the planning horizon that differentiates teams.
        fixture_difficulty = calculate_fixture_difficulty(
            fixtures_data, teams_df, fixture_anchor_gw, num_gameweeks=5)
        print(f"  Calculated 5-GW fixture difficulty for {len(fixture_difficulty)} teams")

        df_active['avg_fdr_5'] = df_active['team'].map(lambda x: fixture_difficulty.get(x, {}).get('avg_fdr'))
        df_active['fixture_string'] = df_active['team'].map(
            lambda x: fixture_difficulty.get(x, {}).get('fixture_string'))
        df_active['fixture_count'] = df_active['team'].map(lambda x: fixture_difficulty.get(x, {}).get('fixture_count'))


        # Market-implied goal expectations (no-op without ODDS_API_KEY).
        # Only actually calls the API when ODDS_REFRESH_INTERVAL has
        # elapsed since the last successful pull — see the constant's
        # definition for why this can't run on every 3-hour Phase 1 cycle.
        odds_fetched = False
        if ODDS_API_KEY and model_log_enabled() and not DATA.get('odds_restored'):
            try:
                restore_odds_state_github()
            except Exception as e:
                print(f"  Odds restore skipped ({type(e).__name__}: {e})")
            DATA['odds_restored'] = True
        odds_age = time.time() - DATA.get('odds_last_refresh', 0)
        _odds_every = odds_refresh_interval()
        if ODDS_API_KEY and _odds_every is not None and (odds_age > _odds_every
                                                         or not DATA.get('odds_lambdas')):
            odds_lambdas = fetch_market_lambdas(teams_df)
            if odds_lambdas or not DATA.get('odds_lambdas'):
                with DATA_LOCK:
                    DATA['odds_lambdas'] = odds_lambdas
                    DATA['odds_last_refresh'] = time.time()
                odds_fetched = bool(odds_lambdas)
            else:
                odds_lambdas = DATA.get('odds_lambdas', {}) or {}
        else:
            odds_lambdas = DATA.get('odds_lambdas', {}) or {}
            if ODDS_API_KEY:
                print(f"  Odds cache is {odds_age / 3600:.1f}h old "
                      + (f"(next pull after {_odds_every / 3600:.0f}h) — reusing" if _odds_every
                         else "(credits held back until the monthly reset) — reusing"))

        # Anytime-scorer prices for the gameweek being planned (optional;
        # at most two pulls per gameweek — see scorer_odds_due)
        scorer = DATA.get('scorer_odds') or {}
        if ODDS_API_KEY and PLAYER_ODDS_ENABLED:
            try:
                _ev = next((e for e in bootstrap_data.get('events', [])
                            if e.get('id') == next_gw_num), None)
                _deadline = _to_utc_naive(_ev.get('deadline_time')) if _ev else None
                if scorer_odds_due(scorer, next_gw_num, _deadline):
                    fresh = fetch_scorer_odds(df_active, teams_df, fixtures_data,
                                              next_gw_num, odds_lambdas)
                    if fresh is not None:
                        if not fresh.get('lams') and scorer.get('gw') == next_gw_num:
                            # keep this gameweek's earlier prices
                            fresh = {**scorer, **{k: v for k, v in fresh.items()
                                                  if k in ('fetched_at', 'blocked_until', 'error')}}
                        scorer = fresh
                        with DATA_LOCK:
                            DATA['scorer_odds'] = scorer
                        odds_fetched = True
            except Exception as e:
                print(f"  Scorer odds skipped ({type(e).__name__}: {e})")
        if odds_fetched and model_log_enabled():
            try:
                save_odds_state_github()
            except Exception as e:
                print(f"  Odds save to GitHub failed ({type(e).__name__}: {e})")
        _scorer_lams = scorer.get('lams') if scorer.get('gw') == next_gw_num else None
        df_active['mkt_goal_lam'] = (df_active['id'].map(_scorer_lams) if _scorer_lams
                                     else np.nan)

        # Expected-goals ledger: team xGF/xGC per match, from keeper xGC.
        # Feeds every team-level form estimate below. Failure here is
        # non-fatal — the models fall back to actual goals.
        try:
            xg_ledger = build_team_xg_ledger(df_active)
        except Exception as e:
            print(f"  xG ledger unavailable ({e}) — falling back to actual goals")
            xg_ledger = {}
        with DATA_LOCK:
            DATA['xg_ledger'] = xg_ledger

        # Team ratings (attack / defence / home advantage) fitted from this
        # season's xG and last season's, plus bookmaker prices — the base of
        # every team model below.
        try:
            sync_football_data_prices()
        except Exception as e:
            print(f"  football-data.co.uk sync skipped ({e})")
        try:
            team_ratings, team_records = compute_team_ratings(fixtures_data, teams_df, xg_ledger)
        except Exception as e:
            print(f"  Team ratings unavailable ({e}) — using strength ratings / form")
            team_ratings, team_records = None, []
        with DATA_LOCK:
            DATA['team_ratings'] = team_ratings
            DATA['team_match_records'] = team_records

        # Attack/defence-specific FDR (next 5 GWs), from the ratings
        custom_fdr = calculate_custom_fdr(fixtures_data, teams_df, fixture_anchor_gw,
                                          num_gameweeks=5, ratings=team_ratings)
        for col, key in [('att_fdr_5', 'att_fdr'), ('def_fdr_5', 'def_fdr'),
                         ('next_att_fdr', 'next_att_fdr'), ('next_def_fdr', 'next_def_fdr')]:
            df_active[col] = df_active['team'].map(lambda x, k=key: custom_fdr.get(x, {}).get(k))
        print(f"  Attack/defence FDR computed for {len(custom_fdr)} teams")

        # Team clean-sheet probabilities — ONE model, shared by the xCS page
        # and the projection engine. Previously the engine used its own linear
        # FDR ramp and the two disagreed.
        xcs_next = calculate_expected_clean_sheets(
            fixtures_data, teams_df, fixture_anchor_gw, num_gws=1,
            odds_lambdas=odds_lambdas, xg_ledger=xg_ledger, ratings=team_ratings)
        xcs_5 = calculate_expected_clean_sheets(
            fixtures_data, teams_df, fixture_anchor_gw, num_gws=5,
            odds_lambdas=odds_lambdas, xg_ledger=xg_ledger, ratings=team_ratings)
        df_active['cs_prob_next'] = df_active['team'].map(
            lambda t: (xcs_next.get(t, {}).get('avg_cs_prob') or 0) / 100.0 or np.nan)
        df_active['cs_prob_5'] = df_active['team'].map(
            lambda t: (xcs_5.get(t, {}).get('avg_cs_prob') or 0) / 100.0 or np.nan)
        # Against an average opponent — the neutral base the chip planner scales
        df_active['cs_prob_neutral'] = df_active['team'].map(
            lambda t: xcs_next.get(t, {}).get('cs_prob_neutral'))
        # Expected goals-conceded deduction (keepers/defenders), same model
        df_active['gc_pen_next'] = df_active['team'].map(lambda t: xcs_next.get(t, {}).get('gc_pen_avg'))
        df_active['gc_pen_5'] = df_active['team'].map(lambda t: xcs_5.get(t, {}).get('gc_pen_avg'))
        df_active['gc_pen_neutral'] = df_active['team'].map(
            lambda t: xcs_next.get(t, {}).get('gc_pen_neutral'))
        with DATA_LOCK:
            DATA['xcs_next'] = xcs_next
        print(f"  Clean-sheet probabilities computed for {len(xcs_next)} teams")

        # Fixture-specific goal environments (form + strengths + market)
        goal_env_next = calculate_goal_environment(
            fixtures_data, teams_df, fixture_anchor_gw, num_gws=1,
            odds_lambdas=odds_lambdas, xg_ledger=xg_ledger, ratings=team_ratings)
        goal_env_5 = calculate_goal_environment(
            fixtures_data, teams_df, fixture_anchor_gw, num_gws=5,
            odds_lambdas=odds_lambdas, xg_ledger=xg_ledger, ratings=team_ratings)
        df_active['att_env_next'] = df_active['team'].map(
            lambda t: goal_env_next.get(t, {}).get('att_env_next'))
        df_active['att_env_5'] = df_active['team'].map(
            lambda t: goal_env_5.get(t, {}).get('att_env_avg'))
        # Player-level fixture multipliers (opponent + venue only; the team's
        # own attacking level is already in each player's xG rate). The next
        # GW uses its fixtures' average so a double is priced as two matches.
        df_active['fix_mult_next'] = df_active['team'].map(
            lambda t: goal_env_next.get(t, {}).get('fix_mult_avg'))
        df_active['fix_mult_5'] = df_active['team'].map(
            lambda t: goal_env_5.get(t, {}).get('fix_mult_avg'))
        # Fixtures in the GW being planned: 0 = blank, 2 = double
        _cnt_next = Counter()
        for _f in fixtures_data:
            if _f.get('event') == next_gw_num:
                _cnt_next[_f['team_h']] += 1
                _cnt_next[_f['team_a']] += 1
        df_active['next_fixture_count'] = df_active['team'].map(_cnt_next).fillna(0)
        print(f"  Goal environments computed for {len(goal_env_next)} teams")

        total_managers = bootstrap_data['total_players']

        # Next fixture venue & FDR
        print(f"Computing next-fixture data for GW{next_gw_num}...")
        next_gw_fixtures = sorted(
            [f for f in fixtures_data if f.get('event') == next_gw_num],
            key=lambda f: f.get('kickoff_time') or ''
        )

        team_next_fixture = {}
        for f in next_gw_fixtures:
            home_name = teams_df[teams_df['id'] == f['team_h']]['name'].values[0] if f['team_h'] in teams_df[
                'id'].values else 'Unknown'
            away_name = teams_df[teams_df['id'] == f['team_a']]['name'].values[0] if f['team_a'] in teams_df[
                'id'].values else 'Unknown'
            if f['team_h'] not in team_next_fixture:
                team_next_fixture[f['team_h']] = {'opponent': away_name, 'venue': 'H', 'fdr': f.get('team_h_difficulty', 3)}
            if f['team_a'] not in team_next_fixture:
                team_next_fixture[f['team_a']] = {'opponent': home_name, 'venue': 'A', 'fdr': f.get('team_a_difficulty', 3)}

        df_active['next_opponent'] = df_active['team'].map(lambda x: team_next_fixture.get(x, {}).get('opponent', ''))
        df_active['next_venue'] = df_active['team'].map(lambda x: team_next_fixture.get(x, {}).get('venue', ''))
        df_active['next_fdr'] = df_active['team'].map(lambda x: team_next_fixture.get(x, {}).get('fdr', 3))

        # Initialise home/away + Phase-2 columns as NaN (Phase 2 will populate)
        for col in ['home_ppg', 'away_ppg', 'home_games', 'away_games', 'venue_ppg', 'ha_diff',
                    'start_rate', 'p60_rate', 'p_any_rate', 'recent_minutes_pct', 'top_eo']:
            df_active[col] = np.nan

        # Captain score (partial — venue_ppg/start_rate neutral until Phase 2)
        print("Computing initial captain scores...")
        df_active['captain_score'] = compute_captain_scores(df_active)

        # 8-GW fixture counts (for the wildcard-horizon projection)
        _gws8 = set(range(fixture_anchor_gw + 1, fixture_anchor_gw + 9))
        _c8 = Counter()
        for _f in fixtures_data:
            if _f.get('event') in _gws8:
                _c8[_f['team_h']] += 1
                _c8[_f['team_a']] += 1
        df_active['fixture_count_8'] = df_active['team'].map(_c8).fillna(0)

        # Availability week by week (FPL's flag now, its "expected back"
        # date or a recovery default later), and the fixtures each player
        # is expected to be available for over the 5- and 8-week horizons
        _wk = weekly_availability(df_active, bootstrap_data.get('events'), next_gw_num)
        for _c in _wk.columns:
            df_active[_c] = _wk[_c]
        _af5 = pd.Series(0.0, index=df_active.index)
        _af8 = pd.Series(0.0, index=df_active.index)
        for _k in range(1, AVAIL_WEEKS + 1):
            _g = next_gw_num + _k - 1
            _cg = Counter()
            for _f in fixtures_data:
                if _f.get('event') == _g:
                    _cg[_f['team_h']] += 1
                    _cg[_f['team_a']] += 1
            _wk_fx = df_active['team'].map(_cg).fillna(0) * df_active[f'avail_w{_k}']
            _af8 += _wk_fx
            if _k <= 5:
                _af5 += _wk_fx
        df_active['avail_fixtures_5'] = _af5
        df_active['avail_fixtures_8'] = _af8

        # Expected points projection (Phase-1 pass: season minutes share;
        # Phase 2 re-runs it with recent start data, priors and hit rates)
        print("Computing expected points projections...")
        gw_elapsed = current_gw['id'] if current_gw else 38
        with DATA_LOCK:
            _priors = DATA.get('last_season_priors', {})
        _xp_parts = {}
        (df_active['exp_mins_next'],
         df_active['proj_pts_next'],
         df_active['proj_pts_5'],
         df_active['proj_pts_8'],
         df_active['haul_pct'],
         df_active['xgi_lam_neutral']) = compute_expected_points(
            df_active, gw_elapsed, priors=_priors, components_out=_xp_parts)

        # Attach the projection decomposition for the Model Lab breakdown.
        # Only the next-GW pass is collected; the 5/8-GW horizons reuse the
        # same component model with averaged fixtures.
        for _k, _v in (_xp_parts or {}).items():
            df_active[_k] = _v

        # Captain points distribution, built off those parts. (The neutral
        # per-match base the chip planner uses — proj_neutral_gw and its
        # nb_* parts — came out of the same engine pass above.)
        try:
            _cd = compute_captain_distribution(df_active)
            for _c in _cd.columns:
                df_active[_c] = _cd[_c]
        except Exception as _e:
            print(f"  captain distribution unavailable ({_e})")

        # Transfer trend / price prediction
        print("Computing price change likelihood scores...")
        df_active['price_change_likelihood'] = df_active.apply(
            lambda r: estimate_price_change_likelihood(r, total_managers), axis=1
        )
        # FPL's official price-change tracker replaces the estimate when present
        _tracker = read_fpl_price_tracker(bootstrap_data.get('elements', []))
        if _tracker is not None:
            df_active = apply_price_tracker(df_active, _tracker)
            DATA['price_tracker_at'] = time.time()
            DATA['price_tracker_next'] = time.time() + PRICE_TRACKER_INTERVAL
            print(f"  FPL price tracker: {int(_tracker['price_status'].str.contains('rise').sum())} "
                  f"likely risers, {int(_tracker['price_status'].str.contains('drop').sum())} likely fallers")
            # One raw sample in the logs, so the undocumented field layout can be checked
            _sample = next((e for e in bootstrap_data.get('elements', [])
                            if e.get('price_change_projections')), None)
            if _sample:
                print(f"  Price tracker sample ({_sample.get('web_name')}): "
                      f"percent={_sample.get('price_change_percent')!r} "
                      f"projections={str(_sample.get('price_change_projections'))[:200]}")
        else:
            print("  FPL price tracker fields not in bootstrap — using the transfer-based estimate")


        # --- Daily snapshot + model bookkeeping ---
        # (Projections are logged at the end of Phase 2, once they're final.)
        try:
            save_daily_snapshot(df_active, next_gw_num)
            log_model_features(df_active, next_gw_num, _priors)
            if current_gw:
                log_actual_points(df_active, current_gw['id'])
        except Exception as e:
            print(f"  Snapshot store unavailable: {e}")

        # --- Ownership and price change since the last deadline ---------
        # Owners at the deadline come from players' FPL histories (kept from
        # the last full refresh); the rest use net transfers since then.
        try:
            with DATA_LOCK:
                _dl_owners = DATA.get('deadline_owners') or {}
            df_active = df_active.copy()          # one tidy block again after all the columns added above
            DATA_DELTA_BASIS = apply_deadline_deltas(df_active, _dl_owners, bootstrap_data,
                                                     total_managers)
        except Exception as e:
            print(f"  Deadline deltas unavailable: {e}")
            df_active['own_delta_dl'] = np.nan
            df_active['price_delta_dl'] = np.nan
            DATA_DELTA_BASIS = "this gameweek"
        with DATA_LOCK:
            DATA['delta_basis'] = DATA_DELTA_BASIS

        sorted_teams = sorted(df['team_name'].unique())

        with DATA_LOCK:
            DATA['bootstrap_data'] = bootstrap_data
            DATA['df'] = df
            DATA['df_active'] = df_active
            DATA['current_gw'] = current_gw
            DATA['next_gw'] = next_gw
            DATA['total_managers'] = total_managers
            DATA['fixtures_data'] = fixtures_data
            DATA['teams_df'] = teams_df
            DATA['fixture_difficulty'] = fixture_difficulty
            DATA['player_histories'] = {}
            DATA['sorted_teams'] = sorted_teams
            DATA['next_gw_num'] = next_gw_num
            DATA['fixture_anchor_gw'] = fixture_anchor_gw
            DATA['season_started'] = started
            DATA['season_label'] = SEASON['label']
            DATA['last_refresh'] = time.time()
            DATA['refreshing'] = False
            DATA['heavy_loaded'] = False

        print(f"  Phase 1 complete at {datetime.now().strftime('%H:%M:%S')} — server ready")
        print(f"{'=' * 60}\n")

    except Exception as e:
        print(f"ERROR during core data refresh: {e}")
        with DATA_LOCK:
            DATA['refreshing'] = False


def refresh_heavy_data():
    """
    Phase 2: Fetch individual player histories (~300 API calls).
    Populates consistency data, home/away splits, and recalculates captain scores.
    Runs in a background thread so the server stays responsive.
    """
    with DATA_LOCK:
        if DATA.get('refreshing'):
            return
        DATA['refreshing'] = True

    try:
        print(f"\n{'=' * 60}")
        print(f"  Phase 2: Player history refresh ({datetime.now().strftime('%H:%M:%S')})")
        print(f"{'=' * 60}")

        # Work with a copy of df_active
        with DATA_LOCK:
            df_active = DATA['df_active'].copy()
            fixtures_data = DATA['fixtures_data']
            total_managers = DATA['total_managers']
            started = DATA.get('season_started', True)

        # Pre-season there is no match history to fetch — every element-summary
        # call returns an empty history. Skip ~300 requests (and the memory
        # spike that comes with them) rather than burning them for nothing.
        if not started:
            print("  Season has not started — skipping player history fetch.")
            with DATA_LOCK:
                DATA['last_refresh'] = time.time()
                DATA['refreshing'] = False
                DATA['heavy_loaded'] = True
            save_cache()
            print(f"{'=' * 60}\n")
            return

        # Bonus consistency data
        print("Fetching player match history for bonus consistency analysis...")
        with DATA_LOCK:
            _cur = DATA.get('current_gw')
        _gwn = _cur['id'] if _cur else 0
        _mins_lo = adaptive_min_minutes(200, _gwn)
        _mins_hi = adaptive_min_minutes(450, _gwn)
        defcon_positions = SEASON['defcon_positions']
        consistency_players = df_active[
            (df_active['minutes'] >= _mins_lo) &
            (df_active['position'].isin(defcon_positions))
            ]['id'].tolist()

        print(f"  Fetching data for {len(consistency_players)} players...")
        consistency_thresholds = dict(zip(
            df_active.loc[df_active['id'].isin(consistency_players), 'id'],
            df_active.loc[df_active['id'].isin(consistency_players), 'position'].map(SEASON['thresholds'])
        ))
        # The captain / home-away analysis below needs full histories for the
        # top 100 outfielders by form. They're all in this pass, so keep
        # theirs instead of downloading them a second time.
        captain_candidates = df_active[
            (df_active['minutes'] >= _mins_hi) &
            (df_active['position'].isin(SEASON['outfield_positions']))
            ].nlargest(100, 'form')['id'].tolist()
        consistency_data, season_priors = calculate_bonus_consistency(
            consistency_players, consistency_thresholds, keep_history=captain_candidates)
        _kept_histories = {pid: v.pop('_history') for pid, v in consistency_data.items()
                           if v.get('_history')}
        print(f"  Retrieved data for {len(consistency_data)} players"
              + (f" (+ last-season priors for {len(season_priors)})" if PLAYER_LAST_SEASON_PRIOR
                 else " (last-season priors off)"))
        with DATA_LOCK:
            DATA['last_season_priors'] = season_priors if PLAYER_LAST_SEASON_PRIOR else {}

        df_active['qualifying_games'] = df_active['id'].map(
            lambda x: consistency_data.get(x, {}).get('qualifying_games'))
        df_active['bonus_games'] = df_active['id'].map(lambda x: consistency_data.get(x, {}).get('bonus_games'))
        df_active['hit_rate'] = df_active['id'].map(lambda x: consistency_data.get(x, {}).get('hit_rate'))
        for _c in ('starts_60', 'bonus_games_60', 'defcon_per_90_games', 'defcon_var'):
            df_active[_c] = df_active['id'].map(
                lambda x, _c=_c: consistency_data.get(x, {}).get(_c))
        df_active['avg_defcon_qualifying'] = df_active['id'].map(
            lambda x: consistency_data.get(x, {}).get('avg_defcon'))
        df_active['max_defcon_game'] = df_active['id'].map(lambda x: consistency_data.get(x, {}).get('max_defcon'))
        df_active['min_defcon_game'] = df_active['id'].map(lambda x: consistency_data.get(x, {}).get('min_defcon'))
        # Minutes security for everyone the DEFCON pass fetched
        _ms_all = {pid: v['minutes_sec'] for pid, v in consistency_data.items() if v.get('minutes_sec')}
        df_active['start_rate'] = df_active['id'].map(lambda x: _ms_all.get(x, {}).get('start_rate'))
        df_active['p60_rate'] = df_active['id'].map(lambda x: _ms_all.get(x, {}).get('p60_rate'))
        df_active['p_any_rate'] = df_active['id'].map(lambda x: _ms_all.get(x, {}).get('p_any_rate'))
        df_active['recent_minutes_pct'] = df_active['id'].map(
            lambda x: _ms_all.get(x, {}).get('recent_minutes_pct'))

        # Owners and price at the last deadline, from the histories just
        # fetched — plus the most-transferred players and the keepers the
        # pass above skips, so the transfer tables are exact. (Net transfers
        # alone miss Free Hit squads reverting: after 295k Free Hits in one
        # 2026/27 gameweek they were out by up to 1.6 points of ownership.)
        try:
            with DATA_LOCK:
                _boot = DATA.get('bootstrap_data') or {}
                _tm = DATA.get('total_managers')
            _cur_ev = next((e for e in _boot.get('events') or [] if e.get('is_current')), None)
            if _cur_ev:
                _gw_dl = int(_cur_ev['id'])
                _ro = {pid: v.get('round_owners') or {} for pid, v in consistency_data.items()}
                _movers = (df_active.assign(_abs=pd.to_numeric(df_active['net_transfers_gw'],
                                                               errors='coerce').abs())
                           .nlargest(120, '_abs')['id'].tolist())
                _keepers = df_active[(df_active['position'] == 'GKP') &
                                     (df_active['minutes'] >= _mins_lo)]['id'].tolist()
                _missing = list(dict.fromkeys(pid for pid in _movers + _keepers if pid not in _ro))
                if _missing:
                    for pid, hist in fetch_player_history_batch(_missing).items():
                        _ro[pid] = round_owner_counts(hist)
                deadline_owners = {int(pid): (_gw_dl,) + ro[_gw_dl]
                                   for pid, ro in _ro.items() if _gw_dl in ro}
                with DATA_LOCK:
                    DATA['deadline_owners'] = deadline_owners
                _basis = apply_deadline_deltas(df_active, deadline_owners, _boot, _tm)
                with DATA_LOCK:
                    DATA['delta_basis'] = _basis
                print(f"  Ownership since the GW{_gw_dl} deadline: exact for {len(deadline_owners)} "
                      f"players ({len(_missing)} extra histories fetched)")
        except Exception as e:
            print(f"  Deadline ownership unavailable ({e}) — using net transfers")

        # Commit consistency columns immediately — if any LATER Phase-2 step
        # fails (home/away, EO, projections), these results must survive
        # rather than being discarded with the local copy.
        with DATA_LOCK:
            DATA['df_active'] = df_active.copy()

        # Free consistency data to reclaim memory before next batch
        del consistency_data, consistency_thresholds, consistency_players
        gc.collect()

        # Home/Away splits
        print("Player histories for captain & home/away analysis...")
        player_histories = {pid: _kept_histories[pid] for pid in captain_candidates
                            if pid in _kept_histories}
        # Only download what the pass above didn't get (a failed fetch, or a
        # season where these positions don't all earn DefCon points)
        _missing_hist = [pid for pid in captain_candidates if pid not in player_histories]
        if _missing_hist:
            player_histories.update(fetch_player_history_batch(_missing_hist))
        del _kept_histories
        print(f"  {len(captain_candidates) - len(_missing_hist)} reused from the pass above, "
              f"{len(_missing_hist)} downloaded")

        # Schedule-adjusted 'true form' from the same histories
        with DATA_LOCK:
            _tdf = DATA.get('teams_df', pd.DataFrame())
        sched_form = calculate_schedule_adjusted_form(player_histories, _tdf)
        df_active['adj_xgi90'] = df_active['id'].map(
            lambda x: sched_form.get(x, {}).get('adj_xgi90'))
        df_active['raw_recent_xgi90'] = df_active['id'].map(
            lambda x: sched_form.get(x, {}).get('raw_xgi90'))
        df_active['sched_factor'] = df_active['id'].map(
            lambda x: sched_form.get(x, {}).get('sched_factor'))
        print(f"  Schedule-adjusted form computed for {len(sched_form)} players")
        print(f"  Retrieved history for {len(player_histories)} players")

        home_away_splits = calculate_home_away_splits(player_histories)

        df_active['home_ppg'] = df_active['id'].map(lambda x: home_away_splits.get(x, {}).get('home_ppg'))
        df_active['away_ppg'] = df_active['id'].map(lambda x: home_away_splits.get(x, {}).get('away_ppg'))
        df_active['home_games'] = df_active['id'].map(lambda x: home_away_splits.get(x, {}).get('home_games'))
        df_active['away_games'] = df_active['id'].map(lambda x: home_away_splits.get(x, {}).get('away_games'))
        df_active['venue_ppg'] = df_active.apply(
            lambda r: r['home_ppg'] if r['next_venue'] == 'H' else r['away_ppg'], axis=1
        )
        df_active['ha_diff'] = df_active['home_ppg'] - df_active['away_ppg']

        # Minutes security from the same histories — no extra API calls
        print(f"Computing minutes security (model {MINUTES_MODEL})...")
        minutes_sec = calculate_minutes_security(player_histories)
        # Same numbers as the DEFCON pass for these players; keep that
        # pass's values for everyone else
        df_active['start_rate'] = df_active['id'].map(
            lambda x: minutes_sec.get(x, {}).get('start_rate')).fillna(df_active['start_rate'])
        _p60 = {}
        for _pid, _sec in minutes_sec.items():
            _p60[_pid] = _sec.get('p60_rate')
        df_active['p60_rate'] = df_active['id'].map(_p60).fillna(df_active['p60_rate'])
        df_active['p_any_rate'] = df_active['id'].map(
            lambda x: minutes_sec.get(x, {}).get('p_any_rate')).fillna(df_active['p_any_rate'])
        df_active['recent_minutes_pct'] = df_active['id'].map(
            lambda x: minutes_sec.get(x, {}).get('recent_minutes_pct')).fillna(df_active['recent_minutes_pct'])

        # Incremental commit: home/away + minutes security now safe too
        with DATA_LOCK:
            DATA['df_active'] = df_active.copy()

        # Free intermediate data to reclaim memory
        del home_away_splits, captain_candidates, minutes_sec
        gc.collect()

        # Effective ownership among the overall-league leaders. Raw ownership
        # includes millions of dead teams; EO among top managers is what
        # actually separates a differential from a must-own.
        print("Sampling effective ownership from overall league leaders...")
        try:
            with DATA_LOCK:
                cur = DATA.get('current_gw')
            eo_gw = cur['id'] if cur else None
            if eo_gw:
                # Once per gameweek: reuse this gameweek's sample while it's fresh
                eo_cache = DATA.get('top_eo_cache') or {}
                if (eo_cache.get('gw') == eo_gw and eo_cache.get('eo')
                        and time.time() - eo_cache.get('at', 0) < EO_REFRESH_HOURS * 3600):
                    eo_map, n_ok = eo_cache['eo'], eo_cache['n']
                    print(f"  EO reused from GW{eo_gw}'s sample of {n_ok} top squads")
                else:
                    entry_ids = fetch_top_manager_entry_ids()
                    eo_map, n_ok = calculate_effective_ownership(entry_ids, eo_gw)
                    del entry_ids
                    # Keep the previous sample if this one fell well short of it
                    if (n_ok < 20 or (eo_cache.get('gw') == eo_gw and eo_cache.get('eo')
                                      and n_ok < 0.5 * eo_cache.get('n', 0))):
                        if eo_cache.get('gw') == eo_gw and eo_cache.get('eo'):
                            eo_map, n_ok = eo_cache['eo'], eo_cache['n']
                            print(f"  EO sample short — kept the earlier one ({n_ok} squads)")
                    else:
                        with DATA_LOCK:
                            DATA['top_eo_cache'] = {'gw': eo_gw, 'at': time.time(), 'eo': eo_map, 'n': n_ok}
                        print(f"  EO computed from {n_ok} top squads")
                if n_ok >= 20:
                    df_active['top_eo'] = df_active['id'].map(eo_map).fillna(0).round(1)
                    with DATA_LOCK:
                        DATA['top_eo_n'] = n_ok
                else:
                    print(f"  EO sample too small ({n_ok} squads) — skipped")
                del eo_map
            else:
                print("  No current GW yet — EO skipped until GW1 starts")
        except Exception as e:
            print(f"  EO sampling failed (non-fatal): {e}")
        gc.collect()

        # Recalculate captain score with venue PPG + start security in play
        print("Recalculating captain scores with home/away + minutes data...")
        df_active['captain_score'] = compute_captain_scores(df_active)

        # Re-run projections now start_rate, recent minutes and measured
        # DEFCON hit rates are in the frame (Phase 1 used fallbacks)
        print("Recalculating expected points with Phase-2 data...")
        with DATA_LOCK:
            cur_for_proj = DATA.get('current_gw')
            _priors = DATA.get('last_season_priors', {})
        gw_elapsed = cur_for_proj['id'] if cur_for_proj else 38
        _xp_parts = {}
        (df_active['exp_mins_next'],
         df_active['proj_pts_next'],
         df_active['proj_pts_5'],
         df_active['proj_pts_8'],
         df_active['haul_pct'],
         df_active['xgi_lam_neutral']) = compute_expected_points(
            df_active, gw_elapsed, priors=_priors, components_out=_xp_parts)

        # Attach the projection decomposition for the Model Lab breakdown.
        # Only the next-GW pass is collected; the 5/8-GW horizons reuse the
        # same component model with averaged fixtures.
        for _k, _v in (_xp_parts or {}).items():
            df_active[_k] = _v

        # Captain points distribution, built off those parts
        try:
            _cd = compute_captain_distribution(df_active)
            for _c in _cd.columns:
                df_active[_c] = _cd[_c]
        except Exception as _e:
            print(f"  captain distribution unavailable ({_e})")

        # Swap into global store
        with DATA_LOCK:
            DATA['df_active'] = df_active
            DATA['player_histories'] = player_histories
            DATA['last_refresh'] = time.time()
            DATA['refreshing'] = False
            DATA['heavy_loaded'] = True

        gc.collect()  # Free old df_active that was just replaced

        # Model vs FPL: save the final projections (the ones the pages show)
        # for the gameweek being planned, then rescore finished gameweeks
        try:
            with DATA_LOCK:
                _boot, _target = DATA.get('bootstrap_data'), DATA.get('next_gw_num')
            if _target:
                record_predictions(df_active, _boot, _target)
            refresh_model_scoreboard()
        except Exception as e:
            print(f"  Model vs FPL update failed (non-fatal): {e}")

        save_cache()

        print(f"  Phase 2 complete at {datetime.now().strftime('%H:%M:%S')}")
        print(
            f"  Next refresh after: {datetime.fromtimestamp(DATA['last_refresh'] + REFRESH_INTERVAL).strftime('%H:%M:%S')}")
        print(f"{'=' * 60}\n")

    except Exception as e:
        print(f"ERROR during heavy data refresh: {e}")
        with DATA_LOCK:
            DATA['refreshing'] = False


def refresh_all_data():
    """Full refresh: Phase 1 then Phase 2 sequentially (used by background timer)."""
    refresh_core_data()
    gc.collect()  # Free Phase 1 temporaries before heavy Phase 2
    refresh_heavy_data()
    release_memory('the refresh')


# The data refreshes on a background timer, so it's usually fresh before
# anyone opens the app (it used to wait for a visit to find it stale). It
# starts with a process's first request, not on import: Render runs gunicorn
# with --preload, which loads the app in a parent process that never serves a
# page, and a timer there did every refresh a second time, in its own memory.
REFRESH_CHECK_SECONDS = int(os.environ.get('FPL_REFRESH_CHECK_SECONDS', '300'))
_REFRESH_TIMER_PID = None


def _refresh_timer_loop():
    while True:
        time.sleep(REFRESH_CHECK_SECONDS)
        try:
            check_and_refresh()
            release_memory()
        except Exception as e:
            print(f"  Background refresh check failed (non-fatal): {e}")


def ensure_refresh_timer():
    global _REFRESH_TIMER_PID
    if _REFRESH_TIMER_PID == os.getpid():
        return
    _REFRESH_TIMER_PID = os.getpid()
    threading.Thread(target=_refresh_timer_loop, daemon=True, name='refresh-timer').start()


DEADLINE_RECHECK = float(os.environ.get('FPL_DEADLINE_RECHECK_MINUTES', '15')) * 60


def check_and_refresh():
    """Check if data is stale and refresh in background if needed."""
    ensure_refresh_timer()
    check_shots_sync()   # independent cadence; no-op unless due
    if (DATA.get('df_active') is not None and not DATA.get('price_tracker_running')
            and not DATA.get('refreshing') and time.time() >= DATA.get('price_tracker_next', 0)):
        with DATA_LOCK:
            DATA['price_tracker_next'] = time.time() + PRICE_TRACKER_INTERVAL   # debounce
        threading.Thread(target=refresh_price_tracker, daemon=True).start()
    if not DATA.get('refreshing') and model_scoreboard_due():
        threading.Thread(target=_run_model_scoreboard_check, daemon=True).start()
    age = time.time() - DATA.get('last_refresh', 0)
    # Once a deadline passes, FPL publishes everyone's new team within the
    # hour: look for it every DEADLINE_RECHECK until the gameweek moves on,
    # rather than showing last week's squad for up to a full interval.
    if age > DEADLINE_RECHECK and _deadline_passed(DATA.get('next_gw')) and not DATA.get('refreshing', False):
        print("Deadline passed. Refreshing for the new gameweek...")
        threading.Thread(target=refresh_all_data, daemon=True).start()
        return
    if age > REFRESH_INTERVAL and not DATA.get('refreshing', False):
        print(f"Data is {age / 3600:.1f}h old. Triggering background refresh...")
        thread = threading.Thread(target=refresh_all_data, daemon=True)
        thread.start()


def get_data():
    """Get current data, triggering refresh if stale. Returns DATA dict."""
    check_and_refresh()
    return DATA


# --- Initial data load ---
# Try cache first for instant startup. If no cache, load EVERYTHING
# synchronously so every tab has data before the server accepts requests.
# The refresh timer then keeps it to the 3-hour cycle.
cache_hit = load_cache()
if not cache_hit:
    print("  No cache — running full synchronous data load...")
    refresh_all_data()  # Phase 1 + Phase 2, blocks until complete
elif DATA.get('bootstrap_data'):
    # Saved projections live in GitHub (when set up): read them back so the
    # Model vs FPL scoreboard is complete (a full load has just done this)
    try:
        refresh_model_scoreboard()
    except Exception as e:
        print(f"  Model vs FPL scoreboard unavailable (non-fatal): {e}")
gc.collect()
gc.freeze()              # what's loaded now stays shared between gunicorn's processes

# Convenience references for layout building (used once at startup)
df = DATA['df']
df_active = DATA['df_active']
current_gw = DATA['current_gw']
next_gw = DATA['next_gw']
total_managers = DATA['total_managers']
sorted_teams = DATA['sorted_teams']
next_gw_num = DATA['next_gw_num']
player_histories = DATA['player_histories']

# Chip name mapping (used by home tab callback)
_GW_BOOT = DATA['current_gw']['id'] if DATA.get('current_gw') else 0
DEF_MINS_HI = adaptive_min_minutes(450, _GW_BOOT)
DEF_MINS_LO = adaptive_min_minutes(200, _GW_BOOT)
DEF_MIN_GAMES = max(1, min(5, _GW_BOOT)) if _GW_BOOT else 5

chip_name_map = {
    'bboost': 'Bench Boost',
    '3xc': 'Triple Captain',
    'wildcard': 'Wildcard',
    'freehit': 'Free Hit',
}

# =============================================================================
# DASH APPLICATION
# =============================================================================

app = Dash(__name__, meta_tags=[
    {"name": "viewport", "content": "width=device-width, initial-scale=1.0, maximum-scale=1.0, viewport-fit=cover"}
])
server = app.server
server.before_request(ensure_refresh_timer)   # from the first request on, refreshes every 3 hours by itself

# Responsive CSS for mobile devices
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>FPL Room</title>
        {%favicon%}
        <!-- Home-screen app: icon, name and full-screen mode (files in /assets) -->
        <link rel="apple-touch-icon" href="/assets/apple-touch-icon.png">
        <link rel="manifest" href="/assets/manifest.webmanifest">
        <meta name="apple-mobile-web-app-title" content="FPL Room">
        <meta name="application-name" content="FPL Room">
        <meta name="apple-mobile-web-app-capable" content="yes">
        <meta name="mobile-web-app-capable" content="yes">
        <meta name="apple-mobile-web-app-status-bar-style" content="black">
        <meta name="theme-color" content="#37003c">
        {%css%}
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@75..100,400..900&display=swap" rel="stylesheet">
        <style>
            /* ================================================================
               DESIGN TOKENS
            ================================================================ */
            :root {
                --brand: #37003c;
                --green: #00ff87;
                --green-ink: #00813f;
                --cyan: #04f5ff;
                --accent: #e90052;
                --bg: #ffffff;
                --surface: #ffffff;
                --surface-2: #f6f1f8;
                --border: #e0d6e4;
                --border-strong: #d8cfdd;
                --text: #37003c;
                --muted: #6b5c70;
                --focus: 0 0 0 3px rgba(55, 0, 60, 0.14);
                --shadow: none;
                --shadow-lg: 0 12px 32px rgba(55, 0, 60, 0.14);
                --hdr-h: 64px;
                --rail-w: 92px;
                --tabbar-h: 62px;
                --ico-home: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M3 10.5 12 3l9 7.5'/><path d='M5 9v11a1 1 0 0 0 1 1h4v-6h4v6h4a1 1 0 0 0 1-1V9'/></svg>");
                --ico-team: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M9 3 4 5.5 2 10l3.5 1.5V21h13v-9.5L22 10l-2-4.5L15 3c0 1.7-1.3 3-3 3S9 4.7 9 3z'/></svg>");
                --ico-players: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><circle cx='9' cy='8' r='3.5'/><path d='M2.5 20c0-3.6 2.9-6 6.5-6s6.5 2.4 6.5 6'/><path d='M16 4.6a3.5 3.5 0 0 1 0 6.8'/><path d='M18 14.3c2 .8 3.5 2.8 3.5 5.7'/></svg>");
                --ico-fixtures: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><rect x='3' y='4.5' width='18' height='16.5' rx='2.5'/><path d='M3 9.5h18M8 2.5v4M16 2.5v4'/></svg>");
                --ico-stats: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M3 21h18'/><rect x='5' y='11' width='3' height='7' rx='1'/><rect x='10.5' y='5' width='3' height='13' rx='1'/><rect x='16' y='14' width='3' height='4' rx='1'/></svg>");
            }

            * { box-sizing: border-box; }
            html, body { margin: 0; background: var(--bg); }
            body {
                font-family: 'Archivo', Arial, sans-serif; color: var(--text);
                -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
            }
            button, input, select, textarea { font-family: inherit; }
            ::selection { background: rgba(0, 255, 135, 0.35); }
            button, .sec-btn, .tab { touch-action: manipulation; -webkit-tap-highlight-color: transparent; }

            /* ================================================================
               HEADER
            ================================================================ */
            .hdr {
                background: var(--brand); position: sticky; top: 0; z-index: 1000;
                height: var(--hdr-h); display: flex; align-items: center;
            }
            .hdr-row {
                display: flex; align-items: center; justify-content: space-between;
                gap: 12px; width: 100%; padding: 0 20px;
            }
            .hdr-left { display: flex; align-items: center; gap: 12px; min-width: 0; flex: 1 1 auto; }
            .hdr-logo { height: 40px; width: 40px; border-radius: 6px; object-fit: contain; flex: 0 0 auto; }
            .hdr-name { display: flex; flex-direction: column; min-width: 0; line-height: 1.15; }
            .hdr-title {
                color: #ffffff; font-weight: 700; font-size: 18px; letter-spacing: -0.01em;
                white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
            }
            .hdr-sub {
                color: var(--green); font-size: 13px; font-weight: 700; margin-top: 3px;
            }
            .hdr-short { display: none; }
            .hdr-status { display: flex; align-items: center; gap: 6px; flex: 0 0 auto; }
            .hdr-texts {
                display: flex; align-items: center; gap: 8px; padding: 7px 14px;
                border-radius: 5px; background: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(255, 255, 255, 0.12); white-space: nowrap;
            }
            .hdr-dot {
                width: 8px; height: 8px; border-radius: 50%; background: var(--green);
                box-shadow: 0 0 0 3px rgba(0, 255, 135, 0.22); flex: 0 0 auto;
            }
            .hdr-gw { color: #ffffff; font-weight: 600; font-size: 13px; }
            .hdr-sep { color: rgba(255, 255, 255, 0.4); font-size: 13px; }
            .hdr-updated { color: rgba(255, 255, 255, 0.72); font-size: 13px; }
            .fpl-stripe { height: 3px; background: linear-gradient(90deg, var(--green), var(--cyan)); }

            /* Refresh button: only when opened from the home screen, where
               iOS gives you no reload button and no pull-to-refresh. */
            #app-refresh-btn {
                display: none; background: none; border: none; color: #ffffff;
                font-size: 22px; line-height: 1; min-width: 44px; min-height: 44px; cursor: pointer;
            }
            @media (display-mode: standalone) {
                #app-refresh-btn { display: inline-flex; align-items: center; justify-content: center; }
            }
            html.ios-standalone #app-refresh-btn {
                display: inline-flex; align-items: center; justify-content: center;
            }

            /* ================================================================
               SHELL: section rail + scrolling content
            ================================================================ */
            #app-body {
                display: flex; position: relative; overflow: hidden;
                height: calc(100vh - var(--hdr-h) - 3px);
                height: calc(100dvh - var(--hdr-h) - 3px);
            }
            #sidebar {
                width: var(--rail-w); flex: 0 0 var(--rail-w); height: 100%;
                background: var(--surface); border-right: 1px solid var(--border);
                display: flex; flex-direction: column; align-items: stretch; gap: 4px;
                padding: 16px 8px; overflow-y: auto; z-index: 500;
            }
            .sec-btn {
                display: flex; flex-direction: column; align-items: center; justify-content: center;
                gap: 6px; width: 100%; min-height: 66px; padding: 8px 2px; border: 0;
                border-radius: 6px; background: transparent; color: var(--muted);
                font-size: 13px; font-weight: 600; cursor: pointer;
                transition: background 0.15s, color 0.15s;
            }
            @media (hover: hover) {
                .sec-btn:hover { background: var(--surface-2); color: var(--brand); }
                .tab:hover { color: var(--brand); background: rgba(55, 0, 60, 0.04); }
            }
            .sec-btn:focus-visible, .tab:focus-visible { outline: none; box-shadow: var(--focus); }
            .sec-ico {
                width: 52px; height: 32px; border-radius: 5px; display: flex;
                align-items: center; justify-content: center; transition: background 0.15s;
            }
            .sec-ico::before {
                content: ''; width: 22px; height: 22px; background: currentColor;
                -webkit-mask: var(--ico) center / contain no-repeat; mask: var(--ico) center / contain no-repeat;
            }
            .ico-home { --ico: var(--ico-home); }
            .ico-team { --ico: var(--ico-team); }
            .ico-players { --ico: var(--ico-players); }
            .ico-fixtures { --ico: var(--ico-fixtures); }
            .ico-stats { --ico: var(--ico-stats); }
            .sec-btn.active { color: var(--brand); font-weight: 700; }
            .sec-btn.active .sec-ico { background: var(--green); }

            .main-col {
                flex: 1 1 auto; min-width: 0; height: 100%;
                display: flex; flex-direction: column;
            }
            #content-area {
                flex: 1 1 auto; min-width: 0; min-height: 0; overflow-y: auto;
                padding: 24px 28px 48px; background: var(--bg);
            }
            #content-area > div[id^="page-"], #stale-stats-banner {
                max-width: 1400px; margin-left: auto; margin-right: auto;
            }

            /* Footer link: small text, but a comfortable tap target */
            #app-footer { text-align: center; font-size: 13px; color: var(--muted); padding: 20px 0 0; }
            #app-footer a { display: inline-block; padding: 10px 6px; font-weight: 600; }

            /* Page tabs: a fixed row above the scrolling content. It scrolls
               sideways only: overflow-y hidden, and nothing pokes out below. */
            .page-tabs {
                flex: 0 0 auto; z-index: 400; padding: 10px 28px 0;
                background: var(--bg); border-bottom: 1px solid var(--border);
            }
            .tab-group {
                gap: 2px; overflow-x: auto; overflow-y: hidden; overscroll-behavior-x: contain;
                scrollbar-width: none; -webkit-overflow-scrolling: touch;
                max-width: 1400px; margin: 0 auto;
            }
            .tab-group::-webkit-scrollbar { display: none; }
            .tab {
                flex: 0 0 auto; border: 0; background: transparent; padding: 10px 14px 9px;
                font-size: 14.5px; font-weight: 600; color: var(--muted);
                cursor: pointer; white-space: nowrap; border-bottom: 3px solid transparent;
                border-radius: 8px 8px 0 0; transition: color 0.15s, border-color 0.15s, background 0.15s;
            }
            .tab.active { color: var(--brand); font-weight: 700; border-bottom-color: var(--brand); }

            /* Page heading: the first card on each page */
            .page-intro { padding: 4px 0 0; margin-bottom: 24px; }
            .page-intro > h3:first-child {
                font-size: 30px !important; font-weight: 800; letter-spacing: -0.025em;
                line-height: 1.12; margin: 0 0 10px !important; color: var(--brand);
            }
            .page-intro p, .page-intro li {
                color: var(--muted) !important; font-size: 15.5px !important; line-height: 1.55;
                max-width: 900px;
            }
            .page-intro strong { color: var(--text); }

            /* ================================================================
               CONTENT
            ================================================================ */
            #content-area h2 { font-size: 22px; font-weight: 800; letter-spacing: -0.015em; }
            #content-area h3 { font-weight: 700; letter-spacing: -0.01em; }
            #content-area p { line-height: 1.55; }
            /* No stray gap above a heading that opens a card or block */
            #content-area h2:first-child, #content-area h3:first-child,
            #content-area h4:first-child { margin-top: 0; }
            #content-area a { color: var(--accent); }

            /* Primary buttons (all set inline in the app's purple) */
            #content-area button[style*="background-color: rgb(55, 0, 60)"] {
                border-radius: 6px !important; font-weight: 700 !important;
                box-shadow: 0 1px 2px rgba(55, 0, 60, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.08);
                transition: filter 0.15s, transform 0.05s;
            }
            #content-area button[style*="background-color: rgb(55, 0, 60)"]:hover { filter: brightness(1.3); }
            #content-area button[style*="background-color: rgb(55, 0, 60)"]:active { transform: translateY(1px); }

            /* Text inputs */
            #content-area input[type="number"], #content-area input[type="text"],
            #content-area input[type="search"] {
                border: 1px solid var(--border-strong) !important; border-radius: 6px !important;
                background: #ffffff; color: var(--text); outline: none;
                transition: border-color 0.15s, box-shadow 0.15s;
            }
            #content-area input[type="number"]:focus, #content-area input[type="text"]:focus,
            #content-area input[type="search"]:focus {
                border-color: var(--brand) !important; box-shadow: var(--focus);
            }
            input[type="checkbox"], input[type="radio"] { accent-color: var(--brand); }

            /* Dropdowns */
            .Select-control {
                border: 1px solid var(--border-strong) !important; border-radius: 6px !important;
                box-shadow: none !important; transition: border-color 0.15s, box-shadow 0.15s;
            }
            .Select-control:hover { border-color: #b9adc0 !important; }
            .is-focused > .Select-control, .is-open > .Select-control {
                border-color: var(--brand) !important; box-shadow: var(--focus) !important;
            }
            .Select-menu-outer {
                border: 1px solid var(--border) !important; border-radius: 6px !important;
                box-shadow: var(--shadow-lg) !important; margin-top: 6px !important;
                overflow: hidden; z-index: 600 !important;
            }
            .Select-option { padding: 10px 12px !important; color: var(--text) !important; }
            .Select-option.is-focused { background: #f6f0f8 !important; }
            .Select-option.is-selected { background: #efe4f2 !important; font-weight: 600; }
            .Select--multi .Select-value {
                background: #f3ecf5 !important; border: 1px solid #e3d6e8 !important;
                color: var(--brand) !important; border-radius: 5px !important;
            }
            .Select--multi .Select-value-icon { border-right: 1px solid #e3d6e8 !important; }
            .Select-arrow { border-top-color: var(--muted) !important; }

            /* Sliders */
            .rc-slider-track { background-color: var(--brand) !important; }
            .rc-slider-handle { border-color: var(--brand) !important; }
            .rc-slider-handle:focus, .rc-slider-handle:active { box-shadow: var(--focus) !important; }
            .rc-slider-dot-active { border-color: var(--brand) !important; }
            .rc-slider-tooltip-inner { background-color: var(--brand) !important; border-radius: 5px !important; }

            /* Tables */
            .dash-spreadsheet-container {
                overflow-x: auto !important; -webkit-overflow-scrolling: touch;
                border: 1px solid var(--border); border-radius: 6px; background: #ffffff;
            }
            .dash-spreadsheet-container .dash-spreadsheet-inner th,
            .dash-spreadsheet-container .dash-spreadsheet-inner td {
                border-left: 0 !important; border-right: 0 !important; border-top: 0 !important;
                border-bottom: 1px solid #f1ecf3 !important;
            }
            .dash-spreadsheet-container .dash-spreadsheet-inner th {
                border-bottom: 1px solid var(--border) !important;
            }
            .dash-spreadsheet-container .dash-spreadsheet-inner tr:last-of-type td { border-bottom: 0 !important; }
            .dash-spreadsheet-container .dash-spreadsheet-inner tr:hover td {
                box-shadow: inset 0 0 0 9999px rgba(55, 0, 60, 0.035);
            }
            .dash-spreadsheet-container .dash-spreadsheet-inner td.focused,
            .dash-spreadsheet-container .dash-spreadsheet-inner td.cell--selected {
                background-color: rgba(4, 245, 255, 0.10) !important;
            }
            .dash-spreadsheet-container .dash-filter input {
                border: 0 !important; box-shadow: none !important; border-radius: 0 !important;
                font-size: 13px !important;
            }
            .dash-spreadsheet-container .column-header--sort { color: #b9adc0 !important; }
            .previous-next-container { padding: 10px 4px 0; }
            .previous-next-container button {
                border: 1px solid var(--border) !important; background: #ffffff !important;
                border-radius: 5px !important; min-width: 34px; min-height: 30px; cursor: pointer;
            }
            .previous-next-container .page-number { font-weight: 600; color: var(--muted); }

            /* Collapsible sections */
            #content-area summary { cursor: pointer; }

            /* Horizontal scroll for wide fixture grids, all screen sizes */
            .chart-scroll { overflow-x: auto !important; -webkit-overflow-scrolling: touch; }

            /* Squad builder result rows: name/club left, price/score right */
            .sq-pos-card { flex: 1 1 300px; min-width: 0; }
            .sq-row { display: flex; justify-content: space-between; align-items: center;
                      gap: 12px; padding: 10px 0; border-bottom: 1px solid #f0f0f0; }
            .sq-row:last-child { border-bottom: none; }
            .sq-row-left { min-width: 0; flex: 1 1 auto; }
            .sq-row-left .sq-name { overflow-wrap: anywhere; }
            .sq-row-right { text-align: right; flex: 0 0 auto; }
            /* Lineup Advisor bullets: the darker green that stays visible on white */
            .lineup-list li::marker { color: #00813f; font-size: 1.15em; }

            /* Player headshots — keep the box stable while fallbacks resolve */
            .player-photo { object-fit: cover; background: #efeaf3; border-radius: 5px; }

            /* ================================================================
               HOME
            ================================================================ */
            .home-hero {
                position: relative; overflow: hidden; border-radius: 6px; color: #ffffff;
                padding: 28px 28px 26px; margin: 4px 0 20px;
                background: radial-gradient(120% 140% at 100% 0%, rgba(4, 245, 255, 0.28) 0%, rgba(4, 245, 255, 0) 45%),
                            radial-gradient(90% 120% at 0% 100%, rgba(0, 255, 135, 0.22) 0%, rgba(0, 255, 135, 0) 50%),
                            linear-gradient(135deg, #37003c 0%, #4f0a57 100%);
                box-shadow: 0 10px 30px rgba(55, 0, 60, 0.18);
            }
            .home-hero-top { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 20px; align-items: flex-end; }
            .home-eyebrow {
                font-size: 13px; font-weight: 700;
                color: var(--green); margin: 0 0 8px;
            }
            .home-hero h1 { font-size: 34px; line-height: 1.1; letter-spacing: -0.025em; margin: 0; font-weight: 800; }
            .home-hero-sub { color: rgba(255, 255, 255, 0.78); font-size: 15px; margin: 8px 0 0; }
            .home-countdown {
                background: rgba(255, 255, 255, 0.10); border: 1px solid rgba(255, 255, 255, 0.16);
                border-radius: 6px; padding: 12px 16px; text-align: right; min-width: 170px;
            }
            .home-countdown-num { font-size: 26px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; }
            .home-countdown-lbl { font-size: 13px; color: rgba(255, 255, 255, 0.72); }
            .home-actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 22px; }
            .home-action {
                border: 0; border-radius: 5px; padding: 10px 16px; font-size: 14px; font-weight: 700;
                cursor: pointer; background: rgba(255, 255, 255, 0.12); color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 0.18); transition: background 0.15s;
            }
            .home-action:hover { background: rgba(255, 255, 255, 0.2); }
            .home-action.primary { background: var(--green); color: var(--brand); border-color: var(--green); }
            .home-action.primary:hover { filter: brightness(1.05); }

            .tile-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 28px; }
            .tile {
                background: var(--surface); border: 1px solid var(--border); border-radius: 6px;
                padding: 16px 18px; box-shadow: var(--shadow); min-width: 0;
            }
            .tile-label {
                font-size: 13px; font-weight: 700;
                color: var(--muted); margin: 0 0 6px;
            }
            .tile-value { font-size: 28px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.15; color: var(--brand); }
            .tile-sub { font-size: 13.5px; color: var(--muted); margin-top: 4px; }

            .section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; margin: 8px 0 12px; }
            .section-head h2 { margin: 0; font-size: 20px !important; }
            .section-head p { margin: 2px 0 0; color: var(--muted); font-size: 14px; }
            .link-btn {
                border: 0; background: none; padding: 0; color: var(--accent); font-weight: 700;
                font-size: 13.5px; cursor: pointer; white-space: nowrap;
            }
            .link-btn:hover { text-decoration: underline; }

            .model-strip {
                display: grid; grid-template-columns: 1.3fr repeat(3, minmax(0, 1fr)); gap: 0;
                background: var(--surface); border: 1px solid var(--border); border-radius: 6px;
                box-shadow: var(--shadow); margin-bottom: 28px; overflow: hidden;
            }
            .model-strip > div { padding: 16px 18px; border-left: 1px solid var(--border); min-width: 0; }
            .model-strip > div:first-child { border-left: 0; }
            .model-verdict { font-size: 15px; font-weight: 600; color: var(--text); line-height: 1.45; }
            .model-pair { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
            .model-pair .win { color: var(--green-ink); }
            .model-pair b { font-size: 22px; font-weight: 800; letter-spacing: -0.02em; }
            .model-pair span { color: var(--muted); font-size: 13px; }

            .people-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-bottom: 28px; }
            .person {
                display: flex; gap: 14px; align-items: center; background: var(--surface);
                border: 1px solid var(--border); border-radius: 6px; padding: 14px 16px;
                box-shadow: var(--shadow); min-width: 0;
            }
            .person img { width: 54px; height: 68px; flex: 0 0 auto; }
            .person-body { min-width: 0; flex: 1 1 auto; }
            .person-tag {
                display: inline-block; font-size: 13px; font-weight: 700; color: var(--brand); background: rgba(0, 255, 135, 0.22);
                padding: 3px 8px; border-radius: 5px; margin-bottom: 6px;
            }
            .person-name { font-size: 17px; font-weight: 800; color: var(--brand); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
            .person-meta { font-size: 13px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
            .person-stat { font-size: 13px; color: var(--muted); margin-top: 4px; }
            .person-stat b { color: var(--brand); font-size: 15px; }
            .person-foot { display: flex; align-items: baseline; justify-content: space-between; gap: 10px; }
            .person.linked { position: relative; cursor: pointer; transition: border-color .15s ease; }
            .person.linked:hover { border-color: var(--brand); }
            .person-link { flex: 0 0 auto; }
            .person-link::after { content: ''; position: absolute; inset: 0; border-radius: inherit; }

            .chip-row { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 28px; }
            .chip-tile { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 14px 16px; box-shadow: var(--shadow); }
            .chip-name { font-weight: 700; font-size: 14px; color: var(--brand); }
            .chip-num { font-size: 22px; font-weight: 800; color: var(--brand); margin-top: 2px; }
            .chip-sub { font-size: 13px; color: var(--muted); }
            .chip-bar { height: 6px; border-radius: 5px; background: #f0eaf3; margin-top: 10px; overflow: hidden; }
            .chip-bar > div { height: 100%; border-radius: 5px; background: linear-gradient(90deg, var(--green), var(--cyan)); }

            /* ================================================================
               MODEL LAB
            ================================================================ */
            .lab-verdict {
                background: var(--surface); border: 1px solid var(--border);
                border-radius: 6px; box-shadow: var(--shadow); padding: 18px 22px; margin-bottom: 16px;
            }
            .lab-verdict h2 { margin: 2px 0 6px; font-size: 24px !important; }
            .lab-verdict-text { margin: 0; color: var(--muted); font-size: 15px; max-width: 900px; }
            .lab-verdict .lab-note { margin-top: 10px; }
            .vs-row { display: flex; gap: 8px; margin: 8px 0; }
            .vs-side { flex: 1 1 0; min-width: 0; border-radius: 6px; padding: 8px 10px; background: var(--surface-2); }
            .vs-side.win { background: #e6fff2; }
            .vs-who { font-size: 13px; font-weight: 700; color: var(--muted); }
            .vs-num { font-size: 24px; font-weight: 800; letter-spacing: -0.02em; color: var(--brand); line-height: 1.2; }
            .vs-side.win .vs-num { color: var(--green-ink); }
            .lab-card-head {
                display: flex; justify-content: space-between; align-items: flex-start;
                gap: 12px; flex-wrap: wrap; margin-bottom: 12px;
            }
            .lab-card-head h3 { margin: 0 0 4px; }
            .lab-card-head p { margin: 0; color: var(--muted); font-size: 14px; }
            .lab-gw-pick { width: 180px; }
            .lab-controls { display: flex; gap: 16px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }
            .lab-search { width: 220px; height: 38px; padding: 0 12px; font-size: 14px; }
            .lab-note { color: var(--muted); font-size: 13px; margin: 4px 0 0; }
            .lab-warn { background: #fff8e1; color: #7a5600; border-radius: 6px; padding: 8px 12px; font-size: 13px; margin-bottom: 8px; }
            .lab-empty {
                background: var(--surface); border: 1px dashed var(--border-strong); border-radius: 6px;
                padding: 30px 24px; text-align: center; margin-bottom: 14px;
            }
            .lab-empty-title { font-size: 21px; font-weight: 800; color: var(--brand); margin: 4px 0 8px; letter-spacing: -0.01em; }
            .lab-empty-text { color: var(--muted); max-width: 640px; margin: 0 auto; }
            /* Segmented control (radio buttons shown as a two-way switch) */
            .seg { display: inline-flex; background: #f1ecf4; border-radius: 6px; padding: 4px; gap: 4px; max-width: 100%; }
            .seg label {
                display: inline-flex !important; align-items: center; gap: 6px; padding: 8px 14px; border-radius: 5px;
                font-weight: 600; font-size: 14px; color: var(--muted); cursor: pointer; white-space: nowrap;
            }
            @supports selector(:has(*)) {
                .seg label input { position: absolute; opacity: 0; pointer-events: none; }
                .seg label:has(input:checked) { background: #ffffff; color: var(--brand); box-shadow: 0 1px 3px rgba(55, 0, 60, 0.14); }
                .seg label:has(input:focus-visible) { box-shadow: var(--focus); }
            }
            /* Transfer planner */
            .tp-controls { display: flex; flex-wrap: wrap; gap: 14px 18px; align-items: flex-end; margin-bottom: 4px; }
            .tp-field { flex: 1 1 160px; min-width: 0; }
            .tp-field.tp-wide { flex: 2 1 260px; }
            .tp-field.tp-narrow { flex: 0 1 140px; }
            .tp-field.tp-auto { flex: 0 0 auto; }
            .tp-field.tp-id { flex: 0 1 190px; }          /* team and league IDs: short on a wide screen */
            .tp-verdict { border-radius: 6px; padding: 14px 18px; margin: 14px 0 12px; }
            .tp-verdict.good { background: #e6fff2; color: var(--green-ink); }
            .tp-verdict.meh { background: #fff8e1; color: #7a5600; }
            .tp-verdict.bad { background: #fde8ef; color: var(--danger-ink, #c4003f); }
            .tp-verdict-title { font-size: 19px; font-weight: 800; letter-spacing: -0.01em; }
            .tp-verdict-sub { font-size: 14px; margin-top: 3px; color: var(--text); opacity: 0.85; }
            .tp-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 12px; }
            .tp-side { border: 1px solid var(--border); border-radius: 6px; padding: 12px 14px; min-width: 0; }
            .tp-side .tag { font-size: 13px; font-weight: 800; }
            .tp-side.out .tag { color: var(--accent); }
            .tp-side.in .tag { color: var(--green-ink); }
            .tp-side .nm { font-size: 18px; font-weight: 800; color: var(--brand); margin: 2px 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
            .tp-side .meta { font-size: 13px; color: var(--muted); }
            .tp-side .big { font-size: 24px; font-weight: 800; color: var(--brand); margin-top: 6px; }
            .tp-side .big span { font-size: 13px; font-weight: 600; color: var(--muted); }
            .tp-flag { font-size: 13px; margin-top: 6px; padding: 4px 8px; border-radius: 5px; background: #fff8e1; color: #7a5600; display: inline-block; }
            .tp-weeks { width: 100%; border-collapse: collapse; font-size: 14px; }
            .tp-weeks th { text-align: left; font-size: 13px; color: var(--muted); padding: 8px 6px; border-bottom: 1px solid var(--border); }
            .tp-weeks td { padding: 9px 6px; border-bottom: 1px solid #f1ecf3; vertical-align: top; }
            .tp-weeks td.num { font-weight: 700; white-space: nowrap; }
            .tp-weeks td.win { background: #e6fff2; color: var(--green-ink); }
            .mr-table td.gap { font-weight: 600; white-space: normal; min-width: 150px; }
            .mr-table td:first-child { white-space: nowrap; }
            .mr-table td.gap.behind { color: #c0264f; }
            .mr-table td.gap.ahead { color: var(--green-ink); }
            .mr-table tr.me td { background: #e6fff2; font-weight: 700; }
            .mr-table tr.mine td { background: #f6f1f8; }
            .mr-table tr.below td { color: var(--muted); }
            .mt-wrap { margin: 2px 0 18px; }
            .mt-head { display: flex; justify-content: space-between; align-items: baseline; gap: 10px;
                       flex-wrap: wrap; font-size: 15px; margin-bottom: 6px; }
            .mt-next-l { color: var(--muted); }
            .mt-next-gap { color: var(--accent); font-weight: 700; }
            .mt-track { position: relative; height: 112px; margin: 0 4px; }
            .mt-line, .mt-fill { position: absolute; left: 0; top: 47px; height: 4px; border-radius: 2px; }
            .mt-line { right: 0; background: var(--border); }
            .mt-fill { background: var(--brand); }
            .mt-mark { position: absolute; top: 14px; transform: translateX(-50%); display: flex;
                       flex-direction: column; align-items: center; width: 56px; }
            .mt-lab { font-size: 13px; font-weight: 700; color: var(--muted); line-height: 18px; }
            .mt-tick { width: 3px; height: 18px; border-radius: 2px; background: #b3a9bc; margin: 6px 0; }
            .mt-pts { font-size: 13px; color: var(--muted); }
            .mt-mark.next .mt-lab { color: var(--brand); font-size: 14px; }
            .mt-mark.next .mt-tick { background: var(--brand); }
            .mt-mark.quiet .mt-lab, .mt-mark.quiet .mt-pts { visibility: hidden; }
            @media (max-width: 700px) { .mt-mark.quiet-sm .mt-lab, .mt-mark.quiet-sm .mt-pts { visibility: hidden; } }
            .mt-me { position: absolute; top: 40px; transform: translateX(-50%); display: flex;
                     flex-direction: column; align-items: center; z-index: 2; }
            .mt-dot { width: 18px; height: 18px; border-radius: 50%; background: var(--brand);
                      border: 3px solid #fff; box-shadow: 0 0 0 1px var(--brand); }
            .mt-you { margin-top: 32px; font-size: 13.5px; font-weight: 800; color: var(--brand);
                      white-space: nowrap; }
            .haul-row { margin: 4px 0 14px; }
            .haul-table td { vertical-align: top; }
            .haul-names { font-size: 13px; color: var(--muted); font-weight: 500; margin-top: 2px; }

            @media (max-width: 700px) { .mr-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
            .tp-weeks .fx { display: block; font-size: 13px; color: var(--muted); font-weight: 500; }
            .tp-hint { color: var(--muted); font-size: 14px; margin: 14px 0 0; }
            .dash-table-container td.dash-cell { font-variant-numeric: tabular-nums; }
            .dash-table-container .column-header--hide { display: none !important; }
            .dash-table-container .show-hide { display: inline-block; margin: 0 0 10px; font: 600 13.5px inherit;
                border: 1px solid #d3ccda; border-radius: 5px; padding: 8px 12px; background: #fff;
                color: var(--brand); cursor: pointer; }
            .page-intro .filter-bar { margin: 16px 0 0; }
            .page-intro .page-how { margin-top: 10px; }
            .card-h { margin: 0 0 4px; font-size: 1.17em; color: var(--brand); }
            .card-h + .dash-table-container, .card-h + .dash-graph, .card-h + div { margin-top: 12px; }
            .card-p { margin: 0 0 14px; color: var(--muted); font-size: 14px; }
            .filter-bar { background: var(--surface, #fff); border: 1px solid var(--border); border-radius: 6px;
                          padding: 16px 18px; margin-bottom: 20px; box-shadow: var(--shadow); }
            /* No up/down arrows on number boxes, on any page */
            input[type=number] { -moz-appearance: textfield; appearance: textfield; }
            input[type=number]::-webkit-inner-spin-button, input[type=number]::-webkit-outer-spin-button {
                -webkit-appearance: none; appearance: none; margin: 0; }
            .f-label { display: block; font-weight: 600; font-size: 13.5px; margin-bottom: 6px; color: var(--text, #1c1221); }
            .f-input { width: 100%; box-sizing: border-box; height: 38px; padding: 0 10px; border-radius: 5px;
                       border: 1px solid #d3ccda; font: inherit; }
            .pending-note { background: #fff7e0; border: 1px solid #f0d58a; color: #5c4400; border-radius: 6px;
                            padding: 10px 14px; font-size: 14px; font-weight: 600; margin: 0 0 14px; }
            .pt-row { display: flex; align-items: center; justify-content: space-between; gap: 12px;
                      padding: 10px 0; border-bottom: 1px solid var(--border); font-size: 14px; }
            .pt-row .o { color: #c0264f; font-weight: 600; } .pt-row .i { color: var(--green-ink); font-weight: 600; }
            .pt-del { border: 1px solid var(--border-strong); background: #fff; border-radius: 5px; min-width: 40px;
                      min-height: 36px; cursor: pointer; font-size: 16px; color: var(--muted); }
            .pt-msg { font-size: 14px; margin: 10px 0 0; font-weight: 600; }
            .tp-cmp { flex: 0 0 auto; border: 1px solid var(--border-strong); background: #ffffff; color: var(--brand);
                      border-radius: 5px; padding: 6px 12px; font-weight: 700; font-size: 13px; cursor: pointer; }
            .tp-cmp:hover { border-color: var(--brand); }
            .tpn-id { display: flex; align-items: center; gap: 8px; }
            .tpn-id .f-input { width: 130px; }
            .tpn-idlab, .tpn-sub { color: var(--muted); font-size: 13px; margin: 4px 0 0; }
            .tpn-idlab { margin: 0; }
            .tpn-top { margin-top: 14px; }
            .tpn-facts { display: flex; flex-wrap: wrap; gap: 6px 28px; margin-bottom: 14px; }
            .tpn-facts b { display: block; font-size: 20px; font-weight: 800; color: var(--brand); }
            .tpn-facts span { font-size: 13px; color: var(--muted); }
            .tpn-line { display: flex; gap: 10px; padding: 7px 0; border-top: 1px solid #f1ecf3; font-size: 15px; line-height: 1.5; }
            .tpn-line .pos { flex: 0 0 38px; color: var(--muted); font-size: 13px; font-weight: 700; padding-top: 2px; }
            .tpn-line .p { white-space: nowrap; }
            .tpn-line .new { color: var(--green-ink); font-weight: 700; }
            .tpn-made { margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--border); }
            .tpn-q { font-weight: 700; color: var(--brand); }
            .tpn-made .tp-controls { margin-top: 10px; }
            .tpn-add { min-height: 38px; padding: 0 22px; }
            .tpn-now { border-radius: 6px; padding: 18px 20px; margin-top: 18px; background: #f7f3f9; }
            .tpn-now.act { background: #e9fbf2; }
            .tpn-now .k { font-size: 13px; font-weight: 700; color: var(--muted); }
            .tpn-now .t { font-size: 22px; font-weight: 800; color: var(--brand); letter-spacing: -0.01em; margin: 2px 0 4px; }
            .tpn-now p { margin: 4px 0 0; font-size: 14.5px; line-height: 1.5; color: var(--text); }
            .tpn-now .btns { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
            .tpn-mv + .tpn-mv { margin-top: 16px; padding-top: 14px; border-top: 1px solid rgba(55, 0, 60, 0.1); }
            .tpn-total { font-size: 15px; margin: 16px 0 0; }
            .tpn-later { margin-top: 24px; }
            .tpn-later h4 { margin: 0 0 2px; font-size: 16px; color: var(--brand); }
            .tpn-row { display: flex; align-items: center; gap: 12px; padding: 11px 0; border-top: 1px solid #f1ecf3; font-size: 15px; }
            .tpn-row .gw { flex: 0 0 46px; font-weight: 800; color: var(--brand); }
            .tpn-row .w { flex: 1 1 auto; min-width: 0; }
            .tpn-row .w small { display: block; color: var(--muted); font-size: 13px; }
            .tpn-row .pt { flex: 0 0 auto; color: var(--muted); font-size: 14px; font-variant-numeric: tabular-nums; }
            .wk-item { display: flex; gap: 14px; padding: 16px 0; border-top: 1px solid var(--border); }
            .wk-item .n { flex: 0 0 26px; height: 26px; border-radius: 50%; background: var(--brand); color: #fff;
                          font-weight: 700; font-size: 14px; display: flex; align-items: center; justify-content: center; }
            .wk-item .b { min-width: 0; flex: 1 1 auto; }
            .wk-item .k { font-size: 13px; font-weight: 700; color: var(--muted); }
            .wk-item .t { font-size: 20px; font-weight: 800; color: var(--brand); letter-spacing: -0.01em; line-height: 1.3; }
            .wk-item p { margin: 4px 0 0; font-size: 14.5px; line-height: 1.5; color: var(--text); }
            .wk-item .tpn-line:first-of-type { border-top: 0; }
            .wk-item .btns { margin-top: 10px; }
            .wk-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 4px 16px; padding-bottom: 14px; }
            .wk-head h3 { margin: 0; }
            .wk-rec { width: 100%; border-collapse: collapse; font-size: 15px; margin-top: 12px; }
            .wk-rec th { text-align: right; font-size: 13px; color: var(--muted); font-weight: 600; padding: 6px 4px; }
            .wk-rec td { text-align: right; padding: 9px 4px; border-top: 1px solid #f1ecf3; font-variant-numeric: tabular-nums; }
            .wk-rec th:first-child, .wk-rec td:first-child { text-align: left; }
            .wk-rec tr.sum td { font-weight: 800; color: var(--brand); border-top: 2px solid var(--border-strong); }
            .tpn-compare > summary { font-weight: 700; font-size: 18px; color: var(--brand); cursor: pointer; }
            @media (max-width: 700px) {
                .tp-field.tp-narrow { flex: 1 1 120px; }
                .tp-field.tp-id { flex: 1 1 100%; }
                .tp-field.tp-auto:last-child { flex: 1 1 100%; }
                .tp-side .nm { font-size: 16px; }
                .tp-side .big { font-size: 21px; }
            }

            /* Chip planner */
            .cp-status { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 14px; }
            .cp-pill { border-radius: 5px; padding: 6px 12px; font-size: 13.5px; font-weight: 600; }
            .cp-pill.ok { background: #e6fff2; color: var(--green-ink); }
            .cp-pill.used { background: #f1ecf4; color: var(--muted); text-decoration: line-through; }
            .cp-pill.used b { text-decoration: none; }
            .cp-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
            .cp-card { border: 1px solid var(--border); border-radius: 6px; padding: 14px 16px; min-width: 0; }
            .cp-card.done { background: var(--surface-2); opacity: 0.75; }
            .cp-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }
            .cp-name { font-size: 16px; font-weight: 800; color: var(--brand); }
            .cp-badge { font-size: 13px; font-weight: 700; padding: 3px 9px; border-radius: 5px; white-space: nowrap; }
            .cp-badge.ok { background: #e6fff2; color: var(--green-ink); }
            .cp-badge.used { background: #f1ecf4; color: var(--muted); }
            .cp-call { font-size: 20px; font-weight: 800; letter-spacing: -0.01em; }
            .cp-call.go { color: var(--green-ink); }
            .cp-call.hold { color: var(--muted); }
            .cp-value { font-size: 15px; font-weight: 700; color: var(--brand); margin-top: 2px; }
            .cp-why { font-size: 14px; color: var(--text); margin-top: 8px; line-height: 1.45; }
            .cp-meta { font-size: 13px; color: var(--muted); margin-top: 6px; }
            .cp-set { font-size: 15px; font-weight: 700; margin: 18px 0 2px; padding-top: 14px;
                      border-top: 1px solid var(--border); color: var(--brand); }
            .cp-timeline .cp-split { border-left: 2px solid var(--brand); }
            .cp-alerts { border: 1px solid var(--border); border-radius: 6px; padding: 12px 14px; margin: 4px 0 8px; }
            .cp-alerts.has { border-color: #f0c36d; background: #fffaf0; }
            .cp-alert-head, .cp-boost-head { font-weight: 700; font-size: 14px; margin-bottom: 4px; }
            .cp-alerts ul, .cp-boost ul { margin: 4px 0 0; padding-left: 18px; font-size: 14px; line-height: 1.5; }
            .cp-alerts li.blank b { color: var(--muted); }
            .cp-alerts li.note { color: var(--muted); list-style: none; margin-left: -18px; margin-top: 4px; }
            .cp-boost { margin-top: 10px; padding: 10px 12px; border-radius: 6px; background: #f3fbf6;
                        border: 1px solid #cdebd8; }
            .cp-dgw { color: #8a5a00; font-weight: 600; }
            .cp-set.first { margin-top: 4px; padding-top: 0; border-top: none; }
            .cp-warn { color: #7a5600; font-weight: 700; }
            .cp-timeline td, .cp-timeline th { white-space: nowrap; }
            .cp-timeline td:first-child { position: sticky; left: 0; background: #ffffff; }
            @media (max-width: 700px) { .cp-grid { grid-template-columns: 1fr; } }

            .lab-how { margin-top: 14px; }
            .lab-how summary { font-weight: 700; color: var(--brand); font-size: 14px; list-style: none; }
            .lab-how summary::-webkit-details-marker { display: none; }
            .lab-how summary::after { content: ' +'; color: var(--muted); }
            .lab-how[open] summary::after { content: ' \2013'; }
            .lab-how p { color: var(--muted); font-size: 14px; margin: 8px 0 0; max-width: 900px; }

            /* ================================================================
               TABLET & BELOW (≤ 900px): bottom tab bar, tighter spacing
            ================================================================ */
            @media (max-width: 900px) {
                :root { --hdr-h: 58px; }
                #sidebar {
                    position: fixed; left: 0; right: 0; bottom: 0; top: auto; width: auto; height: auto;
                    flex-direction: row; justify-content: space-around; align-items: stretch; gap: 0;
                    padding: 4px 4px calc(4px + env(safe-area-inset-bottom));
                    border-right: 0; border-top: 1px solid var(--border); overflow: hidden; z-index: 900;
                    background: rgba(255, 255, 255, 0.94);
                    -webkit-backdrop-filter: saturate(180%) blur(14px); backdrop-filter: saturate(180%) blur(14px);
                }
                .sec-btn {
                    flex: 1 1 0; min-width: 0; min-height: 0; height: 54px; gap: 3px;
                    padding: 4px 0; border-radius: 6px; font-size: 13px;
                }
                .sec-ico { width: 50px; height: 28px; }
                .sec-ico::before { width: 20px; height: 20px; }
                #content-area { padding: 16px 12px calc(var(--tabbar-h) + env(safe-area-inset-bottom) + 28px); }
                .page-tabs { padding: 4px 6px 0; }
                .tab { padding: 10px 11px 8px; font-size: 14px; }
                .page-intro { margin-bottom: 16px; }
                .page-intro > h3:first-child { font-size: 24px !important; }
                .page-intro p, .page-intro li { font-size: 14.5px !important; }

                .js-plotly-plot, .js-plotly-plot .plotly, .js-plotly-plot .plotly .main-svg { width: 100% !important; }
                /* Grids are the exception: they keep a fixed cell width and scroll sideways */
                .chart-scroll .js-plotly-plot, .chart-scroll .js-plotly-plot .plotly,
                .chart-scroll .js-plotly-plot .plotly .main-svg { width: auto !important; }

                .dash-dropdown { min-width: 100% !important; }

                /* React writes style dicts as hyphenated CSS ("min-width: 160px"),
                   which is what these filter-row selectors match. */
                [style*="display: flex"] > div[style*="min-width"] {
                    min-width: 100% !important; flex: 1 1 100% !important;
                    padding-left: 0 !important; padding-right: 0 !important; margin-bottom: 10px;
                }
                #content-area .sq-pos-card { padding: 16px 0 !important; }
                #content-area .spotlight-card { padding-left: 14px !important; padding-right: 14px !important; }
                [style*="margin: 0 -10px"] > div { flex: 1 1 45% !important; min-width: 45% !important; }
                [style*="gap: 20px"] > div { flex: 1 1 100% !important; min-width: 100% !important; }
                [style*="padding: 24px"] { padding: 16px !important; }

                h2 { font-size: 21px !important; }
                h3 { font-size: 18px !important; }
                h4 { font-size: 16px !important; }

                .dash-cell, .dash-spreadsheet-container td { padding: 8px 8px !important; font-size: 12.5px !important; }
                .dash-header, .dash-spreadsheet-container th { padding: 8px 8px !important; font-size: 10.5px !important; }
                .rc-slider { margin-left: 8px !important; margin-right: 8px !important; }

                .tile-grid, .people-grid, .chip-row { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
                .model-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
                .model-strip > div:first-child { grid-column: 1 / -1; border-bottom: 1px solid var(--border); }
                .model-strip > div:nth-child(2) { border-left: 0; }
                .home-hero { padding: 22px 18px 20px; border-radius: 6px; }
                .home-hero h1 { font-size: 27px; }
                .home-countdown { text-align: left; }
            }

            /* ================================================================
               PHONE (≤ 700px): compact header
            ================================================================ */
            @media (max-width: 700px) {
                .hdr-row { padding: 0 12px; gap: 8px; }
                .hdr-logo { height: 34px; width: 34px; border-radius: 5px; }
                .hdr-left { gap: 10px; }
                .hdr-long { display: none; }
                .hdr-short { display: inline; }
                .hdr-title { font-size: 16.5px; }
                .hdr-sub { font-size: 13px; margin-top: 2px; }
                .hdr-texts {
                    flex-direction: column; align-items: flex-end; gap: 1px; padding: 0;
                    background: none; border: 0; line-height: 1.25;
                }
                .hdr-dot, .hdr-sep { display: none; }
                .hdr-gw { font-size: 13px; }
                .hdr-updated {
                    font-size: 13px; max-width: 150px; overflow: hidden; text-overflow: ellipsis;
                }
            }

            @media (max-width: 480px) {
                h2 { font-size: 19px !important; }
                h3 { font-size: 16.5px !important; }
                h4 { font-size: 15px !important; }
                [style*="margin: 0 -10px"] > div { flex: 1 1 100% !important; min-width: 100% !important; }
                .dash-cell, .dash-spreadsheet-container td { padding: 7px 6px !important; font-size: 12px !important; }
                .dash-header, .dash-spreadsheet-container th { padding: 7px 6px !important; font-size: 10px !important; }
                .tile { padding: 13px 14px; }
                .tile-value { font-size: 23px; }
                .tile-label { font-size: 13px; }
                .people-grid { grid-template-columns: 1fr; }
                .vs-num { font-size: 20px; }
                .vs-side { padding: 7px 8px; }
                .lab-gw-pick, .lab-search { width: 100%; }
                .lab-verdict { padding: 16px 16px; }
                .lab-verdict h2 { font-size: 21px !important; }
                .model-strip > div { padding: 12px 12px; }
                .model-pair b { font-size: 19px; }
                .home-hero h1 { font-size: 24px; }
                /* No height cap on charts: squeezing a figure into a shorter box
                   flattens it (Chrome) or spills its labels over the next card (Safari). */
            }
            @media (max-width: 360px) {
                .hdr-title { font-size: 15px; }
                .hdr-updated { max-width: 120px; }
                .sec-btn { font-size: 13px; }
            }
        
            /* ================================================================
               HOUSE STYLE
               One purple band carries the header, tabs and page title edge to
               edge; below it the page is white and sections are divided by
               rules, not boxes. Archivo, condensed and heavy for titles and
               figures, normal width for everything you read.
            ================================================================ */
            :root { --rail-w: 0px; --cond: 78%; --band-2: #4a0b50; }
            .page-intro > h3:first-child, .home-hero h1, .home-countdown-num, .tile-value, .person-name, .chip-num,
            .vs-num, .model-pair b, .lab-verdict h2, .tpn-now .t, .wk-item .t, .tpn-facts b, .cp-call, .hdr-title,
            #content-area h2, .wk-head h3 { font-stretch: var(--cond); letter-spacing: 0 !important; }
            .tile-value, .chip-num, .vs-num, .dash-cell, .person-stat b { font-variant-numeric: tabular-nums; }

            /* Header: name, sections, next deadline */
            .hdr-row { padding: 0 28px; }
            .hdr-logo { height: 36px; width: 36px; border-radius: 5px; }
            .hdr-title { font-size: 25px; font-weight: 800; line-height: 1; }
            .hdr-texts { flex-direction: column; align-items: flex-end; gap: 2px; padding: 0; background: none; border: 0; }
            .hdr-gw { font-size: 15px; font-weight: 700; }
            .hdr-updated { font-size: 13px; }
            @media (min-width: 901px) {
                #sidebar {
                    position: fixed; top: 0; left: 290px; z-index: 1001; width: auto; height: var(--hdr-h);
                    flex-direction: row; align-items: stretch; gap: 0; padding: 0; background: none; border: 0; overflow: visible;
                }
                .sec-btn {
                    width: auto; min-height: 0; padding: 0 17px; border-radius: 0; color: rgba(255, 255, 255, 0.72);
                    font-size: 16px; font-weight: 600; position: relative;
                }
                .sec-ico { display: none; }
                .sec-btn:hover { background: var(--band-2); color: #ffffff; }
                .sec-btn.active { color: var(--green); font-weight: 700; }
            }
            @media (min-width: 901px) and (max-width: 1100px) {
                .sec-btn { padding: 0 11px; font-size: 15px; }
                .hdr-title { font-size: 21px; }
                #sidebar { left: 252px; }
            }
            #app-body { height: calc(100vh - var(--hdr-h)); height: calc(100dvh - var(--hdr-h)); }
            .page-tabs { background: var(--brand); border-bottom: 0; border-top: 1px solid rgba(255, 255, 255, 0.14); padding-top: 0; }
            .tab-group, #content-area > div[id^="page-"], #stale-stats-banner { max-width: 1280px; }
            .tab { color: rgba(255, 255, 255, 0.72); border-radius: 0; padding: 12px 0 10px; margin-right: 26px; font-size: 15px; }
            .tab:hover { background: none; color: #ffffff; }
            .tab.active { color: #ffffff; border-bottom-color: var(--green); }

            /* The band: painted out to both edges of the screen */
            #content-area { padding-top: 0; overflow-x: hidden; }
            #content-area > div[id^="page-"] > div[style*="padding: 20px 0"] { padding-top: 0 !important; }
            .page-intro, .home-hero { background: var(--brand); color: #ffffff; box-shadow: 0 0 0 100vmax var(--brand); clip-path: inset(0 -100vmax -1px); }
            .page-intro { display: grid; grid-template-columns: minmax(0, 1fr) auto; column-gap: 24px; align-items: baseline;
                          padding: 20px 0 20px; margin-bottom: 0; color: #ffffff; }
            .page-intro > * { grid-column: 1 / -1; }
            .page-intro > h3:first-child { grid-column: 1; grid-row: 1; }
            .page-intro > .page-how { grid-column: 2; grid-row: 1; margin: 0; }
            .page-intro > .page-how[open] { grid-column: 1 / -1; grid-row: 3; margin-top: 12px; }
            #content-area .page-intro > h3:first-child { font-size: clamp(32px, 3.4vw, 42px) !important; font-weight: 800; line-height: 1; color: #ffffff; margin: 0; }
            .page-intro p, .page-intro li { color: rgba(255, 255, 255, 0.86) !important; font-size: 16px !important; line-height: 1.45; max-width: 110ch; margin: 7px 0 0; }
            .page-below { padding-top: 20px; } .page-below:not(:has(*)) { display: none; }
            .page-below > .filter-bar { padding: 0 0 4px; border-bottom: 0; } .page-below .tp-hint { max-width: 80ch; }
            .sq-sum { padding: 26px 0; gap: 20px 32px; } .sq-cols { display: grid; gap: 0 32px; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }
            .sq-head { display: grid; gap: 18px 40px; align-items: center; }
            .sq-facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(96px, 1fr)); gap: 14px 18px; }
            @media (min-width: 900px) { .sq-head { grid-template-columns: minmax(180px, 1fr) 2.4fr; } }
            #cq-status:not(:empty) { padding-top: 22px; }
            .page-below .ft-key { margin: 0; } .page-below:has(.filter-bar) { padding-bottom: 22px; }
            .tp-field:has(> .seg) { flex: 0 0 auto; max-width: 100%; }
            .page-intro strong { color: #ffffff; }
            .page-intro .lab-how summary { color: #ffffff; text-decoration: underline; text-decoration-color: rgba(255, 255, 255, 0.4); text-underline-offset: 4px; font-weight: 600; }
            .page-intro .lab-how summary::after { content: none; }
            .page-intro .lab-how p { font-size: 15.5px !important; }
            .page-intro .filter-bar { background: none; border: 0; padding: 0; margin: 22px 0 0; }
            .page-intro .f-label { color: #ffffff; }
            #content-area .page-intro button.tp-go { background-color: var(--green) !important; color: var(--brand) !important; }
            #content-area .page-intro button.tp-go:hover { background-color: #ffffff !important; filter: none; }
            .page-intro .tp-hint { overflow-wrap: anywhere; }
            .page-intro + div, .page-intro + .dash-loading { border-top: 0 !important; }

            /* Whose team a page is for: one line, with the boxes folded away */
            .idbar { padding: 18px 0; border-bottom: 1px solid var(--border); }
            .idbar > summary { display: flex; flex-wrap: wrap; gap: 4px 14px; align-items: baseline; list-style: none; cursor: pointer; font-size: 16px; color: var(--brand); min-height: 24px; }
            .idbar > summary::-webkit-details-marker { display: none; }
            .idbar .chg { color: var(--accent); font-weight: 600; text-decoration: underline; text-underline-offset: 4px; padding: 4px 0; }
            .idbar[open] .chg { display: none; } .idbar-body { padding-top: 14px; }
            .idbar .filter-bar { padding: 0; border: 0; } .idbar .tp-hint { margin-bottom: 0; }
            .page-below > .idbar { padding-top: 0; } .page-below:has(.idbar) { padding-bottom: 0; }
            .tpn-answer .tpn-now { margin-top: 0; } .tpn-answer:not(:has(.tpn-now)) > .link-btn { display: none; } .tpn-answer > .link-btn { margin-top: 18px; } #tp-made { scroll-margin-top: 16px; }
            .page-below:has(.idbar) + div { border-top: 0 !important; margin-top: 0 !important; }
            #cap-mine .tile-grid { padding: 4px 0 18px; } #cap-mine .tile:only-child { grid-column: 1 / -1; }
            .mine-line { display: flex; align-items: center; gap: 8px; } span.mine-line { margin-top: 8px; font-weight: 600; color: var(--brand); }
            .mine-key { width: 16px; height: 16px; background: #e9fbf2; box-shadow: inset 4px 0 0 #00c46a; display: inline-block; }

            .ft-key { display: flex; flex-wrap: wrap; gap: 8px 20px; margin-top: 18px; font-size: 15px; }
            .ft-key span { display: inline-flex; align-items: center; gap: 8px; } .ft-key i { width: 16px; height: 16px; display: inline-block; }

            #mu-status:not(:empty), #sp-status:not(:empty) { padding-top: 24px; }

            /* Controls */
            .filter-bar { border: 0; border-bottom: 1px solid var(--border); border-radius: 0; padding: 24px 0; margin-bottom: 0; }
            .f-label { font-size: 14px; }
            #content-area input[type="number"], #content-area input[type="text"], #content-area input[type="search"],
            .Select-control { border-radius: 5px !important; }
            #content-area button[style*="background-color: rgb(55, 0, 60)"] { border-radius: 5px !important; box-shadow: none; }
            /* One height for everything on a control row, so it lines up */
            #content-area .f-input, #content-area .tp-field input[type="number"], #content-area .tp-field input[type="search"],
            #content-area .tp-field input[type="text"], .tp-field .Select-control, .tp-field .Select-input, .seg {
                height: 42px !important; font-size: 16px !important; }
            #content-area .tp-field input { padding: 0 12px !important; }
            .tp-field .Select-placeholder, .tp-field .Select--single > .Select-control .Select-value { line-height: 40px !important; font-size: 16px; }
            .tp-field .Select-multi-value-wrapper .Select-input, .tp-field .Select--multi .Select-control { height: auto !important; min-height: 42px; }
            #content-area .tp-field button.tp-go, #content-area .tp-field button[style*="background-color: rgb(55, 0, 60)"], .tpn-add { height: 42px; padding: 0 22px !important; white-space: nowrap; }
            .seg { background: none; border: 1px solid var(--border-strong); padding: 0; gap: 0; overflow: hidden; }
            .seg label { border-radius: 0; padding: 0 14px; font-size: 15px; }
            .seg label + label { border-left: 1px solid var(--border-strong); }
            .seg label:has(input:checked) { background: var(--brand); color: #ffffff; box-shadow: none; }
            .tp-cmp { border-color: var(--brand); }
            .link-btn { font-size: 15px; text-decoration: underline; text-underline-offset: 4px; text-decoration-thickness: 1px; }
            .link-btn:hover { text-decoration-thickness: 2px; }

            /* Sections, headings, tables */
            #bonus-bar, #consistency-bar, #form-chart, #diff-bar, #cap-bar, #xfer-risers-bar, #xfer-fallers-bar, #xcs-bar,
            #fdr-team-bar { max-width: 860px; }
            #content-area h2 { font-size: 32px; line-height: 1.05; }
            #content-area h3 { font-size: 21px; }
            .card-p, .lab-card-head p, .tpn-sub, .section-head p { font-size: 15px; }
            .dash-spreadsheet-container { border: 0; border-radius: 0; }
            .dash-spreadsheet-container .dash-spreadsheet-inner th { border-bottom: 2px solid var(--brand) !important; }
            .dash-spreadsheet-container .column-header--sort { color: #a895b0 !important; }
            .previous-next-container button { border-radius: 5px !important; }

            /* Home: your week on the left, your team on the pitch on the right */
            .home-hero { border-radius: 0; margin: 0; padding: 30px 0 36px; overflow: visible; }
            @media (min-width: 1000px) {
                .home-hero { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 560px); gap: 64px; align-items: center; }
            }
            .home-hero h1 { font-size: clamp(46px, 6.4vw, 84px); font-weight: 900; line-height: 0.92; }
            .home-hero-sub { font-size: 18px; color: #ffffff; margin-top: 12px; }
            .home-hero-sub b { color: var(--green); font-weight: 700; }
            .hh-say { font-size: 17px; color: #ffffff; max-width: 46ch; margin: 24px 0 14px; }
            #home-setup .f-label { color: #ffffff; }
            .hh-week { margin: 26px 0 0; }
            .hh-week > div { display: grid; grid-template-columns: 92px minmax(0, 1fr); padding: 13px 0; border-top: 1px solid rgba(255, 255, 255, 0.2); }
            .hh-week dt { font-size: 15px; color: rgba(255, 255, 255, 0.78); padding-top: 4px; }
            .hh-week dd { margin: 0; }
            .hh-week .warn .hh-t { color: #ffd23f; } .hh-week p.hh-ok { margin: 0; padding-top: 1px; font-size: 16px; }
            .pl { position: relative; } .pl-flag { position: absolute; top: -5px; right: -5px; width: 14px; height: 14px; }
            .pl-flag, .pitch-key i.doubt { background: #ffd23f; border-radius: 50%; border: 2px solid var(--brand); }
            .hh-t { font-size: 27px; font-weight: 800; font-stretch: var(--cond); line-height: 1.12; }
            .hh-week p { font-size: 15px; color: rgba(255, 255, 255, 0.84); margin: 4px 0 0; }
            .pitch-head { font-size: 16px; margin-bottom: 10px; } .pitch-head b { font-weight: 700; }
            .pitch {
                background: #4d1054 no-repeat center / 100% 100% url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 560 440' preserveAspectRatio='none' fill='none' stroke='%23733a7a' stroke-width='2'><path d='M12 452V12h536v440M150 12v84h260V12M224 12v32h112V12M232 96a56 40 0 0 0 96 0M192 440a88 72 0 0 1 176 0'/></svg>");
                display: flex; flex-direction: column; justify-content: space-between; gap: 18px; padding: 26px 14px 24px; min-height: 400px;
            }
            .pitch.empty { opacity: 0.6; }
            .pitch-row { display: flex; justify-content: space-evenly; gap: 6px; }
            .pl { flex: 0 1 98px; min-width: 0; text-align: center; background: #ffffff; color: var(--brand); padding: 6px 4px 5px; border-radius: 3px; }
            .pl-n { font-size: 15px; font-weight: 700; font-stretch: 75%; line-height: 1.15; overflow-wrap: anywhere; }
            .pl-p { font-size: 14px; font-variant-numeric: tabular-nums; }
            .pl.cap, .pitch-key .cap { background: var(--green); } .pl.new, .pitch-key .new { background: #ffb3cd; }
            .pitch-key { display: flex; flex-wrap: wrap; gap: 6px 20px; font-size: 14px; margin-top: 10px; }
            .pitch-key span { display: inline-flex; align-items: center; gap: 8px; } .pitch-key i { width: 14px; height: 14px; }

            .hl-wrap:has(.home-league) { border-bottom: 1px solid var(--border); }
            .lg-pick { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 28px; padding-top: 30px; margin-bottom: -10px; }
            .lg-pick label { display: block; font-size: 16px; font-weight: 600; color: var(--muted); padding: 8px 0; border-bottom: 3px solid transparent; cursor: pointer; white-space: nowrap; }
            .lg-pick label input { position: absolute; opacity: 0; pointer-events: none; }
            .lg-pick label:hover { color: var(--brand); } .lg-pick label:has(input:checked) { color: var(--brand); border-color: var(--brand); }
            .lg-pick label:has(input:focus-visible) { box-shadow: var(--focus); }
            #home-league[data-dash-is-loading="true"] { opacity: 0.45; }
            .home-league .hl-aim { font-size: 15px; color: var(--muted); }
            .hl-links { display: flex; flex-wrap: wrap; gap: 10px 26px; align-items: baseline; }
            .hl-none { padding: 28px 0; color: var(--muted); }
            .home-league { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.25fr); gap: 64px; padding: 44px 0 48px; align-items: start; }
            .home-league h2 { font-size: 44px !important; line-height: 1; margin: 0 0 14px; }
            .home-league p { font-size: 18px; line-height: 1.5; margin: 0 0 16px; max-width: 44ch; }
            .hl-table { width: 100%; border-collapse: collapse; font-size: 16px; }
            .hl-table th { font-size: 14px; font-weight: 500; color: var(--muted); text-align: left; padding: 0 10px 8px; border-bottom: 2px solid var(--brand); }
            .hl-table td { padding: 10px; border-bottom: 1px solid var(--border); }
            .hl-table .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
            .hl-table td:first-child { text-align: left; width: 28px; font-weight: 700; }
            .hl-table .nm { font-weight: 600; } .hl-table .sub { font-size: 14px; color: var(--muted); } .hl-table .tot { font-weight: 700; }
            .hl-table .you td { background: var(--brand); color: #ffffff; } .hl-table .you .sub { color: rgba(255, 255, 255, 0.75); }
            .home-actions { gap: 6px 22px; margin-top: 20px; align-items: center; }
            .home-action { background: none; border: 0; padding: 12px 0; font-size: 16px; font-weight: 600; text-decoration: underline; text-underline-offset: 5px; text-decoration-color: rgba(255, 255, 255, 0.45); }
            .home-action:hover { background: none; text-decoration-color: #ffffff; }
            .home-action.primary { padding: 13px 22px; border-radius: 5px; font-weight: 700; text-decoration: none; }
            .home-action.primary:hover { background: #ffffff; filter: none; }

            .tile-grid { gap: 0; margin: 0; padding: 34px 0; border-bottom: 1px solid var(--border); }
            .tile { background: none; border: 0; border-left: 1px solid var(--border); border-radius: 0; padding: 0 24px; }
            .tile:first-child { border-left: 0; padding-left: 0; }
            .tile-label { font-size: 15px; font-weight: 500; margin-bottom: 4px; }
            .tile-value { font-size: 44px; line-height: 1; }
            .tile-sub { font-size: 14px; }
            .section-head { margin: 44px 0 22px; }
            .section-head h2 { font-size: 36px !important; }
            .people-grid { gap: 34px 30px; margin-bottom: 20px; }
            .person { border: 0; padding: 0; gap: 18px; background: none; align-items: stretch; }
            .person img.player-photo, .person img { width: 104px !important; height: 124px !important; border-radius: 0; background: #eadff0; object-fit: cover; object-position: top; }
            .person-body { display: flex; flex-direction: column; justify-content: center; border-top: 2px solid var(--brand); }
            .person-tag { background: none; padding: 0; margin: 0 0 2px; font-size: 14px; font-weight: 500; color: var(--muted); }
            .person-name { font-size: 29px; line-height: 1.08; }
            .person-meta { font-size: 14px; }
            .person-stat { font-size: 15px; } .person-stat b { font-size: 18px; }
            .person.linked:hover .person-name { color: var(--accent); }
            .person-link { font-size: 15px; }
            .chip-row { gap: 30px; margin-bottom: 44px; }
            .chip-tile { border: 0; padding: 0; background: none; }
            .chip-name { font-size: 16px; } .chip-num { font-size: 34px; line-height: 1.1; } .chip-sub { font-size: 14px; }
            .chip-bar { height: 10px; border-radius: 0; background: #eadff0; }
            .chip-bar > div { border-radius: 0; background: var(--brand); }
            .model-strip { border: 0; border-bottom: 1px solid var(--border); border-radius: 0; margin: 0; padding: 28px 0; background: none; }
            .model-strip > div { padding: 0 24px; } .model-strip > div:first-child { padding-left: 0; }
            .model-verdict { font-size: 19px; line-height: 1.35; } .model-pair b { font-size: 34px; }

            /* Model lab, plans, This week */
            .lab-empty { margin-top: 34px; border: 0; background: var(--surface-2); padding: 44px 24px; }
            .lab-empty-title { font-size: 34px; font-stretch: var(--cond); line-height: 1.05; }
            .filter-bar .tp-controls + .tp-controls, .tp-controls + .tp-controls { margin-top: 18px; }
            .lab-verdict { border: 0; border-bottom: 1px solid var(--border); border-radius: 0; padding: 34px 0 28px; margin: 0; }
            .lab-verdict h2 { font-size: 44px !important; line-height: 1; margin: 4px 0 10px; }
            .lab-verdict-text { font-size: 17px; }
            .vs-side { padding: 10px 12px; } .vs-num { font-size: 32px; line-height: 1.1; }
            .wk-item { gap: 0; padding: 22px 0; } .wk-item .n { display: none; }
            .wk-item .b { display: grid; grid-template-columns: 190px minmax(0, 1fr); column-gap: 24px; }
            .wk-item .b > * { grid-column: 2; } .wk-item .b > .k { grid-column: 1; grid-row: 1; }
            .wk-item .k { font-size: 16px; font-weight: 600; padding-top: 5px; }
            .wk-item .t, .tpn-now .t { font-size: 32px; line-height: 1.08; }
            .wk-item p, .tpn-now p { font-size: 16px; max-width: 70ch; }
            .wk-head h3 { font-size: 36px !important; }
            .tpn-facts b { font-size: 34px; line-height: 1.05; } .tpn-facts span { font-size: 14px; }
            .cp-call { font-size: 30px; }
            #app-footer { font-size: 13px; }

            @media (max-width: 900px) {
                #sidebar { background: #ffffff; -webkit-backdrop-filter: none; backdrop-filter: none; padding-top: 0; border-top: 1px solid var(--border-strong); }
                .sec-btn { border-radius: 0; border-top: 3px solid transparent; font-size: 12px; height: 56px; }
                .sec-btn.active { border-top-color: var(--accent); color: var(--brand); }
                .sec-btn.active .sec-ico { background: none; }
                .sec-ico { height: 24px; }
                #content-area { padding-top: 0; padding-left: 16px; padding-right: 16px; }
                .page-tabs { padding: 0 16px; } .tab { margin-right: 22px; padding: 12px 0 9px; }
                .page-intro { padding: 14px 0 15px; } .page-intro p, .page-intro li { font-size: 15px !important; }
                .home-hero { padding: 22px 0 26px; } .hh-right { margin-top: 26px; }
                .hh-week > div { grid-template-columns: 76px minmax(0, 1fr); column-gap: 12px; } .hh-t { font-size: 24px; }
                .pitch { min-height: 350px; padding: 20px 6px; } .pl-n { font-size: 14px; } .pl { padding: 5px 2px 4px; }
                .home-league { grid-template-columns: minmax(0, 1fr); gap: 22px; padding: 30px 0 34px; }
                .home-league h2 { font-size: 34px !important; } .home-league p { font-size: 17px; }
                .lg-pick { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; gap: 22px; margin: 0 -16px -8px; padding: 18px 16px 0; } .lg-pick label { flex: none; padding: 10px 0; }
                .hl-table td, .hl-table th { padding-left: 6px; padding-right: 6px; } .hl-table .wk { display: none; }
                .home-actions { margin-top: 24px; gap: 4px 22px; } .home-action.primary { flex: 1 1 100%; }
                .tile-grid { grid-template-columns: 1fr 1fr; padding: 24px 0 8px; row-gap: 20px; }
                .tile, .tile:first-child { padding: 0 14px 0 0; border-left: 0; margin-bottom: 14px; }
                .tile-value { font-size: 36px; }
                .section-head { margin: 32px 0 18px; } .section-head h2 { font-size: 30px !important; }
                .people-grid { gap: 22px; } .chip-row { gap: 24px 18px; }
                .person img.player-photo, .person img { width: 88px !important; height: 104px !important; }
                .model-strip > div { padding: 0 10px 0 0; border-left: 0; } .model-strip > div:first-child { padding-bottom: 0; margin-bottom: 14px; border-bottom: 0; }
                .model-pair b { font-size: 27px; } .lab-verdict h2 { font-size: 34px !important; }
                .wk-item .b { display: block; } .wk-item .t, .tpn-now .t { font-size: 28px; }
                #content-area h3 { font-size: 20px !important; } #content-area .page-intro > h3:first-child { font-size: 30px !important; }
            }
            @media (max-width: 700px) {
                .hdr-row { padding: 0 16px; } .hdr-logo { height: 32px; width: 32px; } .hdr-title { font-size: 22px; }
                .hdr-gw { font-size: 14px; } .hdr-updated { font-size: 12px; max-width: none; }
                .people-grid { grid-template-columns: 1fr; }
            }
            /* The home-screen app's refresh button takes room on a small phone */
            @media (max-width: 379px) { .ios-standalone .hdr-title { font-size: 16.5px; } }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
            <script>
                // Charts take a finger drag for themselves (to zoom), which stops the
                // page scrolling when it starts on one. Keep the touch from them: the
                // page scrolls, and a tap still shows a chart's values.
                document.addEventListener('touchstart', function (e) {
                    if (e.target.closest && e.target.closest('.js-plotly-plot')) { e.stopPropagation(); }
                }, {capture: true, passive: true});
            </script>
            <script>
                // Older iOS versions only expose navigator.standalone, not the media query
                if (window.navigator.standalone) {
                    document.documentElement.classList.add('ios-standalone');
                }
            </script>
            <script>
                // Deadline countdowns: re-count any element with data-deadline
                (function () {
                    function fmt(ms) {
                        if (ms <= 0) { return 'Passed'; }
                        var s = Math.floor(ms / 1000), d = Math.floor(s / 86400),
                            h = Math.floor(s % 86400 / 3600), m = Math.floor(s % 3600 / 60);
                        if (s < 60) { return '<1m'; }
                        return d ? d + 'd ' + h + 'h ' + m + 'm' : (h ? h + 'h ' + m + 'm' : m + 'm');
                    }
                    function tick() {
                        var els = document.querySelectorAll('[data-deadline]');
                        for (var i = 0; i < els.length; i++) {
                            var t = Date.parse(els[i].getAttribute('data-deadline'));
                            if (!isNaN(t)) { els[i].textContent = fmt(t - Date.now()); }
                        }
                        // "Updated 18:41 (3m ago)" in the header counts up the same way
                        var ages = document.querySelectorAll('[data-updated]');
                        for (var j = 0; j < ages.length; j++) {
                            var u = Number(ages[j].getAttribute('data-updated'));
                            if (u) { ages[j].textContent = '(' + Math.max(Math.floor((Date.now() - u) / 60000), 0) + 'm ago)'; }
                        }
                    }
                    setInterval(tick, 10000);
                })();
            </script>
            <script>
                // Player headshots: advance through data-fallbacks on 404.
                // 'error' does not bubble, so we listen in the capture phase.
                document.addEventListener('error', function (e) {
                    var img = e.target;
                    if (!img || img.tagName !== 'IMG') { return; }
                    if (!img.classList || !img.classList.contains('player-photo')) { return; }
                    var raw = img.getAttribute('data-fallbacks') || '';
                    var list = raw.split('||').filter(function (u) { return u.length > 0; });
                    if (list.length === 0) { return; }
                    img.setAttribute('data-fallbacks', list.slice(1).join('||'));
                    img.src = list[0];
                }, true);
            </script>
        </footer>
    </body>
</html>
'''


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def prepare_table_data(dataframe, columns):
    """
    Prepare dataframe for DataTable by selecting columns and converting to proper format.
    Uses pandas JSON handling to ensure proper serialization.
    """
    if dataframe.empty:
        return []

    try:
        # Select only needed columns
        df_subset = dataframe[columns].copy()

        # Replace inf with NaN
        df_subset = df_subset.replace([np.inf, -np.inf], np.nan)

        # Use pandas to_json and back - this guarantees valid JSON serialization
        import json
        json_str = df_subset.to_json(orient='records', date_format='iso')
        records = json.loads(json_str)

        return records
    except Exception as e:
        print(f"Error preparing table data: {e}")
        return []


def build_stat_card(title, value, subtitle=None, color=COLORS['primary'], image_code=None,
                    link_page=None, link_label='See all'):
    return html.Div([
        player_photo_img(image_code,
                         style={'width': '50px', 'height': '60px',
                                'borderRadius': '6px', 'marginBottom': '8px'})
        if image_code is not None else None,
        html.P(title, style={
            'color': COLORS['text_light'],
            'fontSize': '14px',
            'marginBottom': '8px',
            'fontWeight': '500',
        }),
        html.H2(value, style={
            'color': color,
            'margin': '0 0 8px 0',
            'fontSize': '32px',
            'fontWeight': '700'
        }),
        html.P(subtitle, style={
            'color': COLORS['text_light'],
            'fontSize': '14px',
            'margin': '0'
        }) if subtitle else None,
        html.Button(
            f"{link_label} \u2192",
            id={'type': 'home-jump', 'page': link_page},
            n_clicks=0,
            style={'marginTop': '10px', 'padding': '0', 'border': 'none',
                   'background': 'none', 'color': COLORS['accent'],
                   'fontWeight': '600', 'fontSize': '13px', 'cursor': 'pointer',
                   'fontFamily': 'inherit'}
        ) if link_page else None
    ], style=STAT_CARD_STYLE)


# =============================================================================
# SQUAD BUILDER HELPER
# =============================================================================

def build_optimal_squad(df, budget, objective='ppg', must_include=None,
                        must_exclude=None, min_minutes=0):
    """
    Solve a binary integer programme to find the highest-scoring 15-player
    FPL squad subject to:
      - 2 GKP, 5 DEF, 5 MID, 3 FWD
      - Total cost <= budget
      - Max 3 players per club
      - Must-include / must-exclude player lists
    Returns a DataFrame of the selected 15, or None if no solution found.
    """
    eligible = df.copy()
    eligible = eligible.dropna(subset=['price', 'position', 'team_name'])

    must_include = [int(x) for x in (must_include or [])]
    must_exclude = [int(x) for x in (must_exclude or [])]

    # Pinned players bypass the minutes filter
    pinned = eligible[eligible['id'].isin(must_include)].copy()
    eligible = eligible[eligible['minutes'] >= (min_minutes or 0)].copy()
    eligible = pd.concat([eligible, pinned]).drop_duplicates(subset=['id'])

    if must_exclude:
        eligible = eligible[~eligible['id'].isin(must_exclude)]

    # Blended score
    eligible['blended'] = (
            eligible['ppg'].fillna(0) * 0.40 +
            eligible['form'].fillna(0) * 0.35 +
            eligible['expected_goal_involvements'].fillna(0) * 2 * 0.25
    ).round(3)

    obj_col = objective if objective in eligible.columns else 'ppg'
    eligible[obj_col] = eligible[obj_col].fillna(0)
    eligible = eligible.reset_index(drop=True)

    prob = pulp.LpProblem("FPL_Squad_Builder", pulp.LpMaximize)
    # PuLP 4 removed LpVariable(name, cat=...) in favour of
    # prob.add_variable(...); support both so a Render rebuild that pulls a
    # newer PuLP doesn't break the Squad Builder.
    if hasattr(prob, 'add_variable'):
        x = {i: prob.add_variable(f"x_{i}", 0, 1, cat=pulp.LpBinary) for i in eligible.index}
    else:
        x = {i: pulp.LpVariable(f"x_{i}", 0, 1, pulp.LpBinary) for i in eligible.index}

    # Objective
    prob += pulp.lpSum(x[i] * eligible.loc[i, obj_col] for i in eligible.index)

    # Budget
    prob += pulp.lpSum(x[i] * eligible.loc[i, 'price'] for i in eligible.index) <= budget

    # Positional quotas
    for pos, quota in [('GKP', 2), ('DEF', 5), ('MID', 5), ('FWD', 3)]:
        idx = eligible[eligible['position'] == pos].index
        prob += pulp.lpSum(x[i] for i in idx) == quota

    # Max 3 per club
    for team in eligible['team_name'].unique():
        idx = eligible[eligible['team_name'] == team].index
        prob += pulp.lpSum(x[i] for i in idx) <= 3

    # Must-include
    for pid in must_include:
        idx = eligible[eligible['id'] == pid].index
        if len(idx) > 0:
            prob += x[idx[0]] == 1

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if pulp.LpStatus[prob.status] != 'Optimal':
        return None

    selected_idx = [i for i in eligible.index if (x[i].value() or 0) > 0.5]
    return eligible.loc[selected_idx].copy()


# =============================================================================
# MULTI-WEEK TRANSFER PLANNER
# =============================================================================
# Plans the next few gameweeks' transfers together, the way you'd actually
# play them: free transfers roll over (up to MAX_FREE_TRANSFERS), a -4 hit is
# only taken when the extra points over the horizon repay it, and every week
# is scored on its best XI plus captain under that week's fixtures (blanks,
# doubles and injury returns included).
MAX_FREE_TRANSFERS = int(os.environ.get('FPL_MAX_FREE_TRANSFERS', '5'))
HIT_COST = 4
# Each week counts a little less than the one before (projections further
# out are less certain), and free transfers still banked at the end are
# worth something — otherwise the plan would spend them for nothing in the
# last week.
PLANNER_DECAY = float(os.environ.get('FPL_PLANNER_DECAY', '0.9'))
PLANNER_FT_VALUE = float(os.environ.get('FPL_PLANNER_FT_VALUE', '1.5'))
PLANNER_BENCH_WEIGHT = 0.1
# The bar a move has to clear. A plan searches hundreds of players for the
# biggest projected gain, so the winner tends to be one the model has
# overrated. Each transfer has to gain PLANNER_MOVE_MIN over the weeks planned
# (on top of the value of rolling it), and a hit has to pay back its 4 points
# plus PLANNER_HIT_MARGIN. Used to choose moves, never in the points shown.
PLANNER_MOVE_MIN = float(os.environ.get('FPL_PLANNER_MOVE_MIN', '2'))
PLANNER_HIT_MARGIN = float(os.environ.get('FPL_PLANNER_HIT_MARGIN', '3'))
PLANNER_POOL = {'GKP': 8, 'DEF': 22, 'MID': 22, 'FWD': 14}


def _lp_var(prob, name, lo=0, hi=1, cat=None):
    """PuLP 3 / 4 compatible variable (see build_optimal_squad)."""
    cat = cat or pulp.LpBinary
    if hasattr(prob, 'add_variable'):
        return prob.add_variable(name, lo, hi, cat=cat)
    return pulp.LpVariable(name, lo, hi, cat)


def best_xi_points(proj_by_id, positions):
    """Best XI + captain for one week from {id: points}: (total, xi ids,
    captain id)."""
    players = [{'id': i, 'position': positions[i], 'proj': float(v)} for i, v in proj_by_id.items()]
    xi, _ = pick_best_xi(players)
    if not xi:
        return 0.0, [], None
    cap = max(xi, key=lambda q: q['proj'])
    return sum(q['proj'] for q in xi) + cap['proj'], [q['id'] for q in xi], cap['id']


def plan_transfers(proj, info, squad_ids, sell_price, bank, free_transfers, max_hits=2,
                   time_limit=20, keep_ids=(), avoid_ids=(), weights=None):
    """
    Best transfers for the gameweeks in `proj` (a DataFrame: one row per
    player id, one column per gameweek, projected points incl. availability
    and doubles/blanks). info: DataFrame indexed by id with position, team,
    price. squad_ids: the 15 you own; sell_price: {id: selling price} for
    them; bank in £m; free_transfers available for the first gameweek;
    max_hits: most -4s in any one week. keep_ids are never sold,
    avoid_ids never bought; weights ({id: factor}) tilt the objective only
    (rival mode), never the points reported.

    Maximises sum over weeks of decay^w x (XI points + captain + 0.1 x bench
    - 4 x hits), plus PLANNER_FT_VALUE per free transfer still banked, less
    PLANNER_MOVE_MIN per transfer and PLANNER_HIT_MARGIN per hit.
    Returns {'weeks': [...], 'status'} or None when no plan is possible.
    """
    gws = list(proj.columns)
    ids = list(proj.index)
    owned = set(int(i) for i in squad_ids)
    pos = info['position'].to_dict()
    team = info['team'].to_dict()
    price = info['price'].astype(float).to_dict()
    sp = {i: float(sell_price.get(i, price[i])) if i in owned else price[i] for i in ids}
    keep = {int(i) for i in keep_ids or ()} & owned
    avoid = {int(i) for i in avoid_ids or ()} - owned
    wt_i = {i: float((weights or {}).get(i, 1.0)) for i in ids}

    prob = pulp.LpProblem("FPL_Transfer_Plan", pulp.LpMaximize)
    x, s, c, buy, sell = {}, {}, {}, {}, {}
    for i in ids:
        for w in range(len(gws)):
            x[i, w] = _lp_var(prob, f"x_{i}_{w}")
            s[i, w] = _lp_var(prob, f"s_{i}_{w}")
            c[i, w] = _lp_var(prob, f"c_{i}_{w}")
            buy[i, w] = _lp_var(prob, f"b_{i}_{w}")
            sell[i, w] = _lp_var(prob, f"o_{i}_{w}")
    hits = {w: _lp_var(prob, f"h_{w}", 0, max_hits, pulp.LpInteger) for w in range(len(gws))}
    ft = {w: _lp_var(prob, f"ft_{w}", 0, MAX_FREE_TRANSFERS, pulp.LpContinuous)
          for w in range(len(gws) + 1)}
    money = {w: _lp_var(prob, f"bank_{w}", 0, 200, pulp.LpContinuous) for w in range(len(gws))}

    obj = []
    prob += ft[0] == min(max(int(free_transfers), 0), MAX_FREE_TRANSFERS)
    for w, g in enumerate(gws):
        pts = proj[g].to_dict()
        wt = PLANNER_DECAY ** w
        for i in ids:
            before = x[i, w - 1] if w else (1 if i in owned else 0)
            prob += x[i, w] == before + buy[i, w] - sell[i, w]
            prob += buy[i, w] + sell[i, w] <= 1
            if i in keep:
                prob += sell[i, w] == 0
            if i in avoid:
                prob += buy[i, w] == 0
            prob += s[i, w] <= x[i, w]
            prob += c[i, w] <= s[i, w]
            p = float(pts.get(i, 0.0) or 0.0)
            obj.append(wt * p * wt_i[i] * (s[i, w] + c[i, w] + PLANNER_BENCH_WEIGHT * (x[i, w] - s[i, w])))
        prob += pulp.lpSum(x[i, w] for i in ids) == 15
        prob += pulp.lpSum(s[i, w] for i in ids) == 11
        prob += pulp.lpSum(c[i, w] for i in ids) == 1
        for ps, quota, lo, hi in (('GKP', 2, 1, 1), ('DEF', 5, 3, 5), ('MID', 5, 2, 5), ('FWD', 3, 1, 3)):
            grp = [i for i in ids if pos[i] == ps]
            prob += pulp.lpSum(x[i, w] for i in grp) == quota
            prob += pulp.lpSum(s[i, w] for i in grp) >= lo
            prob += pulp.lpSum(s[i, w] for i in grp) <= hi
        for t in set(team.values()):
            prob += pulp.lpSum(x[i, w] for i in ids if team[i] == t) <= 3
        prev_bank = money[w - 1] if w else float(bank)
        prob += money[w] == (prev_bank + pulp.lpSum(sell[i, w] * sp[i] for i in ids)
                             - pulp.lpSum(buy[i, w] * price[i] for i in ids))
        n_in = pulp.lpSum(buy[i, w] for i in ids)
        # Hits cover whatever the free transfers don't; the unused free
        # transfers roll over, plus one new one, up to the cap. A week with
        # a hit has no unused free transfers (so a hit can't buy one).
        took_hit = _lp_var(prob, f"z_{w}")
        unused = ft[w] - n_in + hits[w]
        prob += unused >= 0
        prob += hits[w] <= max_hits * took_hit
        prob += unused <= MAX_FREE_TRANSFERS * (1 - took_hit)
        prob += ft[w + 1] <= unused + 1
        obj.append(-wt * HIT_COST * hits[w] - PLANNER_HIT_MARGIN * hits[w] - PLANNER_MOVE_MIN * n_in)
    obj.append(PLANNER_FT_VALUE * ft[len(gws)])
    prob += pulp.lpSum(obj)
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit, gapRel=0.002))
    status = pulp.LpStatus[prob.status]
    if status not in ('Optimal',) and (x[ids[0], 0].value() is None):
        return None

    v = lambda var: float(var.value() or 0.0)
    weeks = []
    for w, g in enumerate(gws):
        ins = [i for i in ids if v(buy[i, w]) > 0.5]
        outs = [i for i in ids if v(sell[i, w]) > 0.5]
        squad = [i for i in ids if v(x[i, w]) > 0.5]
        xi = [i for i in squad if v(s[i, w]) > 0.5]
        cap = next((i for i in xi if v(c[i, w]) > 0.5), None)
        pts = proj[g]
        weeks.append({'gw': g, 'in': ins, 'out': outs, 'hits': int(round(v(hits[w]))),
                      'ft_before': int(round(v(ft[w]))), 'squad': squad, 'xi': xi, 'captain': cap,
                      'points': float(sum(pts.get(i, 0) for i in xi) + (pts.get(cap, 0) if cap else 0)),
                      'bank': round(v(money[w]), 1)})
    return {'weeks': weeks, 'status': status, 'ft_end': int(round(v(ft[len(gws)])))}


def planner_pool(info, proj, squad_ids):
    """The players worth considering: the squad plus the best by horizon
    points (and by points per £m) in each position."""
    total = proj.sum(axis=1)
    per_m = total / info.loc[proj.index, 'price'].astype(float).clip(lower=3.5)
    keep = set(int(i) for i in squad_ids)
    posn = info.loc[proj.index, 'position']
    for ps, k in PLANNER_POOL.items():
        ids = posn[posn == ps].index
        keep |= set(total.loc[ids].nlargest(k).index)
        keep |= set(per_m.loc[ids].nlargest(max(k // 3, 3)).index)
    return [i for i in proj.index if i in keep]



# --- Rival mode ---------------------------------------------------------------
# On average, other managers' ownership doesn't change your expected points:
# what it changes is your SWING against them. Chasing, you want points they
# don't have (differentials); defending a lead, you want what they have. So
# when choosing who to BUY, a player every rival owns counts RIVAL_TILT less if
# you're chasing (and one no rival owns that much less if you're defending).
# It only ever marks players down, and never the ones you have, so it settles
# which of two good buys to make without inventing a reason to make one.
RIVAL_TILT = float(os.environ.get('FPL_RIVAL_TILT', '0.15'))


def league_strength(gap, gws_left):
    """How far (in projected points) to lean on rival ownership between close
    captains: more the bigger the gap is for the weeks left, never over 1."""
    z = float(gap) / (LEAGUE_GAP_SD_PER_GW * np.sqrt(max(gws_left, 1)))
    return CAPTAIN_TIEBREAK_PTS * float(np.clip(z, 0.25, 1.0))


def league_rivals(data, league_id, my_id, mode='auto'):
    """The managers that matter in a mini-league, or None: the nearest
    LEAGUE_TARGETS above you, or below you when you lead (or `mode` says to
    protect). {'league', 'posture', 'targets' [{'entry','name','gap'}], 'share'
    {player: 0-1 of them owning him}, 'snaps', 'gap' (to the leader, or the
    nearest chaser), 'gws_left'}."""
    cur = (data.get('current_gw') or {}).get('id')
    try:
        name, entries = fetch_league_standings(int(league_id))
    except (TypeError, ValueError):
        return None
    me = next((e for e in entries or [] if int(e['entry']) == int(my_id)), None)
    if not me or not cur:
        return None
    mine = float(me.get('total') or 0)
    others = [(float(e.get('total') or 0), e) for e in entries if e is not me]
    above = sorted([o for o in others if o[0] > mine], key=lambda o: o[0])
    below = sorted([o for o in others if o[0] <= mine], key=lambda o: -o[0])
    posture = mode if mode in ('chase', 'protect') else ('chase' if above else 'protect')
    pick = (above or below) if posture == 'chase' else (below or above)
    pick = pick[:LEAGUE_TARGETS]
    snaps = fetch_rival_snapshots([e for _, e in pick], cur)
    pick = [(t, e) for t, e in pick if e['entry'] in snaps]
    if not pick:
        return None
    owners = Counter(int(q['element']) for _, e in pick for q in snaps[e['entry']]['picks'])
    gap = (above[-1][0] - mine) if posture == 'chase' and above else abs(pick[0][0] - mine)
    return {'league': name, 'posture': posture, 'snaps': snaps, 'gap': gap, 'gws_left': max(38 - int(cur), 1),
            'targets': [{'entry': e['entry'], 'name': e['player_name'], 'gap': t - mine} for t, e in pick],
            'share': {i: n / len(pick) for i, n in owners.items()}}


def rival_weights(own_share, mode, owned, ids):
    """{player id: factor} for plan_transfers (see RIVAL_TILT), or None."""
    if mode not in ('chase', 'protect'):
        return None
    owned = {int(i) for i in owned}
    miss = lambda i: own_share.get(int(i), 0.0) if mode == 'chase' else 1.0 - own_share.get(int(i), 0.0)
    return {int(i): 1.0 if int(i) in owned else 1.0 - RIVAL_TILT * miss(i) for i in ids}


def choose_captain(ids, proj, rivals=None):
    """(captain, vice): the best projection, except that when chasing or
    protecting in a league, a near-tie goes to the pick fewer (or more) of the
    rivals that matter are likely to captain."""
    ids = [int(i) for i in ids]
    if not ids:
        return None, None
    score = {i: float(proj.get(i, 0.0)) for i in ids}
    if rivals:
        caps = Counter(_likely_captain(s, proj) for s in rivals['snaps'].values())
        n = max(len(rivals['snaps']), 1)
        k = league_strength(rivals['gap'], rivals['gws_left']) * (1 if rivals['posture'] == 'protect' else -1)
        score = {i: v + k * caps.get(i, 0) / n for i, v in score.items()}
    cap = max(ids, key=lambda i: score[i])
    rest = [i for i in ids if i != cap]
    return cap, max(rest, key=lambda i: float(proj.get(i, 0.0))) if rest else None


# --- Wildcard -----------------------------------------------------------------
# A wildcard is judged on WILDCARD_WEEKS gameweeks: the best 15 your selling
# value + bank can buy, held for the window (best XI and captain each week),
# against keeping your current 15. With bench_boost_week set, that week's
# bench counts in full, so the squad is built for a Wildcard -> Bench Boost
# combination.
WILDCARD_WEEKS = 6
# A wildcard is called worth playing when it gains at least this many points
# over the window against keeping your squad
WILDCARD_WORTH = float(os.environ.get('FPL_WILDCARD_WORTH', '8'))
# A double gameweek big enough to plan the Wildcard -> Bench Boost around:
# at least this many teams playing twice (a Wildcard squad holds 3 a club).
BIG_DOUBLE_TEAMS = int(os.environ.get('FPL_BIG_DOUBLE_TEAMS', '6'))


def wildcard_squad(proj, info, budget, bench_boost_week=None, time_limit=8):
    """Best squad for the window in `proj` (columns = gameweeks). Returns
    {'squad', 'weeks': [{'gw', 'xi', 'captain', 'points', 'bench'}]} or None."""
    gws = list(proj.columns)
    ids = list(proj.index)
    pos = info['position'].to_dict()
    team = info['team'].to_dict()
    price = info['price'].astype(float).to_dict()
    prob = pulp.LpProblem("FPL_Wildcard", pulp.LpMaximize)
    x = {i: _lp_var(prob, f"x_{i}") for i in ids}
    s = {(i, w): _lp_var(prob, f"s_{i}_{w}") for i in ids for w in range(len(gws))}
    c = {(i, w): _lp_var(prob, f"c_{i}_{w}") for i in ids for w in range(len(gws))}
    obj = []
    for w, g in enumerate(gws):
        pts = proj[g].to_dict()
        bench_w = 1.0 if g == bench_boost_week else PLANNER_BENCH_WEIGHT
        wt = PLANNER_DECAY ** w
        for i in ids:
            p = float(pts.get(i, 0.0) or 0.0)
            prob += s[i, w] <= x[i]
            prob += c[i, w] <= s[i, w]
            obj.append(wt * p * (s[i, w] + c[i, w] + bench_w * (x[i] - s[i, w])))
        prob += pulp.lpSum(s[i, w] for i in ids) == 11
        prob += pulp.lpSum(c[i, w] for i in ids) == 1
        for ps, lo, hi in (('GKP', 1, 1), ('DEF', 3, 5), ('MID', 2, 5), ('FWD', 1, 3)):
            grp = [i for i in ids if pos[i] == ps]
            prob += pulp.lpSum(s[i, w] for i in grp) >= lo
            prob += pulp.lpSum(s[i, w] for i in grp) <= hi
    for ps, quota in (('GKP', 2), ('DEF', 5), ('MID', 5), ('FWD', 3)):
        prob += pulp.lpSum(x[i] for i in ids if pos[i] == ps) == quota
    for t in set(team.values()):
        prob += pulp.lpSum(x[i] for i in ids if team[i] == t) <= 3
    prob += pulp.lpSum(x[i] * price[i] for i in ids) <= float(budget) + 1e-6
    prob += pulp.lpSum(obj)
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit, gapRel=0.01))
    if x[ids[0]].value() is None:
        return None
    v = lambda var: float(var.value() or 0.0)
    squad = [i for i in ids if v(x[i]) > 0.5]
    if len(squad) != 15:
        return None
    weeks = []
    for w, g in enumerate(gws):
        pts = proj[g]
        xi = [i for i in squad if v(s[i, w]) > 0.5]
        cap = next((i for i in xi if v(c[i, w]) > 0.5), None)
        weeks.append({'gw': g, 'xi': xi, 'captain': cap,
                      'points': float(sum(pts.get(i, 0) for i in xi) + (pts.get(cap, 0) if cap else 0)),
                      'bench': float(sum(pts.get(i, 0) for i in squad if i not in xi))})
    return {'squad': squad, 'weeks': weeks, 'spend': round(sum(price[i] for i in squad), 1)}


def analyse_wildcard(data, squad_ids, sell, bank, wc_weeks, bb_weeks, max_candidates=4):
    """Wildcard options for the coming weeks. wc_weeks: gameweeks the
    wildcard can be played (in range); bb_weeks: weeks the Bench Boost can.
    For each candidate week, the best squad (built for a Bench Boost the
    week after when that's possible) against keeping your 15. Returns a
    list of dicts, best first, or [] when nothing can be worked out."""
    cands = sorted(wc_weeks)[:max_candidates]
    if not cands:
        return []
    last = min(max(cands) + WILDCARD_WEEKS - 1, 38)
    all_gws = list(range(min(cands), last + 1))
    proj, info = planner_projections(data, all_gws, extra_ids=squad_ids)
    positions = info['position'].to_dict()
    owned = [i for i in squad_ids if i in proj.index]
    budget = sum(float(sell.get(i, info.at[i, 'price'] if i in info.index else 0)) for i in squad_ids) + float(bank)
    out = []
    for w in cands:
        gws = [g for g in range(w, min(w + WILDCARD_WEEKS, 39)) if g in proj.columns]
        sub = proj[gws]
        pool = planner_pool(info, sub, owned)
        bb = w + 1 if (w + 1) in bb_weeks and (w + 1) in gws else None
        res = wildcard_squad(sub.loc[pool], info.loc[pool], budget, bench_boost_week=bb)
        if not res:
            continue
        keep_weeks = [best_xi_points({i: sub.at[i, g] for i in owned}, positions) for g in gws]
        keep_total = sum(k[0] for k in keep_weeks)
        wc_total = sum(x['points'] for x in res['weeks'])
        cur_bench = None
        if bb:
            xi_ids = set(keep_weeks[1][1])
            cur_bench = float(sum(sub.at[i, bb] for i in owned if i not in xi_ids))
        out.append({'gw': w, 'gws': gws, 'gain': round(wc_total - keep_total, 1), 'squad': res['squad'],
                    'spend': res['spend'], 'budget': round(budget, 1),
                    'changes': len(set(res['squad']) - set(owned)),
                    'bb_week': bb, 'bb_bench': round(res['weeks'][1]['bench'], 1) if bb else None,
                    'bb_current': round(cur_bench, 1) if cur_bench is not None else None,
                    'weeks': res['weeks'], 'names': info['web_name'].to_dict(), 'positions': positions,
                    'clubs': info['team_name'].to_dict(), 'prices': info['price'].astype(float).to_dict()})
    out.sort(key=lambda r: -r['gain'])
    return out


def assign_chip_weeks(opts, optional=(), bonus=None):
    """Place a set's chips in different gameweeks (FPL allows one chip a
    week) for the most value overall.
    opts: {chip: {gw: value}}. Chips in `optional` may be left unplayed (worth 0).
    bonus(choice) adds value for a combination, e.g. a Bench Boost straight
    after a Wildcard built for it. Returns {chip: gw or None}."""
    keys = [k for k in opts if opts[k] or k in optional]
    # every week is tried (a set has at most ~19), so a pairing such as a
    # Bench Boost the week after a Wildcard is found even when that week is
    # poor for the chip on its own; best weeks first so ties keep them
    cands = [sorted(opts[k], key=lambda g: -opts[k][g]) + ([None] if k in optional else [])
             for k in keys]
    best, best_v = {}, -np.inf
    for weeks in itertools.product(*cands):
        used = [g for g in weeks if g is not None]
        if len(used) != len(set(used)):
            continue
        choice = dict(zip(keys, weeks))
        v = sum(opts[k][g] for k, g in choice.items() if g is not None) + (bonus(choice) if bonus else 0.0)
        if v > best_v + 1e-9:
            best, best_v = choice, v
    return best

# Home page table columns (used by callback)
home_value_cols = ['web_name', 'team_name', 'position', 'price', 'minutes', 'total_points', 'points_per_million',
                   'form', 'ownership']

# =============================================================================
# LAYOUT
# =============================================================================

# Threshold shorthands for layout copy (SEASON is populated by this point)
DEF_THR = SEASON['thresholds'].get('DEF', 10)
MID_THR = SEASON['thresholds'].get('MID', 12)

# Navigation: five sections, each holding a row of page tabs. Tab labels are
# short; each page's own heading carries its full name. A desktop rail and a
# phone bottom bar both switch section; the tabs switch page within it.
NAV_SECTIONS = [
    ('home', 'Home', [('home', 'Overview'), ('deadline', 'This week'), ('my-rank', 'My rank'),
                      ('model-lab', 'Model lab')]),
    ('team', 'My team', [('my-squad', 'My squad'), ('transfer-planner', 'Transfer planner'),
                         ('chip-planner', 'Chip planner'), ('squad-builder', 'Squad builder'),
                         ('rivals', 'Mini-league rivals')]),
    ('players', 'Players', [('projections', 'Projections'), ('captain', 'Captaincy'), ('differentials', 'Differentials'),
                            ('value', 'Value'), ('form', 'Form'), ('transfers', 'Transfer trends')]),
    ('fixtures', 'Fixtures', [('fixture-ticker', 'Ticker'), ('fixture-outlook', 'Outlook'),
                              ('fixtures', 'Difficulty'), ('matchups', 'Matchups')]),
    ('stats', 'Stats', [('xg', 'xG and xA'), ('underlying', 'Underlying'),
                        ('chance-quality', 'Chance quality'), ('shot-profiles', 'Shot profiles'),
                        ('cs', 'Clean sheets'), ('xcs', 'Expected clean sheets'), ('defcon-bonus', 'Defcon bonus'),
                        ('bonus-consistency', 'Defcon consistency'), ('defcon', 'Defcons')]),
]
SECTION_PAGES = {sec: [p for p, _ in pages] for sec, _, pages in NAV_SECTIONS}
PAGE_SECTION = {p: sec for sec, pages in SECTION_PAGES.items() for p in pages}


def _home_jump(label, page, cls='link-btn'):
    """A button that opens another page. Each page may appear only once on
    Home: the jump buttons are keyed by page, so a repeat would clash."""
    return html.Button(label, id={'type': 'home-jump', 'page': page}, n_clicks=0, className=cls)


def _page_heading(title, desc, how=None, extra=None, how_title="How it works"):
    """Title and one-line description at the top of a page (styled as .page-intro).
    Longer explanation folds away under `how`; `extra` (controls, legends) sits below
    the purple band."""
    kids = [html.H3(title), html.P(desc)]
    if how:
        kids.append(html.Details([html.Summary(how_title), *how], className='lab-how page-how'))
    intro = html.Div(kids, className='page-intro')
    return html.Div([intro, html.Div(list(extra), className='page-below')]) if extra else intro


def _field(label, control, cls='tp-field'):
    """One labelled control in a filter bar."""
    return html.Div([html.Label(label, className='f-label'), control], className=cls)


def _id_bar(page, *body):
    """Whose team a page is for. The boxes fold away once the app knows (see
    AUTO_LOAD); the summary says whose it is, with a way to change it."""
    return html.Details([
        html.Summary([html.Span("Your team", id=f'who-{page}', className='who'), html.Span("Change", className='chg')]),
        html.Div(list(body), className='idbar-body'),
    ], id=f'idbar-{page}', className='idbar', open=True)


def _filter_bar(*fields):
    """The same filter bar on every page."""
    return html.Div(list(fields), className='tp-controls filter-bar')


def _card(title, desc, *children, how=None, how_title="How to read this"):
    """Card with the standard heading and one-line description; longer
    explanation folded away in How to read this."""
    body = [html.Div([html.Div([html.H3(title), html.P(desc) if desc else None])], className='lab-card-head'),
            *children]
    if how:
        body.append(html.Details([html.Summary(how_title), *(how if isinstance(how, list) else [html.P(how)])],
                                 className='lab-how'))
    return html.Div(body, style=CARD_STYLE)


def _price_box(id_):
    """Max price to type in, e.g. 7.5; empty means any price."""
    return dcc.Input(id=id_, type='number', value=None, min=0, placeholder='Any', debounce=0.6,
                     inputMode='decimal', className='f-input')


def _table_polish(numeric_ids, hidden=()):
    """Player column stays put while you scroll sideways; numbers right-aligned in
    fixed-width digits; extra columns tucked behind 'Show more columns'."""
    return dict(
        fixed_columns={'headers': True, 'data': 1},
        style_table={'minWidth': '100%', 'overflowX': 'auto'},
        style_cell_conditional=[{'if': {'column_id': c}, 'textAlign': 'right'} for c in numeric_ids]
                               + [{'if': {'column_id': 'web_name'}, 'fontWeight': '600', 'minWidth': '120px'}],
        hidden_columns=list(hidden),
    )


def _mine_rows(name_col):
    """Table styles that pick out your own players (rows with mine = 1)."""
    return [{'if': {'filter_query': '{mine} = 1'}, 'backgroundColor': '#e9fbf2'},
            {'if': {'filter_query': '{mine} = 1', 'column_id': name_col}, 'boxShadow': 'inset 4px 0 0 #00c46a',
             'fontWeight': '700'}]


def _section_button(sec, label):
    return html.Button([html.Span(className=f'sec-ico ico-{sec}'), html.Span(label, className='sec-lbl')],
                       id=f'sec-{sec}', className='sec-btn active' if sec == 'home' else 'sec-btn',
                       n_clicks=0, title=label)


def _page_tabs():
    return html.Div(id='section-tabs', className='page-tabs', children=[
        html.Div(id=f'tabs-{sec}', className='tab-group',
                 style={'display': 'flex' if sec == 'home' else 'none'},
                 children=[html.Button(label, id=f'nav-{p}', n_clicks=0,
                                       className='tab active' if p == 'home' else 'tab')
                           for p, label in pages])
        for sec, _, pages in NAV_SECTIONS
    ])


# Pages whose content is rendered on demand: only when first opened, and
# again only if the underlying data has refreshed since. Everything else on
# the page (dropdowns, filters) still re-renders live as you change it.
LAZY_PAGES = [
    'home', 'deadline', 'defcon-bonus', 'bonus-consistency', 'defcon', 'xg', 'underlying',
    'value', 'form', 'cs', 'fixtures', 'fixture-ticker', 'fixture-outlook',
    'differentials', 'captain', 'transfers', 'model-lab', 'transfer-planner',
    'squad-builder', 'xcs', 'shot-profiles', 'matchups', 'chance-quality', 'projections', 'my-rank',
]


def _need_visit(visit):
    """Page callbacks bail until their page has actually been opened."""
    if not visit:
        raise PreventUpdate


app.layout = html.Div([
    # Interval + stores
    dcc.Interval(id='refresh-interval', interval=2 * 60 * 1000, n_intervals=0),
    dcc.Store(id='active-page', data='home'),
    dcc.Store(id='active-page-local'),
    # Lazy page rendering — see LAZY_PAGES / gate_page_renders below.
    dcc.Store(id='data-version'),
    dcc.Store(id='page-rendered', data={}),
    *[dcc.Store(id=f'visit-{p}') for p in LAZY_PAGES],
    dcc.Store(id='my-squad-store', data=None),
    # Your FPL team ID, remembered on this device and filled in on every page that asks
    dcc.Store(id='saved-team-id', storage_type='local'),
    dcc.Store(id='saved-league-id', storage_type='local'),
    dcc.Store(id='auto-loaded'), dcc.Store(id='mine-key'),
    dcc.Store(id='ft-set', storage_type='local'),      # free transfers you set yourself: {'gw', 'n'}
    dcc.Store(id='advice-log', storage_type='local'),
    dcc.Store(id='pending-transfers', storage_type='local'),

    # Header
    html.Div([
        html.Div([
            html.Div([
                html.Img(src="/assets/premier_league_logo.png", className='hdr-logo', alt=''),
                html.Div([
                    html.Div([
                        html.Span("FPL Analytics Hub", className='hdr-long'),
                        html.Span(f"FPL {SEASON['label']}", className='hdr-short'),
                    ], className='hdr-title'),
                ], className='hdr-name'),
            ], className='hdr-left'),
            html.Div([
                html.Div([
                    html.Span(id='gw-status-text', className='hdr-gw'),
                    html.Span(id='last-updated-text', className='hdr-updated'),
                ], className='hdr-texts'),
                # Home-screen app only (no Safari reload button there); CSS shows it
                html.Button('\u21bb', id='app-refresh-btn', n_clicks=0,
                            title='Refresh', **{'aria-label': 'Refresh'}),
            ], className='hdr-status'),
        ], className='hdr-row'),
    ], className='hdr'),

    # Body: section rail (bottom bar on phones) + content
    html.Div([

        html.Nav(id='sidebar', className='sidebar',
                 children=[_section_button(sec, label) for sec, label, _ in NAV_SECTIONS]),

        # Content area — all pages live here, show/hide via callback
        # Tab row sits above the scroller, so it never moves vertically
        html.Div(className='main-col', children=[
        _page_tabs(),
        html.Div(id='content-area', children=[

            # Carried-over-stats warning; populated by callback, empty in-season.
            # Must live INSIDE the content column — as a direct child of the
            # #app-body flex row it renders as a third column and shoves every
            # page off the right-hand edge of the viewport.
            html.Div(id='stale-stats-banner'),

            # =================================================================
            # SHOT INTELLIGENCE PAGES
            # =================================================================
            html.Div(id='page-shot-profiles', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Shot profiles',
                        "Where each team makes its chances and where it gives them away, from every non-penalty shot.",
                        how=[
                        html.P([
                            "Where each team creates its chances and where it gives them away, from every "
                            "non-penalty shot this season (Understat shot locations). The pitch maps show the "
                            "raw shots; the bars compare the team with the league average (",
                            html.Strong("100 = average"),
                            "), split into set pieces, crosses and open play by channel. Bars are shrunk "
                            "towards the league average until a team has enough matches, so early-season "
                            "extremes are damped rather than taken at face value."
                        ]),
                        ],
                    ),
                    html.Div(id='sp-status'),
                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Team", className='f-label'),
                                dcc.Dropdown(id='sp-team', options=[{'label': t, 'value': t} for t in sorted_teams],
                                             value=sorted_teams[0] if sorted_teams else None, clearable=False),
                            ], style={'flex': '1 1 200px', 'minWidth': '180px', 'padding': '0 10px 12px'}),
                            html.Div([
                                html.Label("Show", className='f-label'),
                                dcc.Dropdown(id='sp-show', clearable=False, value='all', options=[
                                    {'label': 'All shots', 'value': 'all'},
                                    {'label': 'On target', 'value': 'on_target'},
                                    {'label': 'Goals only', 'value': 'goals'},
                                    {'label': 'Big chances (xG 0.30+)', 'value': 'big'},
                                ]),
                            ], style={'flex': '1 1 180px', 'minWidth': '160px', 'padding': '0 10px 12px'}),
                            html.Div([
                                html.Label("Matches", className='f-label'),
                                dcc.Dropdown(id='sp-recent', clearable=False, value=0, options=[
                                    {'label': 'Whole season', 'value': 0},
                                    {'label': 'Last 10', 'value': 10},
                                    {'label': 'Last 5', 'value': 5},
                                    {'label': 'Last 3', 'value': 3},
                                ]),
                            ], style={'flex': '1 1 150px', 'minWidth': '140px', 'padding': '0 10px 12px'}),
                        ], className='tp-controls'),
                        html.Div([
                            html.Div([
                                html.Label("Routes", className='f-label'),
                                dcc.Checklist(id='sp-routes', value=['open', 'cross', 'sp'], inline=True,
                                              options=[{'label': ' Open play', 'value': 'open'},
                                                       {'label': ' Crosses', 'value': 'cross'},
                                                       {'label': ' Set pieces', 'value': 'sp'}],
                                              labelStyle={'marginRight': '16px'}),
                            ], style={'flex': '1 1 260px', 'padding': '0 10px 8px'}),
                            html.Div([
                                html.Label("Display", className='f-label'),
                                dcc.RadioItems(id='sp-display', value='shots', inline=True,
                                               options=[{'label': ' Individual shots', 'value': 'shots'},
                                                        {'label': ' Heatmap (xG per match)', 'value': 'heat'}],
                                               labelStyle={'marginRight': '16px'}),
                            ], style={'flex': '1 1 260px', 'padding': '0 10px 8px'}),
                        ], style={'display': 'flex', 'flexWrap': 'wrap'}),
                        html.P(id='sp-map-count', style={'color': COLORS['text_light'], 'fontSize': '13px',
                                                        'margin': '4px 10px 0'}),
                    ], style=CARD_STYLE),
                    html.Div([
                        html.Div([
                            html.H3("Where they create", style={'color': COLORS['primary'], 'marginBottom': '4px'}),
                            html.P("Their shots, attacking the goal at the top. Bigger = higher xG; stars are goals.",
                                   style={'color': COLORS['text_light'], 'fontSize': '13px'}),
                            dcc.Graph(id='sp-map-created', config={'displayModeBar': False}),
                        ], style={**CARD_STYLE, 'flex': '1 1 340px', 'minWidth': '300px'}),
                        html.Div([
                            html.H3("Where they concede", style={'color': COLORS['primary'], 'marginBottom': '4px'}),
                            html.P("Opponents' shots against them, into their goal at the top. "
                                   "Left/right are from the defending team's point of view.",
                                   style={'color': COLORS['text_light'], 'fontSize': '13px'}),
                            dcc.Graph(id='sp-map-conceded', config={'displayModeBar': False}),
                        ], style={**CARD_STYLE, 'flex': '1 1 340px', 'minWidth': '300px'}),
                    ], style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '20px'}),
                    html.Div([
                        html.Div([
                            html.H3("Attack profile", style={'color': COLORS['primary'], 'marginBottom': '4px'}),
                            html.P("xG created per match by route, vs league average (100). "
                                   "Above 100 = a strength.",
                                   style={'color': COLORS['text_light'], 'fontSize': '13px'}),
                            dcc.Graph(id='sp-bars-att', config={'displayModeBar': False}),
                        ], style={**CARD_STYLE, 'flex': '1 1 340px', 'minWidth': '300px'}),
                        html.Div([
                            html.H3("Defence profile", style={'color': COLORS['primary'], 'marginBottom': '4px'}),
                            html.P("xG conceded per match by route, vs league average (100). "
                                   "Above 100 = a weakness to target.",
                                   style={'color': COLORS['text_light'], 'fontSize': '13px'}),
                            dcc.Graph(id='sp-bars-def', config={'displayModeBar': False}),
                        ], style={**CARD_STYLE, 'flex': '1 1 340px', 'minWidth': '300px'}),
                    ], style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '20px'}),
                    html.Div([
                        html.H4("All teams", className='card-h'),
                        html.P("Raw per-match figures (not shrunk). Conceded-side splits are from the defending "
                               "team's point of view and cover open play only.", className='card-p'),
                        _table(
                            id='sp-team-table', data=[],
                            columns=[
                                {'name': 'Team', 'id': 'team'},
                                {'name': 'Matches', 'id': 'matches', 'type': 'numeric'},
                                {'name': 'npxG for/m', 'id': 'npxg_for_pm', 'type': 'numeric'},
                                {'name': 'npxG against/m', 'id': 'npxg_against_pm', 'type': 'numeric'},
                                {'name': 'Set-piece xG for/m', 'id': 'sp_for_pm', 'type': 'numeric'},
                                {'name': 'Set-piece xG against/m', 'id': 'sp_against_pm', 'type': 'numeric'},
                                {'name': 'Open-play xG from crosses %', 'id': 'cross_pct_for', 'type': 'numeric'},
                                {'name': 'xG from inside box %', 'id': 'box_pct_for', 'type': 'numeric'},
                                {'name': 'Conceded inside box %', 'id': 'box_pct_against', 'type': 'numeric'},
                                {'name': 'Conceded down their left %', 'id': 'conc_their_left_pct', 'type': 'numeric'},
                                {'name': 'Conceded central %', 'id': 'conc_centre_pct', 'type': 'numeric'},
                                {'name': 'Conceded down their right %', 'id': 'conc_their_right_pct', 'type': 'numeric'},
                            ],
                            sort_action='native', page_size=20,
                            sort_by=[{'column_id': 'npxg_against_pm', 'direction': 'desc'}],
                            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[{'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'}],
                        ),
                    ], style=CARD_STYLE),
                ], style={'padding': '20px 0'})
            ]),

            html.Div(id='page-matchups', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Matchups',
                        "Fixtures where one side's way of attacking suits the other side's weak spots.",
                        how=[
                        html.P([
                            "FDR and expected goals rate each fixture by overall strength. This asks a different "
                            "question: ", html.Strong("does this attack's style suit this defence's weaknesses?"),
                            " Each team's chances are split into set pieces, crosses and open play by channel, and "
                            "each defence's leaks the same way. ", html.Strong("Style fit"), " is how much more "
                            "(or less) xG the matchup should produce than strength alone suggests, e.g. a "
                            "cross-heavy attack meeting a defence that leaks crosses. The tag shows the biggest "
                            "single edge."
                        ]),
                        ],
                        extra=[
html.Div(id='mu-validation'),
                        ],
                    ),
                    html.Div(id='mu-status'),
                    html.Div([
                        html.Div([
                            html.Label("Gameweeks ahead", className='f-label'),
                            dcc.RadioItems(id='mu-gws', className='seg', value=4,
                                           options=[{'label': str(i), 'value': i} for i in range(1, 7)]),
                        ], className='tp-field tp-auto'),
                        html.Div([
                            html.Label("Position", className='f-label'),
                            dcc.Dropdown(id='mu-position', options=[{'label': 'All', 'value': 'All'}] +
                                         [{'label': p, 'value': p} for p in ['DEF', 'MID', 'FWD']],
                                         value='All', clearable=False),
                        ], className='tp-field tp-narrow'),
                        html.Div([
                            html.Label("Min. minutes", className='f-label'),
                            dcc.Input(id='mu-minutes', type='number', value=DEF_MINS_LO, min=0, step=50,
                                      className='f-input'),
                        ], className='tp-field tp-narrow'),
                    ], className='filter-bar tp-controls'),
                    html.Div([
                        html.H3("Style fit by fixture", style={'color': COLORS['primary'], 'marginBottom': '4px'}),
                        html.P("Green suits the attack, pink suits the defence. The tag is the biggest single edge. Tap a cell for the numbers.",
                               style={'color': COLORS['text_light'], 'fontSize': '13px'}),
                        html.Div(dcc.Graph(id='mu-heatmap', config={'displayModeBar': False}),
                                 className='chart-scroll'),
                    ], style=CARD_STYLE),
                    html.Div([
                        html.H4("Set-piece targets", className='card-h'),
                        html.P("Players involved in set pieces, facing defences that concede from them. An opponent index of 1.4 means 40% more than average.", className='card-p'),
                        _table(
                            id='mu-sp-table', data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'SP threat/90', 'id': 'sp_threat_90', 'type': 'numeric', 'format': {'specifier': '.3f'}},
                                {'name': 'Headers %', 'id': 'head_pct', 'type': 'numeric', 'format': {'specifier': '.0f'}},
                                {'name': 'SP chances made', 'id': 'sp_created', 'type': 'numeric'},
                                {'name': 'Fixtures (opp index)', 'id': 'fixtures'},
                                {'name': 'Horizon SP xGI', 'id': 'horizon', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native', page_size=15,
                            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[{'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'}],
                        ),
                    ], style=CARD_STYLE),
                    html.Div([
                        html.H4("Flank targets", className='card-h'),
                        html.P("Wide players whose side of the pitch is where their opponents leak chances.", className='card-p'),
                        _table(
                            id='mu-flank-table', data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Side', 'id': 'side_label'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'npxGI/90', 'id': 'xgi_90', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Shots down that side %', 'id': 'channel_pct', 'type': 'numeric', 'format': {'specifier': '.0f'}},
                                {'name': 'Fixtures (opp index)', 'id': 'fixtures'},
                                {'name': 'Flank edge %', 'id': 'edge_pct', 'type': 'numeric', 'format': {'specifier': '+.0f'}},
                                {'name': 'Horizon npxGI', 'id': 'horizon', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native', page_size=15,
                            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{edge_pct} >= 10', 'column_id': 'edge_pct'},
                                 'backgroundColor': '#e6fff2', 'fontWeight': '600'},
                                {'if': {'filter_query': '{edge_pct} <= -10', 'column_id': 'edge_pct'},
                                 'backgroundColor': '#fde8ef'},
                            ],
                        ),
                    ], style=CARD_STYLE),
                ], style={'padding': '20px 0'})
            ]),

            html.Div(id='page-chance-quality', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Chance quality',
                        "Who gets the best chances, not just the most: shot quality, box share and big chances.",
                        how=[
                        html.P([
                            "Two players with the same xG can get there very differently: lots of speculative long "
                            "shots, or a few chances from six yards. ", html.Strong("xG per shot"), ", box share and ",
                            html.Strong("big chances"), " (xG 0.30+) show who gets into the positions that produce "
                            "hauls; the creation columns show who sets them up, and how (crosses, set pieces). "
                            "Non-penalty throughout, so penalty takers aren't flattered."
                        ]),
                        ],
                    ),
                    html.Div(id='cq-status'),
                    html.Div([
                        html.Div([
                            html.Label("Position", className='f-label'),
                            dcc.Dropdown(id='cq-position', options=[{'label': 'All', 'value': 'All'}] +
                                         [{'label': p, 'value': p} for p in ['DEF', 'MID', 'FWD']],
                                         value='All', clearable=False),
                        ], className='tp-field tp-narrow'),
                        html.Div([
                            html.Label("Team", className='f-label'),
                            dcc.Dropdown(id='cq-team', options=[{'label': 'All', 'value': 'All'}] +
                                         [{'label': t, 'value': t} for t in sorted_teams],
                                         value='All', clearable=False),
                        ], className='tp-field tp-narrow'),
                        html.Div([
                            html.Label("Min. minutes", className='f-label'),
                            dcc.Input(id='cq-minutes', type='number', value=DEF_MINS_LO, min=0, step=50,
                                      className='f-input'),
                        ], className='tp-field tp-narrow'),
                    ], style={**CARD_STYLE, 'display': 'flex', 'flexWrap': 'wrap', 'gap': '14px 18px', 'alignItems': 'flex-end'}),
                    html.Div([
                        html.H3("Quality against volume", style={'color': COLORS['primary'], 'marginBottom': '4px'}),
                        html.P("Top right shoot often and from good positions. Bottom right shoot often from poor ones. Bigger dots have more xG.",
                               style={'color': COLORS['text_light'], 'fontSize': '13px'}),
                        dcc.Graph(id='cq-scatter', config={'displayModeBar': False}),
                    ], style=CARD_STYLE),
                    html.Div([
                        html.H4("Every player", className='card-h'),
                        _table(
                            id='cq-table', data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Mins', 'id': 'minutes', 'type': 'numeric', 'format': {'specifier': ','}},
                                {'name': 'Shots/90', 'id': 'shots_90', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'npxG/90', 'id': 'npxg_90', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'xG/shot', 'id': 'xg_per_shot', 'type': 'numeric', 'format': {'specifier': '.3f'}},
                                {'name': 'Box %', 'id': 'box_pct', 'type': 'numeric', 'format': {'specifier': '.0f'}},
                                {'name': 'Big chances/90', 'id': 'big_90', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Headers %', 'id': 'head_pct', 'type': 'numeric', 'format': {'specifier': '.0f'}},
                                {'name': 'Chances made/90', 'id': 'chances_90', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'xA/90', 'id': 'xa_90', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'From crosses %', 'id': 'cross_pct', 'type': 'numeric', 'format': {'specifier': '.0f'}},
                                {'name': 'SP threat/90', 'id': 'sp_threat_90', 'type': 'numeric', 'format': {'specifier': '.3f'}},
                                {'name': 'Side', 'id': 'side_label'},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native', page_size=20,
                            sort_by=[{'column_id': 'npxg_90', 'direction': 'desc'}],
                            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[{'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'}],
                        ),
                    ], style=CARD_STYLE),
                ], style={'padding': '20px 0'})
            ]),

            # HOME PAGE
            html.Div(id='page-home', style={'display': 'block'}, children=[
                html.Div([
                    html.Div([
                        html.Div(id='home-title'),
                        html.Div(id='home-week'),
                        html.Div([
                            html.P("Add your team ID to see your transfer, captain and mini-leagues here every week.",
                                   className='hh-say'),
                            html.Div([
                                _field('FPL team ID', dcc.Input(id='home-team-id', type='number', debounce=True,
                                                                inputMode='numeric', placeholder='e.g. 1234567',
                                                                className='f-input'), cls='tp-field tp-id'),
                                dcc.Input(id='home-league-id', type='number', style={'display': 'none'}),
                            ], className='tp-controls'),
                        ], id='home-setup', style={'display': 'none'}),
                        html.Div([
                            _home_jump("Full instructions", 'deadline', 'home-action primary'),
                            _home_jump("Plan transfers", 'transfer-planner', 'home-action'),
                            _home_jump("My squad", 'my-squad', 'home-action'),
                            _home_jump("Find differentials", 'differentials', 'home-action'),
                        ], className='home-actions'),
                    ], className='hh-left'),
                    html.Div(id='home-pitch', className='hh-right'),
                ], className='home-hero'),
                html.Div([
                    dcc.RadioItems(id='home-league-pick', options=[], className='lg-pick', style={'display': 'none'}),
                    html.Div(id='home-league'),
                ], className='hl-wrap'),
                dcc.Interval(id='home-poll', interval=2500, disabled=True),
                html.Div(id='home-content'),
            ]),

            # MY RANK PAGE
            html.Div(id='page-my-rank', style={'display': 'none'}, children=[
                _page_heading(
                    "My rank",
                    "Your overall rank, the next milestones above you and the managers around you."),
                html.Div([
                    html.Div([
                        html.Div([
                            html.Label("FPL team ID", className='f-label'),
                            dcc.Input(id='mr-team-id', type='number', placeholder='e.g. 1234567', debounce=True,
                                      inputMode='numeric', className='f-input'),
                        ], className='tp-field tp-id'),
                        html.Div([
                            html.Label("Compare with a rank",
                                       className='f-label'),
                            dcc.Input(id='mr-target', type='number', placeholder='e.g. 100000', min=1, step=1,
                                      debounce=True, inputMode='numeric', className='f-input'),
                        ], className='tp-field tp-id'),
                        html.Div([
                            html.Button("Show my rank", id='mr-go', n_clicks=0, className='tp-go',
                                        style={'backgroundColor': COLORS['primary'], 'color': 'white',
                                               'border': 'none', 'padding': '11px 22px', 'fontSize': '15px',
                                               'cursor': 'pointer', 'width': '100%'}),
                        ], className='tp-field tp-auto'),
                    ], className='tp-controls'),
                ], style=CARD_STYLE),
                dcc.Loading(html.Div(id='mr-spin'), type='circle', color=COLORS['primary']),
                html.Div(id='mr-content'),
                dcc.Interval(id='mr-tick', interval=2 * 60 * 1000, n_intervals=0),
                dcc.Store(id='mr-tick-ok'),
            ]),

            # DEFCON BONUS PAGE
            html.Div(id='page-defcon-bonus', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Defcon bonus',
                        f"Defenders earn 2 bonus points for {DEF_THR}+ defensive contributions in a match; midfielders and forwards for {MID_THR}+.",
                    ),

                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Position",
                                           className='f-label'),
                                dcc.Dropdown(id='bonus-position', options=[{'label': 'All', 'value': 'All'}] +
                                                                          [{'label': p, 'value': p} for p in
                                                                           ['DEF', 'MID', 'FWD']], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Team",
                                           className='f-label'),
                                dcc.Dropdown(id='bonus-team', options=[{'label': 'All', 'value': 'All'}] +
                                                                      [{'label': t, 'value': t} for t in
                                                                       sorted(df['team_name'].unique())], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Max price (£m)",
                                           className='f-label'),
                                _price_box('bonus-price')
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Min. minutes",
                                           className='f-label'),
                                dcc.Input(id='bonus-minutes', type='number', value=DEF_MINS_HI, min=0, step=10, debounce=True,
                                          className='f-input')
                            ], className='tp-field'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    html.Div([
                        html.H3("Defcons per 90, by price",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P(
                            "Above their line, a player earns the bonus in an average match.",
                            style={'color': COLORS['text_light']}),
                        dcc.Graph(id='bonus-scatter', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H3("Furthest above the threshold",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P(
                            f"How far above or below their position threshold (DEF: {DEF_THR}, MID/FWD: {MID_THR}) each player averages.",
                            style={'color': COLORS['text_light']}),
                        dcc.Graph(id='bonus-bar', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Every player", className='card-h'),
                        _table(
                            id='bonus-table',
                            data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Mins', 'id': 'minutes', 'type': 'numeric', 'format': {'specifier': ','}},
                                {'name': 'Defcon', 'id': 'defcon', 'type': 'numeric'},
                                {'name': 'Defcon/90', 'id': 'defcon_per_90', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'v bonus', 'id': 'defcon_vs_bonus', 'type': 'numeric',
                                 'format': {'specifier': '+.2f'}},
                                {'name': '% of target', 'id': 'bonus_rate', 'type': 'numeric',
                                 'format': {'specifier': '.0f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native',
                            page_size=20,
                            style_cell=TABLE_STYLE_CELL,
                            style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{defcon_vs_bonus} >= 0', 'column_id': 'defcon_vs_bonus'},
                                 'backgroundColor': '#e6fff2'},
                                {'if': {'filter_query': '{defcon_vs_bonus} < 0', 'column_id': 'defcon_vs_bonus'},
                                 'backgroundColor': '#fde8ef'}
                            ]
                        )
                    ], style=CARD_STYLE)
                ], style={'padding': '20px 0'})
            ]),

            # BONUS CONSISTENCY TAB
            # BONUS CONSISTENCY PAGE
            html.Div(id='page-bonus-consistency', style={'display': 'none'}, children=[
                html.Div([
                    # Explanation Card
                    _page_heading('Defcon consistency',
                        "How often each player actually hits the defcon threshold in a match (games of 60+ minutes only).",
                        how=[
                        html.P([
                            "This shows how ", html.Strong("consistently"),
                            f" players hit their defcon bonus threshold in individual matches. ",
                            "A player averaging the threshold per 90 minutes might be inconsistent (20 one week, 0 the next) vs someone who reliably hits it most games."
                        ]),
                        ],
                    ),

                    # Filters
                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Position",
                                           className='f-label'),
                                dcc.Dropdown(id='consistency-position', options=[{'label': 'All', 'value': 'All'}] +
                                                                                [{'label': p, 'value': p} for p in
                                                                                 ['DEF', 'MID', 'FWD']], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Team",
                                           className='f-label'),
                                dcc.Dropdown(id='consistency-team', options=[{'label': 'All', 'value': 'All'}] +
                                                                            [{'label': t, 'value': t} for t in
                                                                             sorted(df['team_name'].unique())],
                                             value='All', clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Max price (£m)",
                                           className='f-label'),
                                _price_box('consistency-price')
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Min. games",
                                           className='f-label'),
                                dcc.Input(id='consistency-games', type='number', value=DEF_MIN_GAMES, min=1, step=1,
                                          className='f-input')
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Min. minutes",
                                           className='f-label'),
                                dcc.Input(id='consistency-minutes', type='number', value=DEF_MINS_LO, min=0, step=10, debounce=True,
                                          className='f-input')
                            ], className='tp-field'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    # Chart - Hit Rate Distribution
                    html.Div([
                        html.H3("Most reliable for the bonus", className='card-h'),
                        html.P(
                            f"How often, in % of appearances, the player hit their bonus threshold "
                            f"(DEF: {DEF_THR}+, MID/FWD: {MID_THR}+).", className='card-p'),
                        dcc.Graph(id='consistency-bar', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    # Scatter - Hit Rate vs Avg Defcon
                    html.Div([
                        html.H3("Reliability against average output",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P(
                            "Top right is the best place to be: high output, and often enough to rely on.",
                            style={'color': COLORS['text_light']}),
                        dcc.Graph(id='consistency-scatter', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    # Table
                    html.Div([
                        html.H4("Every player",
                                style={'color': COLORS['primary'], 'marginBottom': '16px'}),
                        _table(
                            id='consistency-table',
                            data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Mins', 'id': 'minutes', 'type': 'numeric', 'format': {'specifier': ','}},
                                {'name': 'Apps', 'id': 'qualifying_games', 'type': 'numeric'},
                                {'name': '60+ mins', 'id': 'starts_60', 'type': 'numeric'},
                                {'name': 'Bonus games', 'id': 'bonus_games', 'type': 'numeric'},
                                {'name': 'Hit rate %', 'id': 'hit_rate', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Avg defcon', 'id': 'avg_defcon_qualifying', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Max', 'id': 'max_defcon_game', 'type': 'numeric'},
                                {'name': 'Min', 'id': 'min_defcon_game', 'type': 'numeric'},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native',
                            page_size=20,
                            style_cell=TABLE_STYLE_CELL,
                            style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{hit_rate} >= 50', 'column_id': 'hit_rate'},
                                 'backgroundColor': '#e6fff2'},
                                {'if': {'filter_query': '{hit_rate} >= 25 && {hit_rate} < 50', 'column_id': 'hit_rate'},
                                 'backgroundColor': '#fff8e1'},
                                {'if': {'filter_query': '{hit_rate} < 25', 'column_id': 'hit_rate'},
                                 'backgroundColor': '#fde8ef'}
                            ]
                        )
                    ], style=CARD_STYLE)
                ], style={'padding': '20px 0'})
            ]),

            # DEFENSIVE CONTRIBUTIONS TAB
            # DEFCONS PAGE
            html.Div(id='page-defcon', style={'display': 'none'}, children=[
                _page_heading('Defcons',
                              'Tackles, blocks, clearances and recoveries, against what you would expect.'),
                html.Div([
                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Position",
                                           className='f-label'),
                                dcc.Dropdown(id='defcon-position', options=[{'label': 'All', 'value': 'All'}] +
                                                                           [{'label': p, 'value': p} for p in
                                                                            ['DEF', 'MID', 'FWD']], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Team",
                                           className='f-label'),
                                dcc.Dropdown(id='defcon-team', options=[{'label': 'All', 'value': 'All'}] +
                                                                       [{'label': t, 'value': t} for t in
                                                                        sorted(df['team_name'].unique())], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Max price (£m)",
                                           className='f-label'),
                                _price_box('defcon-price')
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Min. minutes",
                                           className='f-label'),
                                dcc.Input(id='defcon-minutes', type='number', value=DEF_MINS_LO, min=0, step=10, debounce=True,
                                          className='f-input')
                            ], className='tp-field'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    html.Div([
                        html.H3("Actual against expected",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P("Players above the diagonal are outperforming expectations.",
                               style={'color': COLORS['text_light']}),
                        dcc.Graph(id='defcon-scatter', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Every player",
                                style={'color': COLORS['primary'], 'marginBottom': '16px'}),
                        _table(
                            id='defcon-table',
                            data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Mins', 'id': 'minutes', 'type': 'numeric', 'format': {'specifier': ','}},
                                {'name': 'Defcon', 'id': 'defcon', 'type': 'numeric'},
                                {'name': 'Defcon/90', 'id': 'defcon_per_90', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'xDefcon', 'id': 'expected_defcon', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Diff', 'id': 'defcon_diff', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native',
                            page_size=15,
                            style_cell=TABLE_STYLE_CELL,
                            style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{defcon_diff} > 0', 'column_id': 'defcon_diff'},
                                 'backgroundColor': '#e6fff2'},
                                {'if': {'filter_query': '{defcon_diff} < 0', 'column_id': 'defcon_diff'},
                                 'backgroundColor': '#fde8ef'}
                            ]
                        )
                    ], style=CARD_STYLE)
                ], style={'padding': '20px 0'})
            ]),

            # XG TAB
            # XG PAGE
            html.Div(id='page-xg', style={'display': 'none'}, children=[
                _page_heading('xG and xA',
                              'Who keeps getting into scoring positions, and who is due a goal.'),
                html.Div([
                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Position",
                                           className='f-label'),
                                dcc.Dropdown(id='xg-position', options=[{'label': 'All', 'value': 'All'}] +
                                                                       [{'label': p, 'value': p} for p in
                                                                        ['GKP', 'DEF', 'MID', 'FWD']], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Team",
                                           className='f-label'),
                                dcc.Dropdown(id='xg-team', options=[{'label': 'All', 'value': 'All'}] +
                                                                   [{'label': t, 'value': t} for t in
                                                                    sorted(df['team_name'].unique())], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Max price (£m)",
                                           className='f-label'),
                                _price_box('xg-price')
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Min. minutes",
                                           className='f-label'),
                                dcc.Input(id='xg-minutes', type='number', value=DEF_MINS_LO, min=0, step=10, debounce=True,
                                          className='f-input')
                            ], className='tp-field'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    html.Div([
                        html.H3("Goals against expected goals",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P("Above the line: scoring more than their chances deserve. Below it: goals may be coming.",
                               style={'color': COLORS['text_light']}),
                        dcc.Graph(id='xg-scatter', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Every player", className='card-h'),
                        _table(
                            id='xg-table',
                            data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Goals', 'id': 'goals_scored', 'type': 'numeric'},
                                {'name': 'xG', 'id': 'expected_goals', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'xG diff', 'id': 'xg_diff', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Assists', 'id': 'assists', 'type': 'numeric'},
                                {'name': 'xA', 'id': 'expected_assists', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'xA diff', 'id': 'xa_diff', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native',
                            page_size=15,
                            style_cell=TABLE_STYLE_CELL,
                            style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{xg_diff} < -1', 'column_id': 'xg_diff'},
                                 'backgroundColor': "#FFEBEE"},
                                {'if': {'filter_query': '{xg_diff} >= -1 && {xg_diff} <= 1', 'column_id': 'xg_diff'},
                                 'backgroundColor': 'transparent'},
                                {'if': {'filter_query': '{xg_diff} > 1', 'column_id': 'xg_diff'},
                                 'backgroundColor': '#e6fff2'}
                            ]
                        )
                    ], style=CARD_STYLE)
                ], style={'padding': '20px 0'})
            ]),

            # UNDERLYING NUMBERS TAB
            # UNDERLYING NUMBERS PAGE
            html.Div(id='page-underlying', style={'display': 'none'}, children=[
                _page_heading("Underlying",
                              "Chance quality per 90 minutes: a steadier guide to future points than goals and assists so far."),
                _filter_bar(
                    _field("Position", dcc.Dropdown(id='under-position', options=[{'label': 'All', 'value': 'All'}] +
                           [{'label': p, 'value': p} for p in ['GKP', 'DEF', 'MID', 'FWD']], value='All', clearable=False)),
                    _field("Team", dcc.Dropdown(id='under-team', options=[{'label': 'All', 'value': 'All'}] +
                           [{'label': t, 'value': t} for t in sorted(df['team_name'].unique())], value='All', clearable=False)),
                    _field("Max price (£m)", _price_box('under-price')),
                    _field("Min. minutes", dcc.Input(id='under-minutes', type='number', value=DEF_MINS_HI, min=0, step=10,
                                                    debounce=True, inputMode='numeric', className='f-input'), 'tp-field tp-narrow'),
                ),
                _card("Goal involvements: actual v expected", "Per 90 minutes. Below the line: scoring less than their chances suggest.",
                      dcc.Graph(id='under-scatter', config={'displayModeBar': False}),
                      how=[html.P("Goals and assists are noisy: a player can blank for weeks, then score three. Expected "
                                  "goals (xG) and assists (xA) measure the quality and number of chances he's involved in, "
                                  "which predicts future points better."),
                           html.P("A gap between actual and expected over a few hundred minutes is mostly luck, so treat "
                                  "it as a hint, not a promise of a turnaround. Penalties count in xG, which flatters "
                                  "penalty takers.")]),
                _card("Scouting report", "Top 50 by expected goal involvements per 90. Tap a heading to sort; on a phone, swipe sideways for more.",
                      _table(
                          id='under-table', data=[],
                          columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}, 'hideable': True},
                                {'name': 'Mins', 'id': 'minutes', 'type': 'numeric', 'format': {'specifier': ','}, 'hideable': True},
                                {'name': 'xGI/90', 'id': 'xgi_per_90', 'type': 'numeric', 'format': {'specifier': '.2f'}, 'hideable': True},
                                {'name': 'GI/90', 'id': 'gi_per_90', 'type': 'numeric', 'format': {'specifier': '.2f'}, 'hideable': True},
                                {'name': 'GI v xGI', 'id': 'xgi_diff_per_90', 'type': 'numeric', 'format': {'specifier': '+.2f'}, 'hideable': True},
                                {'name': 'xG/90', 'id': 'xg_per_90', 'type': 'numeric', 'format': {'specifier': '.2f'}, 'hideable': True},
                                {'name': 'xA/90', 'id': 'xa_per_90', 'type': 'numeric', 'format': {'specifier': '.2f'}, 'hideable': True},
                                {'name': 'Threat/90', 'id': 'threat_per_90', 'type': 'numeric', 'format': {'specifier': '.0f'}, 'hideable': True},
                                {'name': 'Create/90', 'id': 'creativity_per_90', 'type': 'numeric', 'format': {'specifier': '.0f'}, 'hideable': True},
                                {'name': 'ICT/90', 'id': 'ict_per_90', 'type': 'numeric', 'format': {'specifier': '.1f'}, 'hideable': True},
                                {'name': 'BPS/90', 'id': 'bps_per_90', 'type': 'numeric', 'format': {'specifier': '.1f'}, 'hideable': True},
                                {'name': 'Form', 'id': 'form', 'type': 'numeric', 'format': {'specifier': '.1f'}, 'hideable': True},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}, 'hideable': True}
                          ],
                          sort_action='native', page_size=20,
                          style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
                          style_data_conditional=[
                              {'if': {'filter_query': '{xgi_diff_per_90} < 0.00', 'column_id': 'xgi_diff_per_90'},
                               'color': '#b3261e', 'fontWeight': '700'},
                              {'if': {'filter_query': '{xgi_diff_per_90} > 0.00', 'column_id': 'xgi_diff_per_90'},
                               'color': '#0b7a4d', 'fontWeight': '700'},
                          ],
                          **_table_polish(['price', 'minutes', 'xgi_per_90', 'gi_per_90', 'xgi_diff_per_90', 'xg_per_90', 'xa_per_90', 'threat_per_90', 'creativity_per_90', 'ict_per_90', 'bps_per_90', 'form', 'ownership'], hidden=['threat_per_90', 'creativity_per_90', 'ict_per_90', 'bps_per_90']))),
            ]),

            # VALUE TAB
            # VALUE PAGE
            html.Div(id='page-value', style={'display': 'none'}, children=[
                _page_heading('Value', 'Points returned for every £1m spent, to find players worth their price.'),
                _filter_bar(
                    _field("Position", dcc.Dropdown(id='value-position', options=[{'label': 'All', 'value': 'All'}] +
                           [{'label': p, 'value': p} for p in ['GKP', 'DEF', 'MID', 'FWD']], value='All', clearable=False)),
                    _field("Team", dcc.Dropdown(id='value-team', options=[{'label': 'All', 'value': 'All'}] +
                           [{'label': t, 'value': t} for t in sorted(df['team_name'].unique())], value='All', clearable=False)),
                    _field("Max price (£m)", _price_box('value-price')),
                    _field("Min. minutes", dcc.Input(id='value-minutes', type='number', value=DEF_MINS_LO, min=0, step=10,
                                                    debounce=True, inputMode='numeric', className='f-input'), 'tp-field tp-narrow'),
                ),
                _card("Points v price", "Points so far against price: the higher a dot sits for its price, the better the value.", dcc.Graph(id='value-scatter', config={'displayModeBar': False})),
                _card("Best value picks", "Sorted by points per £1m. Tap a heading to sort; on a phone, swipe sideways for more.",
                      _table(
                          id='value-table', data=[],
                          columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Points', 'id': 'total_points', 'type': 'numeric'},
                                {'name': 'Pts/£m', 'id': 'points_per_million', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Form', 'id': 'form', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}}
                          ],
                          sort_action='native', page_size=15,
                          style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
                          **_table_polish(['price', 'total_points', 'points_per_million', 'form', 'ownership']))),
            ]),
            # FORM TAB
            # FORM PAGE
            html.Div(id='page-form', style={'display': 'none'}, children=[
                _page_heading('Form',
                              'Who is scoring above or below their season average right now.'),
                html.Div([
                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Position",
                                           className='f-label'),
                                dcc.Dropdown(id='form-position', options=[{'label': 'All', 'value': 'All'}] +
                                                                         [{'label': p, 'value': p} for p in
                                                                          ['GKP', 'DEF', 'MID', 'FWD']], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Team",
                                           className='f-label'),
                                dcc.Dropdown(id='form-team', options=[{'label': 'All', 'value': 'All'}] +
                                                                     [{'label': t, 'value': t} for t in
                                                                      sorted(df['team_name'].unique())], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Max price (£m)",
                                           className='f-label'),
                                _price_box('form-price')
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Min. minutes",
                                           className='f-label'),
                                dcc.Input(id='form-minutes', type='number', value=DEF_MINS_LO, min=0, step=10, debounce=True,
                                          className='f-input')
                            ], className='tp-field'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    html.Div([
                        html.H3("Furthest above their average", className='card-h'),
                        html.P("Points a game lately, minus their season average.", className='card-p'),
                        dcc.Graph(id='form-chart', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Every player", className='card-h'),
                        _table(
                            id='form-table',
                            data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Form', 'id': 'form', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Season PPG', 'id': 'ppg', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Form diff', 'id': 'form_vs_season', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'True xGI/90', 'id': 'adj_xgi90', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'Sched', 'id': 'sched_factor', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native',
                            page_size=15,
                            style_cell=TABLE_STYLE_CELL,
                            style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{form_vs_season} > 1', 'column_id': 'form_vs_season'},
                                 'backgroundColor': '#e6fff2'},
                                {'if': {'filter_query': '{form_vs_season} < -1', 'column_id': 'form_vs_season'},
                                 'backgroundColor': '#fde8ef'}
                            ]
                        )
                    ], style=CARD_STYLE)
                ], style={'padding': '20px 0'})
            ]),

            # CLEAN SHEETS TAB
            # CLEAN SHEETS PAGE
            html.Div(id='page-cs', style={'display': 'none'}, children=[
                _page_heading('Clean sheets',
                              'Which defences keep clean sheets, and how many they concede per 90.'),
                html.Div([
                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Position",
                                           className='f-label'),
                                dcc.Dropdown(id='cs-position', options=[{'label': 'All', 'value': 'All'}] +
                                                                       [{'label': p, 'value': p} for p in
                                                                        ['GKP', 'DEF']], value='All', clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Team",
                                           className='f-label'),
                                dcc.Dropdown(id='cs-team', options=[{'label': 'All', 'value': 'All'}] +
                                                                   [{'label': t, 'value': t} for t in
                                                                    sorted(df['team_name'].unique())], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Max price (£m)",
                                           className='f-label'),
                                _price_box('cs-price')
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Min. minutes",
                                           className='f-label'),
                                dcc.Input(id='cs-minutes', type='number', value=DEF_MINS_LO, min=0, step=10, debounce=True,
                                          className='f-input')
                            ], className='tp-field'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    html.Div([
                        html.H3("Clean sheets against goals conceded",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P("The best defences sit top left: plenty of clean sheets, few goals conceded.",
                               style={'color': COLORS['text_light']}),
                        dcc.Graph(id='cs-chart', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Every player", className='card-h'),
                        _table(
                            id='cs-table',
                            data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Mins', 'id': 'minutes', 'type': 'numeric', 'format': {'specifier': ','}},
                                {'name': 'CS', 'id': 'clean_sheets', 'type': 'numeric'},
                                {'name': 'CS/90', 'id': 'cs_per_90', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'GC', 'id': 'goals_conceded', 'type': 'numeric'},
                                {'name': 'GC/90', 'id': 'gc_per_90', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native',
                            page_size=15,
                            style_cell=TABLE_STYLE_CELL,
                            style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[{'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'}]
                        )
                    ], style=CARD_STYLE)
                ], style={'padding': '20px 0'})
            ]),

            # FIXTURE TICKER TAB
            # FIXTURE TICKER PAGE
            html.Div(id='page-fixture-outlook', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Fixture outlook',
                        "Expected goals scored and clean-sheet chances for every team's coming fixtures.",
                        how=[
                        html.P([
                            "FDR asks ", html.Strong("how difficult is this opponent"), ". This looks ",
                            html.Strong("at what this team could actually produce in this fixture"),
                            " \u2014 which for a weak side is a very different question. A "
                            "promoted team at home to a poor defence is a green cell on FDR and "
                            "still a low-scoring fixture here, because their own attack rating "
                            "holds the number down.",
                        ]),
                        html.P([
                            html.Strong("Attack"), " shows expected goals scored per fixture. ",
                            html.Strong("Defence"), " shows clean-sheet probability. They are "
                            "separate because they diverge \u2014 a run against three low-scoring "
                            "sides is good for your defenders and poor for your forwards, and one "
                            "number cannot say that. Totals sum across the window, so a blank "
                            "contributes nothing and a double contributes an extra fixture.",
                        ]),
                        ],
                    ),

                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Gameweeks to show",
                                           className='f-label'),
                                dcc.Input(id='fo-gws', type='number', value=6, min=1, max=38, step=1,
                                          debounce=True, className='f-input'),
                                html.Div("Type any number from 1 to 38",
                                         style={'color': COLORS['text_light'], 'fontSize': '12px',
                                                'marginTop': '4px'}),
                            ], className='tp-field'),
                            html.Div([
                                html.Label("View",
                                           className='f-label'),
                                dcc.Dropdown(id='fo-view', clearable=False, value='attack',
                                             options=[{'label': ' Attack (expected goals)', 'value': 'attack'},
                                                      {'label': ' Defence (clean sheet %)', 'value': 'defence'}]),
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Based on", className='f-label'),
                                dcc.RadioItems(id='fo-basis', className='seg', value='all',
                                               persistence=True, persistence_type='local',
                                               options=[{'label': 'All data', 'value': 'all'},
                                                        {'label': "This season's xG", 'value': 'season'}]),
                                html.Div("All data: this season's xG, bookmaker prices and FPL's own "
                                         "ratings, as used across the app. This season's xG: how teams "
                                         "have actually played, nothing else.",
                                         style={'color': COLORS['text_light'], 'fontSize': '12px',
                                                'marginTop': '4px'}),
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Sort teams by",
                                           className='f-label'),
                                dcc.Dropdown(id='fo-sort', clearable=False, value='total',
                                             options=[{'label': ' Best run first', 'value': 'total'},
                                                      {'label': ' Worst run first', 'value': 'total_asc'},
                                                      {'label': ' Team name', 'value': 'name'}]),
                            ], className='tp-field'),
                        ], className='tp-controls', style={'alignItems': 'flex-start'})
                    ], className='filter-bar'),

                    html.Div([
                        dcc.Loading(
                            html.Div(
                                dcc.Graph(id='fo-heatmap', config={'displayModeBar': False}),
                                className='chart-scroll'),
                            type='circle', color=COLORS['primary']),
                        html.P("Tap any cell to see why it rates where it does.",
                               style={'color': COLORS['text_light'], 'fontSize': '12px',
                                      'margin': '6px 0 0 0'}),
                        dcc.Store(id='fo-why-store'),
                        html.Div(id='fo-why', style={'marginTop': '12px'}),
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Every team's run", className='card-h'),
                        html.P("Worst GW is the hardest single fixture in the run.", className='card-p'),
                        html.Div(id='fo-table')
                    ], style=CARD_STYLE),
                ], style={'padding': '20px 0'})
            ]),

            html.Div(id='page-fixture-ticker', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Fixture ticker',
                        "Every team's remaining fixtures, coloured by difficulty, with doubles and blanks marked.",
                        extra=[
                        html.Div([
                            html.Span([html.I(style={'background': c}), t]) for c, t in (
                                ('#4cc58e', "1, easiest"), ('#b9e6d0', "2"), ('#f1ebf4', "3"), ('#f4b3c8', "4"),
                                ('#e76b93', "5, hardest"), ('#ffd15c', "Plays twice"), ('#c9c0cd', "No match"))
                        ], className='ft-key'),
                        ],
                    ),

                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Gameweeks to show", className='f-label'),
                                dcc.Input(id='ticker-gws', type='number', value=1, min=1, max=38, step=1,
                                          debounce=True, inputMode='numeric',
                                          style={'width': '100%', 'padding': '9px', 'borderRadius': '4px',
                                                 'border': '1px solid #ccc'}),
                                html.Div("Type any number from 1 to 38 (38 = all)",
                                         style={'color': COLORS['text_light'], 'fontSize': '12px',
                                                'marginTop': '4px'}),
                            ], className='tp-field tp-narrow'),
                            html.Div([
                                html.Label("Sort teams by", className='f-label'),
                                dcc.Dropdown(
                                    id='ticker-sort',
                                    options=[
                                        {'label': 'Alphabetical', 'value': 'name'},
                                        {'label': 'Easiest run first (avg FDR in window)', 'value': 'fdr'},
                                    ],
                                    value='name',
                                    clearable=False
                                )
                            ], className='tp-field'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    html.Div([
                        html.H3("Fixture ticker",
                                id='ticker-title',
                                style={'color': COLORS['primary'], 'marginBottom': '4px'}),
                        html.P("H is home, A is away. Past 15 gameweeks the names are hidden, so tap a cell to see the fixture.",
                               style={'color': COLORS['text_light'], 'marginBottom': '12px'}),
                        html.Div(
                            dcc.Graph(id='ticker-heatmap', config={'displayModeBar': False}),
                            className='chart-scroll'),
                        html.P("On a small screen, swipe the grid sideways for later gameweeks.",
                               style={'color': COLORS['text_light'], 'fontSize': '12px',
                                      'margin': '6px 0 0 0'}),
                    ], style=CARD_STYLE),

                ], style={'padding': '20px 0'})
            ]),

            # FIXTURE DIFFICULTY TAB
            # FIXTURE DIFFICULTY PAGE
            html.Div(id='page-fixtures', style={'display': 'none'}, children=[
                html.Div([
                    # Explanation Card
                    _page_heading('Fixture difficulty',
                        "How easy each team's next five fixtures are, from 1 (easiest) to 5.",
                    ),

                    # Filters
                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Position",
                                           className='f-label'),
                                dcc.Dropdown(id='fdr-position', options=[{'label': 'All', 'value': 'All'}] +
                                                                        [{'label': p, 'value': p} for p in
                                                                         ['GKP', 'DEF', 'MID', 'FWD']], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Team",
                                           className='f-label'),
                                dcc.Dropdown(id='fdr-team', options=[{'label': 'All', 'value': 'All'}] +
                                                                    [{'label': t, 'value': t} for t in
                                                                     sorted(df['team_name'].unique())], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Max price (£m)",
                                           className='f-label'),
                                _price_box('fdr-price')
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Min. minutes",
                                           className='f-label'),
                                dcc.Input(id='fdr-minutes', type='number', value=DEF_MINS_LO, min=0, step=10, debounce=True,
                                          className='f-input')
                            ], className='tp-field'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    # Fixture swing detector
                    html.Div([
                        html.H3("Runs about to change", className='card-h'),
                        html.P("Teams whose next three fixtures differ sharply from the three after. Green means it's about to get easier, so buy before it does.", className='card-p'),
                        _table(
                            id='fdr-swing-table', data=[],
                            columns=[
                                {'name': 'Team', 'id': 'team'},
                                {'name': 'aFDR next 3', 'id': 'now_att', 'type': 'numeric'},
                                {'name': 'aFDR GWs 4-6', 'id': 'later_att', 'type': 'numeric'},
                                {'name': 'Attack swing', 'id': 'att_swing', 'type': 'numeric',
                                 'format': {'specifier': '+.2f'}},
                                {'name': 'dFDR next 3', 'id': 'now_def', 'type': 'numeric'},
                                {'name': 'dFDR GWs 4-6', 'id': 'later_def', 'type': 'numeric'},
                                {'name': 'Defence swing', 'id': 'def_swing', 'type': 'numeric',
                                 'format': {'specifier': '+.2f'}},
                            ],
                            sort_action='native', page_size=20,
                            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{att_swing} >= 0.4', 'column_id': 'att_swing'},
                                 'backgroundColor': '#e6fff2', 'fontWeight': '600'},
                                {'if': {'filter_query': '{att_swing} <= -0.4', 'column_id': 'att_swing'},
                                 'backgroundColor': '#fde8ef'},
                                {'if': {'filter_query': '{def_swing} >= 0.4', 'column_id': 'def_swing'},
                                 'backgroundColor': '#e6fff2', 'fontWeight': '600'},
                                {'if': {'filter_query': '{def_swing} <= -0.4', 'column_id': 'def_swing'},
                                 'backgroundColor': '#fde8ef'},
                            ]
                        ),
                        html.P("Swing is the difficulty of the next three minus the three after. Under 0.4 either way is noise.",
                               style={'color': COLORS['text_light'], 'fontSize': '13px', 'marginTop': '10px'})
                    ], style=CARD_STYLE),

                    # Team FDR Chart
                    html.Div([
                        html.H3("Easiest next five",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P("Average difficulty of each team's next five. Green is an easy run, yellow average, red tough.",
                               style={'color': COLORS['text_light']}),
                        dcc.Graph(id='fdr-team-bar', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    # Player scatter
                    html.Div([
                        html.H3("Form against fixtures",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P(
                            "Find high value players with easy fixtures. Best picks are top left (high points, low FDR).",
                            style={'color': COLORS['text_light']}),
                        dcc.Graph(id='fdr-scatter', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    # Table
                    html.Div([
                        html.H4("Every player",
                                style={'color': COLORS['primary'], 'marginBottom': '16px'}),
                        _table(
                            id='fdr-table',
                            data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Points', 'id': 'total_points', 'type': 'numeric'},
                                {'name': 'Form', 'id': 'form', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Avg FDR', 'id': 'avg_fdr_5', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'Next 5 fixtures', 'id': 'fixture_string'},
                            ],
                            sort_action='native',
                            page_size=20,
                            style_cell=TABLE_STYLE_CELL,
                            style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{avg_fdr_5} <= 2.5', 'column_id': 'avg_fdr_5'},
                                 'backgroundColor': '#e6fff2'},
                                {'if': {'filter_query': '{avg_fdr_5} > 2.5 && {avg_fdr_5} <= 3.5',
                                        'column_id': 'avg_fdr_5'}, 'backgroundColor': '#fff8e1'},
                                {'if': {'filter_query': '{avg_fdr_5} > 3.5', 'column_id': 'avg_fdr_5'},
                                 'backgroundColor': '#fde8ef'}
                            ]
                        )
                    ], style=CARD_STYLE)
                ], style={'padding': '20px 0'})
            ]),

            # =================================================================
            # OWNERSHIP DIFFERENTIALS TAB
            # =================================================================
            # OWNERSHIP DIFFERENTIALS PAGE
            html.Div(id='page-differentials', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Differentials',
                        "Low-owned players most likely to score: the picks that gain you rank when they come off.",
                        how=[
                        html.P([
                            "FPL ranking is ", html.Strong("relative"), ". You gain rank by owning players ",
                            html.Strong("most managers don't"), " but only if those players score well. ",
                            "This page ranks low-owned players by ", html.Strong("projected points"),
                            " \u2014 the app's full model: xG and xA, minutes, fixtures (doubles and blanks), "
                            "injuries and bookmaker odds. Tested on the whole of 2025/26, its top 10 scored 17% "
                            "more over the next five gameweeks than the old score built from PPG, form and "
                            "ownership (and 32% more over the next one). ",
                            html.Strong("Swing"), " is what owning him gains you on everyone who doesn't, if he "
                            "scores as projected: projected points \u00d7 the share of managers without him."
                        ]),
                        ],
                    ),

                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Position",
                                           className='f-label'),
                                dcc.Dropdown(id='diff-position', options=[{'label': 'All', 'value': 'All'}] +
                                                                         [{'label': p, 'value': p} for p in
                                                                          ['GKP', 'DEF', 'MID', 'FWD']], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Team",
                                           className='f-label'),
                                dcc.Dropdown(id='diff-team', options=[{'label': 'All', 'value': 'All'}] +
                                                                     [{'label': t, 'value': t} for t in sorted_teams],
                                             value='All', clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Max price (£m)",
                                           className='f-label'),
                                _price_box('diff-price')
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Max. ownership %",
                                           className='f-label'),
                                html.Div([
                                    html.Div(
                                        dcc.Slider(id='diff-max-own', min=0, max=100, step=0.5, value=15,
                                                   marks={i: f'{i}%' for i in [0, 25, 50, 75, 100]}),
                                        style={'flex': '1'}
                                    ),
                                    # debounce: only applied on Enter / leaving the box, so
                                    # the number isn't rewritten while you're typing it
                                    dcc.Input(id='diff-max-own-input', type='number', value=15,
                                              step='any', debounce=True, inputMode='decimal',
                                              style={'width': '70px', 'marginLeft': '12px', 'padding': '8px',
                                                     'borderRadius': '4px', 'border': '1px solid #ccc'})
                                ], style={'display': 'flex', 'alignItems': 'center'})
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Min. minutes",
                                           className='f-label'),
                                dcc.Input(id='diff-minutes', type='number', value=DEF_MINS_HI, min=0, step=10, debounce=True,
                                          className='f-input')
                            ], className='tp-field'),
                        ], className='tp-controls'),
                        html.Div([
                            html.Div([
                                html.Label("Rank by", className='f-label'),
                                dcc.RadioItems(id='diff-horizon', className='seg', value='five',
                                               options=[{'label': 'Next 5 GWs', 'value': 'five'},
                                                        {'label': 'Next GW', 'value': 'next'}]),
                            ], className='tp-field tp-auto'),
                            html.Div([
                                html.Label("Min. start security", className='f-label'),
                                dcc.Dropdown(id='diff-start', clearable=False, searchable=False, value=50,
                                             options=[{'label': 'Any', 'value': 0},
                                                      {'label': '50%+ of recent starts', 'value': 50},
                                                      {'label': '70%+', 'value': 70},
                                                      {'label': '90%+', 'value': 90}]),
                            ], className='tp-field'),
                            html.Div([
                                dcc.Checklist(id='diff-hide-out', value=['hide'],
                                              options=[{'label': ' Hide injured, suspended and doubtful '
                                                                 '(under 50% to play)', 'value': 'hide'}],
                                              inputStyle={'marginRight': '6px'}),
                            ], style={'flex': '2', 'minWidth': '220px', 'padding': '8px 10px 0 10px'}),
                        ], style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '14px 18px', 'alignItems': 'flex-end',
                                  'marginTop': '14px'}),
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H3("Projected points against ownership", className='card-h'),
                        html.P("Top left is the place to look: strong projection, few owners. Bigger dots have a bigger chance "
                               "of a 10+ point week.", className='card-p'),
                        dcc.Graph(id='diff-scatter', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H3("Best 25 under your limit",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P("The 25 best projections under your ownership limit, highest first.",
                               style={'color': COLORS['text_light']}),
                        dcc.Graph(id='diff-bar', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Every player", className='card-h'),
                        _table(
                            id='diff-table',
                            data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Next 5 proj', 'id': 'proj_pts_5', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Next GW proj', 'id': 'proj_pts_next', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Swing', 'id': 'diff_swing', 'type': 'numeric',
                                 'format': {'specifier': '+.1f'}},
                                {'name': 'Haul % (10+)', 'id': 'p_10', 'type': 'numeric',
                                 'format': {'specifier': '.0f'}},
                                {'name': 'Start %', 'id': 'start_rate', 'type': 'numeric',
                                 'format': {'specifier': '.0f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Own \u0394', 'id': 'own_delta_dl', 'type': 'numeric',
                                 'format': {'specifier': '+.1f'}},
                                {'name': 'EO% (top)', 'id': 'top_eo', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Form', 'id': 'form', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'PPG', 'id': 'ppg', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Next 5', 'id': 'fixture_string'},
                            ],
                            sort_action='native',
                            page_size=20,
                            style_cell=TABLE_STYLE_CELL,
                            style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{ownership} <= 5', 'column_id': 'ownership'},
                                 'backgroundColor': '#e6fff2'},
                                {'if': {'filter_query': '{ownership} > 5 && {ownership} <= 10',
                                        'column_id': 'ownership'}, 'backgroundColor': '#fff8e1'},
                            ]
                        )
                    ], style=CARD_STYLE)
                ], style={'padding': '20px 0'})
            ]),

            # =================================================================
            # CAPTAIN OPTIMISER TAB
            # =================================================================
            # CAPTAIN OPTIMISER PAGE
            # PROJECTIONS PAGE
            html.Div(id='page-projections', style={'display': 'none'}, children=[
                _page_heading(
                    "Projections",
                    "Projected points for every player, updated as results, injuries and odds come in."),
                html.Div([
                    html.Div([
                        html.Div([
                            html.Label("Show", className='f-label'),
                            dcc.RadioItems(id='pj-view', value='next', className='seg',
                                           options=[{'label': 'Next gameweek', 'value': 'next'},
                                                    {'label': 'Next 5 gameweeks', 'value': 'five'}]),
                        ], className='tp-field tp-wide'),
                        html.Div([
                            html.Label("Position", className='f-label'),
                            dcc.Dropdown(id='pj-position', value='All', clearable=False,
                                         options=[{'label': 'All', 'value': 'All'}] +
                                                 [{'label': x, 'value': x} for x in ['GKP', 'DEF', 'MID', 'FWD']]),
                        ], className='tp-field'),
                        html.Div([
                            html.Label("Team", className='f-label'),
                            dcc.Dropdown(id='pj-team', value='All', clearable=False,
                                         options=[{'label': 'All', 'value': 'All'}] +
                                                 [{'label': t, 'value': t} for t in sorted(df['team_name'].unique())]),
                        ], className='tp-field'),
                        html.Div([
                            html.Label("Max price (£m)", className='f-label'),
                            _price_box('pj-price'),
                        ], className='tp-field'),
                        html.Div([
                            html.Label("Max. owned (%)", className='f-label'),
                            # No min/max on the box itself: the browser would reject
                            # half-typed values. The callback clamps to 0-100.
                            dcc.Input(id='pj-own', type='number', value=None, placeholder='Any (0 to 100)',
                                      debounce=True, inputMode='decimal',
                                      style={'width': '100%', 'padding': '8px', 'fontSize': '14px'}),
                        ], className='tp-field'),
                        html.Div([
                            html.Label("Player", className='f-label'),
                            dcc.Input(id='pj-search', type='search', placeholder='Search', debounce=True,
                                      style={'width': '100%', 'padding': '8px', 'fontSize': '14px'}),
                        ], className='tp-field'),
                    ], className='tp-controls'),
                ], style=CARD_STYLE),
                dcc.Loading(html.Div(id='pj-top'), type='circle', color=COLORS['primary']),
                html.Div([
                    html.Div([html.Div([html.H3(id='pj-title'), html.P(id='pj-sub')])], className='lab-card-head'),
                    _table(
                        id='pj-table', data=[], columns=[],
                        sort_action='native', page_size=25,
                        style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
                    ),
                    html.P(id='pj-note', className='lab-note', style={'marginTop': '12px'}),
                    html.Details([
                        html.Summary("How a projection is built"),
                        html.P("Each projection adds up the points a player is expected to earn from playing "
                               "(his chance of starting and expected minutes), goals and assists (his xG and xA, "
                               "adjusted for the opponent), clean sheets and goals conceded (from each fixture's "
                               "expected goals), defensive contributions, saves and bonus. Team strength comes "
                               "from xG and bookmaker prices. A double gameweek counts both matches and a blank "
                               "counts nothing. A player flagged as doubtful or injured is scaled down by his "
                               "chance of playing. The next five gameweeks are projected one week at a time, each "
                               "against that week's opponent. Every gameweek's projections are checked against "
                               "the real points in the Model lab."),
                    ], className='lab-how'),
                ], style=CARD_STYLE),
            ]),

            html.Div(id='page-captain', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Captain picks',
                        f"Who to captain for GW{next_gw_num}, ranked by projected points (the armband doubles them).",
                        how=[
                        html.P([
                            "Captaincy is the ", html.Strong("single biggest rank differentiator"), " in FPL. ",
                            "Your captain's points are doubled, so getting it right every week compounds massively. ",
                            "Picks are ranked by ", html.Strong("projected points"),
                            " (fixture, minutes and availability included, doubles counted twice). Rivals' ownership "
                            "doesn't change what the armband is expected to gain you \u2014 it changes the risk \u2014 so it "
                            "only breaks near-ties: ", html.Strong("Protect"), " prefers the popular pick, ",
                            html.Strong("Chase"), " the differential. ", html.Strong("Ceiling"),
                            " ranks by the chance of a 15+ point haul. The Composite column is the older weighted score, "
                            "kept for reference."
                        ]),
                        ],
                    ),

                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Position",
                                           className='f-label'),
                                dcc.Dropdown(id='cap-position', options=[{'label': 'All', 'value': 'All'}] +
                                                                        [{'label': p, 'value': p} for p in
                                                                         ['DEF', 'MID', 'FWD']], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Team",
                                           className='f-label'),
                                dcc.Dropdown(id='cap-team', options=[{'label': 'All', 'value': 'All'}] +
                                                                    [{'label': t, 'value': t} for t in sorted_teams],
                                             value='All', clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Max price (£m)",
                                           className='f-label'),
                                _price_box('cap-price')
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Min. minutes",
                                           className='f-label'),
                                dcc.Input(id='cap-minutes', type='number', value=DEF_MINS_HI, min=0, step=10, debounce=True,
                                          className='f-input')
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Mode", className='f-label'),
                                dcc.RadioItems(
                                    id='cap-mode', className='seg', value=None,
                                    options=[{'label': 'Protect', 'value': 'ev'},
                                             {'label': 'Chase', 'value': 'chase'},
                                             {'label': 'Ceiling (15+)', 'value': 'ceiling'}],
                                )
                            ], className='tp-field tp-auto'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    html.Div([
                        html.H3("Best 20",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.Div(id='cap-mine', style={'marginBottom': '10px'}),
                        html.Div(id='cap-odds-note', style={'marginBottom': '8px'}),
                        dcc.Graph(id='cap-bar', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H3("Points per game, home against away", className='card-h'),
                        html.P(
                            "Above the line: better at home. Shows the 150 players in best form.", className='card-p'),
                        dcc.Graph(id='cap-ha-scatter', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Every player", className='card-h'),
                        html.P([html.I(className='mine-key'), "Your players"], className='card-p mine-line'),
                        _table(
                            id='cap-table',
                            data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Projected', 'id': 'proj_pts_next', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'P(10+)', 'id': 'p_10', 'type': 'numeric',
                                 'format': {'specifier': '.0f'}},
                                {'name': 'P(15+)', 'id': 'p_15', 'type': 'numeric',
                                 'format': {'specifier': '.0f'}},
                                {'name': 'Goal % (model)', 'id': 'goal_pct_model', 'type': 'numeric',
                                 'format': {'specifier': '.0f'}},
                                {'name': 'Goal % (bookies)', 'id': 'goal_pct_mkt', 'type': 'numeric',
                                 'format': {'specifier': '.0f'}},
                                {'name': 'Composite', 'id': 'captain_score', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Involv. haul %', 'id': 'haul_pct', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Fixture \u00d7', 'id': 'fix_mult_next', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'FPL xP', 'id': 'ep_next', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Form', 'id': 'form', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'PPG', 'id': 'ppg', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'xGI/90', 'id': 'xgi_per_90', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'Next', 'id': 'next_opponent'},
                                {'name': 'Venue', 'id': 'next_venue'},
                                {'name': 'aFDR', 'id': 'next_att_fdr', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Venue PPG', 'id': 'venue_ppg', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'Start%', 'id': 'start_rate', 'type': 'numeric',
                                 'format': {'specifier': '.0f'}},
                                {'name': 'Avail%', 'id': 'avail_pct', 'type': 'numeric',
                                 'format': {'specifier': '.0f'}},
                                {'name': 'Set pieces', 'id': 'set_pieces'},
                                {'name': 'BPS/90', 'id': 'bps_per_90', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'EO% (top)', 'id': 'top_eo', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native',
                            page_size=20,
                            style_cell=TABLE_STYLE_CELL,
                            style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                *_mine_rows('web_name'),
                                {'if': {'filter_query': '{next_att_fdr} <= 2.3', 'column_id': 'next_att_fdr'},
                                 'backgroundColor': '#e6fff2'},
                                {'if': {'filter_query': '{next_att_fdr} >= 3.7', 'column_id': 'next_att_fdr'},
                                 'backgroundColor': '#fde8ef'},
                                {'if': {'filter_query': '{next_venue} = H', 'column_id': 'next_venue'},
                                 'color': COLORS['success_text'], 'fontWeight': '600'},
                                {'if': {'filter_query': '{next_venue} = A', 'column_id': 'next_venue'},
                                 'color': COLORS['danger_text'], 'fontWeight': '600'},
                                {'if': {'filter_query': '{avail_pct} < 100', 'column_id': 'avail_pct'},
                                 'backgroundColor': '#fde8ef', 'fontWeight': '600'},
                                {'if': {'filter_query': '{start_rate} < 70', 'column_id': 'start_rate'},
                                 'backgroundColor': '#fff8e1'},
                            ]
                        )
                    ], style=CARD_STYLE)
                ], style={'padding': '20px 0'})
            ]),

            # =================================================================
            # TRANSFER TRENDS TAB
            # =================================================================
            # TRANSFER TRENDS PAGE
            html.Div(id='page-transfers', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Transfer trends',
                        "Who managers are buying and selling, and who is closest to a price rise or fall tonight.",
                        how=[
                        html.P([
                            "Getting ahead of price changes by even ", html.Strong("one day"),
                            " compounds over a season. ",
                            "Every 0.1m saved means better players later. This tab tracks net transfer velocity and estimates ",
                            "which players are closest to a price rise or fall based on transfer-to-ownership ratios."
                        ]),
                        ],
                    ),

                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Position",
                                           className='f-label'),
                                dcc.Dropdown(id='xfer-position', options=[{'label': 'All', 'value': 'All'}] +
                                                                         [{'label': p, 'value': p} for p in
                                                                          ['GKP', 'DEF', 'MID', 'FWD']], value='All',
                                             clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Team",
                                           className='f-label'),
                                dcc.Dropdown(id='xfer-team', options=[{'label': 'All', 'value': 'All'}] +
                                                                     [{'label': t, 'value': t} for t in sorted_teams],
                                             value='All', clearable=False)
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Max price (£m)",
                                           className='f-label'),
                                _price_box('xfer-price')
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Min. minutes",
                                           className='f-label'),
                                dcc.Input(id='xfer-minutes', type='number', value=0, min=0, step=10, debounce=True,
                                          className='f-input')
                            ], className='tp-field'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    html.Div([
                        html.H3("Your price alerts", className='card-h'),
                        html.P("Load your squad to see who may drop tonight, and which good players you don't own are about to rise.", className='card-p'),
                        html.Div([
                            dcc.Input(id='pa-team-id', type='number', placeholder='FPL Team ID',
                                      style={'padding': '10px 14px', 'borderRadius': '6px',
                                             'border': f'2px solid {COLORS["primary"]}',
                                             'fontSize': '15px', 'width': '180px', 'marginRight': '12px'}),
                            html.Button("Check my price risk", id='pa-load-btn', n_clicks=0,
                                        style={'backgroundColor': COLORS['primary'], 'color': 'white',
                                               'border': 'none', 'padding': '10px 24px', 'borderRadius': '6px',
                                               'fontSize': '14px', 'fontWeight': '700', 'cursor': 'pointer'}),
                        ], style={'display': 'flex', 'alignItems': 'center', 'flexWrap': 'wrap', 'gap': '8px'}),
                        dcc.Loading(html.Div(id='pa-result'), type='circle', color=COLORS['primary'])
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H3("Most bought", className='card-h'),
                        html.P(
                            "Net transfers in this gameweek. Buy before the price rises.", className='card-p'),
                        dcc.Graph(id='xfer-risers-bar', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H3("Most sold", className='card-h'),
                        html.P("Net transfers out this gameweek. Sell before the price drops.", className='card-p'),
                        dcc.Graph(id='xfer-fallers-bar', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H3("Transfers against price change",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P("See which players still have room to rise or have further to fall.",
                               style={'color': COLORS['text_light']}),
                        dcc.Graph(id='xfer-scatter', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Every player",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P(id='xfer-delta-basis',
                               style={'color': COLORS['text_light'], 'fontSize': '13px',
                                      'marginBottom': '16px'}),
                        _table(
                            id='xfer-table',
                            data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'GW in', 'id': 'transfers_in_gw', 'type': 'numeric',
                                 'format': {'specifier': ','}},
                                {'name': 'GW out', 'id': 'transfers_out_gw', 'type': 'numeric',
                                 'format': {'specifier': ','}},
                                {'name': 'Net', 'id': 'net_transfers_gw', 'type': 'numeric',
                                 'format': {'specifier': ','}},
                                {'name': 'In/Out', 'id': 'transfer_ratio', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'Price status', 'id': 'price_status'},
                                {'name': 'Progress %', 'id': 'price_progress', 'type': 'numeric',
                                 'format': {'specifier': '+.1f'}},
                                {'name': 'Predicted %', 'id': 'price_predicted', 'type': 'numeric',
                                 'format': {'specifier': '+.1f'}},
                                {'name': 'Own \u0394', 'id': 'own_delta_dl', 'type': 'numeric',
                                 'format': {'specifier': '+.1f'}},
                                {'name': '\u00a3 \u0394', 'id': 'price_delta_dl', 'type': 'numeric',
                                 'format': {'specifier': '+.1f'}},
                                {'name': 'Season +/-', 'id': 'cost_change_start', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'Form', 'id': 'form', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='custom', sort_mode='single', sort_by=[],
                            page_size=20,
                            style_cell=TABLE_STYLE_CELL,
                            style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{net_transfers_gw} > 0', 'column_id': 'net_transfers_gw'},
                                 'backgroundColor': '#e6fff2'},
                                {'if': {'filter_query': '{net_transfers_gw} < 0', 'column_id': 'net_transfers_gw'},
                                 'backgroundColor': '#fde8ef'},
                                # FPL-style status chips: green rise, red drop
                                {'if': {'filter_query': '{price_status} contains "rise"',
                                        'column_id': 'price_status'},
                                 'backgroundColor': '#00ff87', 'color': '#37003c', 'fontWeight': '700'},
                                {'if': {'filter_query': '{price_status} contains "drop"',
                                        'column_id': 'price_status'},
                                 'backgroundColor': '#e90052', 'color': '#ffffff', 'fontWeight': '700'},
                                {'if': {'filter_query': '{price_status} = "Unlikely to change"',
                                        'column_id': 'price_status'},
                                 'color': '#6b5c70'},
                                {'if': {'filter_query': '{price_predicted} >= 100',
                                        'column_id': 'price_predicted'}, 'backgroundColor': '#e6fff2', 'fontWeight': '700'},
                                {'if': {'filter_query': '{price_predicted} <= -100',
                                        'column_id': 'price_predicted'}, 'backgroundColor': '#fde8ef', 'fontWeight': '700'},
                                {'if': {'filter_query': '{price_progress} >= 100',
                                        'column_id': 'price_progress'}, 'backgroundColor': '#e6fff2'},
                                {'if': {'filter_query': '{price_progress} <= -100',
                                        'column_id': 'price_progress'}, 'backgroundColor': '#fde8ef'},
                            ]
                        )
                    ], style=CARD_STYLE)
                ], style={'padding': '20px 0'})
            ]),

            # =================================================================
            # SQUAD BUILDER TAB
            # =================================================================
            # SQUAD BUILDER PAGE
            # MY SQUAD PAGE
            # MODEL LAB PAGE
            html.Div(id='page-model-lab', style={'display': 'none'}, children=[
                _page_heading(
                    "Model lab",
                    "Whose projections land closer to the points players score: the app's, or FPL's own (xP)."),
                dcc.Loading(html.Div(id='lab-scoreboard'), type='circle', color=COLORS['primary']),
                html.Div(id='lab-gw-section', style={'display': 'none'}, children=[
                    html.Div([
                        html.Div([
                            html.Div([
                                html.H3("Player by player"),
                                html.P("Each player's projection from the model and from FPL, next to the "
                                       "points he scored. Closer shows which one was nearer."),
                            ]),
                            html.Div(dcc.Dropdown(id='lab-gw', options=[], value=None, clearable=False,
                                                  searchable=False), className='lab-gw-pick'),
                        ], className='lab-card-head'),
                        html.Div([
                            dcc.Input(id='lab-search', type='search', placeholder='Search player',
                                      debounce=True, className='lab-search'),
                            dcc.Checklist(id='lab-played', value=['played'],
                                          options=[{'label': ' Only players who played', 'value': 'played'}]),
                        ], className='lab-controls'),
                        html.P(id='lab-gw-summary', className='lab-note', style={'margin': '0 0 10px'}),
                        _table(
                            id='lab-gw-table', data=[],
                            columns=[
                                {'name': 'Player', 'id': 'name'},
                                {'name': 'Team', 'id': 'team'},
                                {'name': 'Pos', 'id': 'pos'},
                                {'name': 'Model', 'id': 'proj', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'FPL xP', 'id': 'ep', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Points', 'id': 'pts', 'type': 'numeric'},
                                {'name': 'Closer', 'id': 'closer'},
                            ],
                            sort_action='native', sort_by=[{'column_id': 'pts', 'direction': 'desc'}],
                            page_size=15,
                            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'column_id': 'pts'}, 'fontWeight': '700'},
                                {'if': {'filter_query': '{closer} = "Model"', 'column_id': 'closer'},
                                 'backgroundColor': '#e6fff2', 'color': COLORS['success_text'], 'fontWeight': '700'},
                                {'if': {'filter_query': '{closer} = "FPL"', 'column_id': 'closer'},
                                 'backgroundColor': '#e6f6f8', 'color': COLORS['info_text'], 'fontWeight': '700'},
                            ]),
                    ], style=CARD_STYLE),
                ]),
            ]),

            # EXPECTED CLEAN SHEETS PAGE
            html.Div(id='page-xcs', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Expected clean sheets',
                        "Each team's clean sheet chances, added up over the weeks you choose.",
                        how=[
                        html.P([
                            "Projected clean sheets per team over your chosen horizon, from a Poisson model: ",
                            "each fixture's expected goals conceded comes from the opponent's attacking strength, ",
                            "your team's defensive strength and home advantage. Both strengths are ",
                            html.Strong("team ratings fitted from xG"),
                            " (this season, recent matches counting most, adjusted for who each team "
                            "has played) and from bookmaker prices for every match the market has priced, "
                            "past and upcoming, so the market's view reaches fixtures weeks away. ",
                            "P(clean sheet) = e",
                            html.Sup("\u2212\u03bb"),
                            " per fixture; the horizon total simply sums them, so doubles count twice and blanks count zero."
                        ]),
                        ],
                        extra=[
html.Div(id='xcs-form-note'),
                        ],
                    ),

                    html.Div([
                        html.Div([
                            html.Div([
                                html.Label("Horizon (gameweeks)", className='f-label'),
                                dcc.RadioItems(id='xcs-horizon', className='seg', value=5,
                                               options=[{'label': str(i), 'value': i} for i in (1, 2, 3, 4, 5, 6, 8, 10)])
                            ], className='tp-field tp-auto'),
                        ], className='tp-controls')
                    ], className='filter-bar'),

                    html.Div([
                        html.H3(id='xcs-chart-title', className='card-h'),
                        html.P("Tap a bar for the chance in each fixture.", className='card-p'),
                        dcc.Graph(id='xcs-bar', config={'displayModeBar': False})
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Every team", className='card-h'),
                        _table(
                            id='xcs-team-table', data=[],
                            columns=[
                                {'name': 'Team', 'id': 'team'},
                                {'name': 'xCS', 'id': 'xcs', 'type': 'numeric'},
                                {'name': 'Avg CS% / match', 'id': 'avg_cs_prob', 'type': 'numeric'},
                                {'name': 'Fixtures', 'id': 'count', 'type': 'numeric'},
                                {'name': 'xGC/game (last 6)', 'id': 'recent_conceded', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'Goals conc/game', 'id': 'recent_goals_conceded', 'type': 'numeric',
                                 'format': {'specifier': '.2f'}},
                                {'name': 'CS (last 6)', 'id': 'recent_cs'},
                                {'name': 'Each fixture, CS%', 'id': 'fixture_string'},
                            ],
                            sort_action='native', page_size=20,
                            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                                {'if': {'filter_query': '{avg_cs_prob} >= 40', 'column_id': 'avg_cs_prob'},
                                 'backgroundColor': '#e6fff2'},
                                {'if': {'filter_query': '{avg_cs_prob} < 25', 'column_id': 'avg_cs_prob'},
                                 'backgroundColor': '#fde8ef'},
                            ]
                        )
                    ], style=CARD_STYLE),

                    html.Div([
                        html.H4("Defenders and keepers",
                                style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                        html.P("Ranked by their team's expected clean sheets, with price and ownership alongside.",
                               style={'color': COLORS['text_light'], 'marginBottom': '16px'}),
                        _table(
                            id='xcs-player-table', data=[],
                            columns=[
                                {'name': 'Player', 'id': 'web_name'},
                                {'name': 'Team', 'id': 'team_name'},
                                {'name': 'Pos', 'id': 'position'},
                                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                                {'name': 'Team xCS', 'id': 'team_xcs', 'type': 'numeric'},
                                {'name': 'Next 5 proj', 'id': 'proj_pts_5', 'type': 'numeric',
                                 'format': {'specifier': '.1f'}},
                                {'name': 'CS/90', 'id': 'cs_per_90', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                                {'name': 'Mins', 'id': 'minutes', 'type': 'numeric', 'format': {'specifier': ','}},
                                {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                            ],
                            sort_action='native', page_size=20,
                            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER,
                            style_data=TABLE_STYLE_DATA,
                            style_data_conditional=[{'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'}]
                        )
                    ], style=CARD_STYLE),
                ], style={'padding': '20px 0'})
            ]),

            # TRANSFER PLANNER PAGE
            html.Div(id='page-transfer-planner', style={'display': 'none'}, children=[
                _page_heading("Transfer planner",
                              "What to do with your transfers this week, and what's likely to follow."),

                _id_bar('transfer-planner',
                    html.Div([
                        _field("FPL team ID", dcc.Input(id='tp-team-id', type='number', placeholder='e.g. 1234567', debounce=True,
                                                        inputMode='numeric', className='f-input'), cls='tp-field tp-id'),
                    ], className='tp-controls'),
                    html.P("Type it and press Enter. It's in the address of your Points page on the FPL site.",
                           className='tpn-sub')),

                # 1. The plan
                html.Div([
                    dcc.Loading(html.Div(id='tp-plan-result'), type='circle', color=COLORS['primary']),
                    html.Button("Already made a transfer? Add it", id='tp-made-jump', n_clicks=0, className='link-btn'),
                ], className='tpn-answer', style=CARD_STYLE),

                # 2. What the plan is told to do
                html.Div([
                    html.H3("Change the plan", className='card-h'),
                    html.Div([
                        html.Div([
                            html.Label("Weeks to plan", className='f-label'),
                            dcc.RadioItems(id='tp-plan-gws', className='seg', value=5,
                                           options=[{'label': str(i), 'value': i} for i in (3, 4, 5, 6)]),
                        ], className='tp-field tp-auto'),
                        html.Div([
                            html.Label("Points hits", className='f-label'),
                            dcc.RadioItems(id='tp-max-hits', className='seg', value=1,
                                           options=[{'label': 'Never', 'value': 0}, {'label': 'If worth it', 'value': 1}]),
                        ], className='tp-field tp-auto'),
                        html.Div(html.Button("Update my plan", id='tp-plan-btn', n_clicks=0, className='tp-go',
                                             style={'backgroundColor': COLORS['primary'], 'color': 'white', 'border': 'none', 'padding': '11px 22px', 'fontSize': '15px', 'cursor': 'pointer', 'width': '100%'}), className='tp-field tp-auto'),
                    ], className='tp-controls'),
                    html.Details([
                        html.Summary("More options"),
                        html.Div([
                            html.Div([
                                html.Label("Free transfers this week", className='f-label'),
                                dcc.Dropdown(id='tp-ft', options=[{'label': 'Auto', 'value': FT_AUTO}] +
                                                                 [{'label': str(i), 'value': i} for i in range(0, 6)],
                                             value=FT_AUTO, clearable=False, searchable=False),
                                html.Div("Before any you've already made. A number you set lasts for this gameweek only.",
                                         className='tpn-sub'),
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Play for", className='f-label'),
                                dcc.RadioItems(id='tp-mode', className='seg', value='auto',
                                               persistence=True, persistence_type='local',
                                               options=[{'label': 'Auto', 'value': 'auto'},
                                                        {'label': 'Most points', 'value': 'points'},
                                                        {'label': 'Catch rivals', 'value': 'chase'},
                                                        {'label': 'Protect lead', 'value': 'protect'}]),
                            ], className='tp-field tp-auto'),
                            html.Div([
                                html.Label("Mini-league to win (ID)", className='f-label'),
                                dcc.Input(id='tp-league', type='number', placeholder='e.g. 123456',
                                          inputMode='numeric', className='f-input'),
                            ], className='tp-field tp-id'),
                        ], className='tp-controls tpn-top'),
                        html.Div([
                            html.Div([
                                html.Label("Never sell", className='f-label'),
                                dcc.Dropdown(id='tp-keep', options=[], multi=True, placeholder='Players to keep',
                                             persistence=True, persistence_type='local'),
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Never buy", className='f-label'),
                                dcc.Dropdown(id='tp-avoid', options=[], multi=True, placeholder='Players to avoid',
                                             persistence=True, persistence_type='local'),
                            ], className='tp-field tp-wide'),
                        ], className='tp-controls', style={'marginTop': '14px'}),
                    ], className='lab-how'),
                ], style=CARD_STYLE),

                # 3. The squad the plan is built on
                html.Div([
                    html.H3("Your team", className='card-h'),
                    dcc.Loading(html.Div(id='tp-team', children=html.P(
                        "Enter your team ID to load your squad.", className='tp-hint')),
                        type='circle', color=COLORS['primary']),
                    html.Div([
                        html.Div("Already made a transfer on the FPL site?", className='tpn-q'),
                        html.P("FPL hides it until the deadline, so it won't be in the team above. Add it here.",
                               className='tpn-sub'),
                        html.Div([
                            html.Div([html.Label("Player out", className='f-label'),
                                      dcc.Dropdown(id='tp-pt-out', options=[], placeholder='Who you sold')],
                                     className='tp-field'),
                            html.Div([html.Label("Player in", className='f-label'),
                                      dcc.Dropdown(id='tp-pt-in', options=[], placeholder='Who you bought')],
                                     className='tp-field'),
                            html.Div(html.Button("Add", id='tp-pt-add', n_clicks=0, className='tp-cmp tpn-add'),
                                     className='tp-field tp-auto'),
                        ], className='tp-controls'),
                        html.Div(id='tp-apply-msg'),
                        html.Div(id='tp-pt-list'),
                    ], id='tp-made', className='tpn-made'),
                    dcc.Store(id='tp-pt-squad'),
                ], style=CARD_STYLE),

                # 3. Compare two players
                html.Div(html.Details(id='tp-compare-card', children=[
                    html.Summary("Compare two players"),
                    html.Div([
                        html.Div([
                            html.Label("Player out", className='f-label'),
                            dcc.Dropdown(id='tp-player-out', options=[], placeholder='Search player to sell',
                                         optionHeight=50),
                        ], className='tp-field tp-wide'),
                        html.Div([
                            html.Label("Player in", className='f-label'),
                            dcc.Dropdown(id='tp-player-in', options=[], placeholder='Search player to buy',
                                         optionHeight=50),
                        ], className='tp-field tp-wide'),
                        html.Div([
                            html.Label("Over", className='f-label'),
                            dcc.RadioItems(id='tp-horizon', className='seg', value='five',
                                           options=[{'label': 'Next GW', 'value': 'next'},
                                                    {'label': 'Next 5 GWs', 'value': 'five'}]),
                        ], className='tp-field tp-auto'),
                        html.Div([
                            html.Label("Transfer", className='f-label'),
                            dcc.RadioItems(id='tp-hit', className='seg', value=0,
                                           options=[{'label': 'Free', 'value': 0}, {'label': '-4 hit', 'value': 4}]),
                        ], className='tp-field tp-auto'),
                    ], className='tp-controls tpn-top'),
                    html.Div(id='tp-result'),
                ], className='tpn-compare'), style=CARD_STYLE),
            ]),

            # CHIP PLANNER PAGE
            html.Div(id='page-chip-planner', style={'display': 'none'}, children=[
                _page_heading(
                    "Chip planner",
                    "The best gameweek for each chip you still have, from your own squad and its fixtures."),
                html.Div([
                    html.Div([
                        html.Div([
                            html.Label("FPL team ID", className='f-label'),
                            dcc.Input(id='cp-team-id', type='number', placeholder='e.g. 1234567',
                                      inputMode='numeric', className='f-input'),
                        ], className='tp-field tp-id'),
                        html.Div([
                            html.Label("League ID (optional)", className='f-label'),
                            dcc.Input(id='cp-league-id', type='number', placeholder='e.g. 123456',
                                      inputMode='numeric', className='f-input'),
                        ], className='tp-field tp-id'),
                        html.Div([
                            html.Label("Look ahead", className='f-label'),
                            dcc.RadioItems(id='cp-horizon', className='seg', value=10,
                                           options=[{'label': 'Next 10 GWs', 'value': 10},
                                                    {'label': 'Rest of season', 'value': 38}]),
                        ], className='tp-field tp-auto'),
                        html.Div([
                            html.Button("Plan my chips", id='cp-load-btn', n_clicks=0,
                                        style={'backgroundColor': COLORS['primary'], 'color': 'white',
                                               'border': 'none', 'padding': '11px 22px', 'fontSize': '15px',
                                               'cursor': 'pointer', 'width': '100%'}),
                        ], className='tp-field tp-auto'),
                    ], className='tp-controls'),
                    html.P("Your team ID is in the address of your Points page: "
                           "fantasy.premierleague.com/entry/1234567/...", className='tp-hint',
                           style={'fontSize': '13px', 'marginTop': '8px'}),
                ], style=CARD_STYLE),
                dcc.Loading(html.Div(id='cp-content'), type='circle', color=COLORS['primary']),
            ]),

            # DEADLINE DASHBOARD PAGE
            html.Div(id='page-deadline', style={'display': 'none'}, children=[
                _page_heading("This week", "One set of instructions for the gameweek. Look again on deadline day, in case the news has changed."),
                _id_bar('deadline',
                    html.Div([
                        _field("FPL team ID", dcc.Input(id='dd-team-id', type='number', placeholder='e.g. 1234567',
                                                         inputMode='numeric', className='f-input'), cls='tp-field tp-id'),
                        _field("Mini-league to win (ID)", dcc.Input(id='dd-league-id', type='number',
                                                                     placeholder='Optional', inputMode='numeric',
                                                                     className='f-input'), cls='tp-field tp-id'),
                        html.Div(html.Button("Get my instructions", id='dd-load-btn', n_clicks=0, className='tp-go',
                                             style={'backgroundColor': COLORS['primary'], 'color': 'white',
                                                    'border': 'none', 'padding': '11px 22px', 'fontSize': '15px',
                                                    'cursor': 'pointer', 'width': '100%'}),
                                 className='tp-field tp-auto'),
                    ], className='tp-controls'),
                    html.P("The league ID is in the address of its standings page.", className='tpn-sub')),
                dcc.Loading(html.Div(id='dd-content'), type='circle', color=COLORS['primary']),
                html.Div(id='dd-record'),
            ]),

            # MINI-LEAGUE RIVALS PAGE
            html.Div(id='page-rivals', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('Mini-league rivals',
                        "Where you and your rivals differ: only the players you don't share move the table.",
                        how=[
                        html.P([
                            "A mini-league isn't scored in points \u2014 it's scored in ", html.Strong("gaps"),
                            ". Players you share with a rival cancel out; only the differences move the table. ",
                            "This loads every squad in your league and shows the ", html.Strong("threats"),
                            " (they own, you don't), your ", html.Strong("leverage"), " (you own, they don't), ",
                            "everyone's captain, and the chips each rival has already burned."
                        ]),
                        ],
                        extra=[
                        _id_bar('rivals', _filter_bar(_field('League ID', dcc.Input(id='rv-league-id', type='number', placeholder='e.g. 123456', inputMode='numeric', className='f-input'), cls='tp-field tp-id'),
                                    _field('Your team ID (optional)', dcc.Input(id='rv-my-id', type='number', placeholder='e.g. 1234567', inputMode='numeric', className='f-input'), cls='tp-field tp-id'),
                                    html.Div(html.Button('Load league', id='rv-load-btn', n_clicks=0, className='tp-go', style={'backgroundColor': COLORS['primary'], 'color': 'white', 'border': 'none', 'padding': '11px 22px', 'fontSize': '15px', 'cursor': 'pointer', 'width': '100%'}), className='tp-field tp-auto')),
                        html.P("Your league ID is in the address of its standings page: fantasy.premierleague.com/leagues/123456/standings/c", className='tp-hint')),
                        ],
                    ),

                    dcc.Loading(html.Div(id='rv-content'), type='circle', color=COLORS['primary'])
                ], style={'padding': '20px 0'})
            ]),

            html.Div(id='page-my-squad', style={'display': 'none'}, children=[
                html.Div([
                    _page_heading('My squad',
                        "Your squad with form, fixtures and injury flags, and this week's transfer.",
                        extra=[
                        _id_bar('my-squad', _filter_bar(_field('FPL team ID', dcc.Input(id='squad-team-id-input', type='number', placeholder='e.g. 1234567',
                                                                         debounce=False, inputMode='numeric', className='f-input'), cls='tp-field tp-id'),
                                    html.Div(html.Button('Load my squad', id='squad-load-btn', n_clicks=0, className='tp-go', style={'backgroundColor': COLORS['primary'], 'color': 'white', 'border': 'none', 'padding': '11px 22px', 'fontSize': '15px', 'cursor': 'pointer', 'width': '100%'}), className='tp-field tp-auto')),
                        html.P("Your team ID is in the address of your Points page: "
                               "fantasy.premierleague.com/entry/1234567/...", className='tp-hint')),
                        ],
                    ),

                    # This week's transfers: changes FPL won't show until the deadline
                    html.Div([
                        html.Div([html.Div([
                            html.H3("This week's transfers"),
                            html.P("FPL hides your changes until the deadline. Add them here and every page uses your updated team."),
                        ])], className='lab-card-head'),
                        html.Div([
                            html.Div([
                                html.Label("Player out", className='f-label'),
                                dcc.Dropdown(id='pt-out', options=[], placeholder='Load your squad first'),
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Player in", className='f-label'),
                                dcc.Dropdown(id='pt-in', options=[], placeholder='Pick the player going out first'),
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Button("Add transfer", id='pt-add', n_clicks=0, className='tp-go',
                                            style={'backgroundColor': COLORS['primary'], 'color': 'white',
                                                   'border': 'none', 'padding': '11px 22px', 'fontSize': '15px',
                                                   'cursor': 'pointer', 'width': '100%'}),
                            ], className='tp-field tp-auto'),
                        ], className='tp-controls'),
                        html.Div(id='pt-msg'),
                        html.Div(id='pt-list'),
                        html.Div([
                            html.Div([
                                html.Label("Captain this week", className='f-label'),
                                dcc.Dropdown(id='pt-captain', options=[], placeholder='Keep my captain', clearable=True),
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Button("Clear all", id='pt-clear', n_clicks=0, className='tp-cmp',
                                            style={'minHeight': '40px', 'padding': '0 16px'}),
                            ], className='tp-field tp-auto'),
                        ], className='tp-controls', style={'marginTop': '14px'}),
                        dcc.Store(id='pt-squad'),
                    ], style={**CARD_STYLE, 'marginTop': '16px'}),

                    dcc.Loading(
                        id='my-squad-loading',
                        type='circle',
                        color=COLORS['primary'],
                        children=[html.Div(
                            id='my-squad-content',
                            children=[html.P(
                                "Enter your team ID above to get started.",
                                style={'color': COLORS['text_light'], 'textAlign': 'center',
                                       'padding': '40px 0', 'fontSize': '15px'}
                            )]
                        )]
                    ),
                ], style={'padding': '20px 0'})
            ]),

            html.Div(id='page-squad-builder', style={'display': 'none'}, children=[
                html.Div([

                    # Explanation
                    _page_heading('Squad builder',
                        "The highest-scoring 15-player squad for your budget, within FPL's rules.",
                    ),

                    # Controls
                    html.Div([
                        # Row 1: Budget, Objective, Min minutes
                        html.Div([
                            html.Div([
                                html.Label("Budget (£75m to £110m)",
                                           className='f-label'),
                                dcc.Input(
                                    id='sq-budget', type='number', min=75, max=110, step=0.1, value=100,
                                    inputMode='decimal', placeholder='e.g. 100.0', className='f-input'
                                ),
                            ], className='tp-field tp-narrow'),
                            html.Div([
                                html.Label("Optimise for",
                                           className='f-label'),
                                dcc.Dropdown(
                                    id='sq-objective',
                                    options=[
                                        {'label': 'Points per game (season average)', 'value': 'ppg'},
                                        {'label': 'Form (last 5 GWs)', 'value': 'form'},
                                        {'label': 'Expected goal involvements', 'value': 'expected_goal_involvements'},
                                        {'label': 'Total points (season)', 'value': 'total_points'},
                                        {'label': 'Blended (PPG + Form + xGI)', 'value': 'blended'},
                                        {'label': 'Projected points (next GW)', 'value': 'proj_pts_next'},
                                        {'label': 'Projected points (next 5 GWs)', 'value': 'proj_pts_5'},
                                        {'label': 'Wildcard: Projected Points (next 8 GWs)', 'value': 'proj_pts_8'},
                                    ],
                                    value='ppg', clearable=False
                                )
                            ], className='tp-field tp-wide'),
                            html.Div([
                                html.Label("Build towards a chip week",
                                           className='f-label'),
                                dcc.Dropdown(
                                    id='sq-chip-gw', options=[], placeholder='None',
                                    clearable=True
                                )
                            ], className='tp-field'),

                        ], className='tp-controls'),

                        # Row 2: Must include / Must exclude
                        html.Div([
                            html.Div([
                                html.Label("Must include",
                                           className='f-label'),
                                dcc.Dropdown(
                                    id='sq-must-include',
                                    options=[
                                        {'label': lb, 'value': int(r['id']),
                                         'search': _player_search_text(DATA, r['id'], lb)}
                                        for _, r in df_active.sort_values('web_name').iterrows()
                                        for lb in [f"{r['web_name']} ({r['team_name']}, {r['position']}, £{r['price']:.1f}m)"]
                                    ],
                                    multi=True,
                                    placeholder='Search and select players to pin...',
                                )
                            ], className='tp-field'),
                            html.Div([
                                html.Label("Must exclude",
                                           className='f-label'),
                                dcc.Dropdown(
                                    id='sq-must-exclude',
                                    options=[
                                        {'label': lb, 'value': int(r['id']),
                                         'search': _player_search_text(DATA, r['id'], lb)}
                                        for _, r in df_active.sort_values('web_name').iterrows()
                                        for lb in [f"{r['web_name']} ({r['team_name']}, {r['position']}, £{r['price']:.1f}m)"]
                                    ],
                                    multi=True,
                                    placeholder='Search and select players to exclude...',
                                )
                            ], className='tp-field'),
                        ], className='tp-controls'),

                        # Build button
                        html.Div([
                            html.Button(
                                "Build my squad",
                                id='sq-build-btn',
                                n_clicks=0,
                                style={
                                    'backgroundColor': COLORS['primary'],
                                    'color': 'white',
                                    'border': 'none',
                                    'padding': '12px 36px',
                                    'borderRadius': '8px',
                                    'fontSize': '16px',
                                    'fontWeight': '700',
                                    'cursor': 'pointer',
                                }
                            )
                        ], style={'marginTop': '22px'}),

                    ], style=CARD_STYLE),

                    # Results populated by callback
                    dcc.Loading(
                        id='sq-loading',
                        type='circle',
                        color=COLORS['primary'],
                        children=[html.Div(id='sq-results')]
                    ),

                ], style={'padding': '20px 0'})
            ]),

            # Footer: a very small data-source link at the end of every page.
            # It lives inside the scrolling content so it clears the phone's
            # bottom tab bar (outside it, the bar covered the link).
            html.Div([
                html.Span("Data from "),
                html.A("Official FPL API", href="https://fantasy.premierleague.com/api/bootstrap-static/",
                       target="_blank", rel="noopener"),
            ], id='app-footer'),

        ]),  # end content-area
        ]),  # end main-col

    ], id='app-body'),  # end app-body (sidebar + content)

], style={'fontFamily': FONT_FAMILY, 'backgroundColor': COLORS['background'], 'margin': '0', 'padding': '0'})


# =============================================================================
# CALLBACKS
# =============================================================================

@callback(
    Output('stale-stats-banner', 'children'),
    Input('refresh-interval', 'n_intervals')
)
def render_stale_stats_banner(_n):
    """
    Until the season starts, every cumulative counter in bootstrap-static
    (minutes, points, clean sheets, goals conceded, BPS, DEFCON...) still holds
    its FINAL 2025/26 value. FPL zeroes them around the GW1 deadline. Nothing in
    the payload flags this, so any tab built on season totals silently plots last
    season's numbers under this season's clubs. Say so rather than let the charts
    imply otherwise.
    """
    data = get_data()
    if data.get('season_started', True):
        return None

    next_gw = data.get('next_gw') or {}
    deadline = ''
    if next_gw.get('deadline_time'):
        try:
            deadline = datetime.fromisoformat(
                next_gw['deadline_time'].replace('Z', '+00:00')
            ).strftime('%d %b, %H:%M')
        except (TypeError, ValueError):
            deadline = ''

    return html.Div([
        html.Span("Pre-season", style={
            'backgroundColor': COLORS['warning'], 'color': '#3a2c00',
            'padding': '4px 12px', 'borderRadius': '6px', 'display': 'inline-block', 'lineHeight': '1.35', 'maxWidth': '100%',
            'fontSize': '12px', 'fontWeight': '700',
            
            'marginRight': '12px', 'whiteSpace': 'nowrap', 'flexShrink': '0'
        }),
        html.Span([
            "Player stats shown reflect the end of the ",
            html.Strong("2025/26 season"),
            ". FPL carries them over until the "
            f"{next_gw.get('name', 'Gameweek 1')} deadline"
            f"{f' ({deadline})' if deadline else ''}, when they reset to zero. "
            "Prices, clubs and fixtures are current whereas minutes, points, clean "
            "sheets and DEFCON are not. Transferred players still carry their "
            "old club's numbers, and promoted clubs are absent because they have "
            "no Premier League minutes yet."
        ], style={'color': COLORS['text_dark'], 'fontSize': '14px', 'lineHeight': '1.5'})
    ], style={
        'display': 'flex', 'alignItems': 'flex-start', 'flexWrap': 'wrap', 'gap': '4px',
        'backgroundColor': '#fff8e1', 'border': '1px solid #ffe082',
        'borderRadius': '8px', 'padding': '14px 18px', 'marginBottom': '20px'
    })


# All page values in order
ALL_PAGES = [
    'home', 'model-lab', 'defcon-bonus', 'bonus-consistency', 'defcon',
    'xg', 'underlying', 'value', 'form', 'cs',
    'fixture-ticker', 'fixture-outlook', 'fixtures', 'xcs', 'differentials',
    'captain', 'transfers', 'transfer-planner', 'chip-planner',
    'rivals', 'deadline', 'my-squad', 'squad-builder',
    'shot-profiles', 'matchups', 'chance-quality', 'projections', 'my-rank',
]
assert sorted(PAGE_SECTION) == sorted(ALL_PAGES), 'every page needs a section'

# -----------------------------------------------------------------------------
# NAVIGATION & SIDEBAR — all clientside.
# These used to be server callbacks, so every hamburger tap and nav click made
# a network round trip to Render (two, for the hamburger: toggle -> store ->
# classes) and had to queue behind whatever heavy callback a gunicorn worker
# was already running. None of this needs Python — it's pure show/hide — so
# it now runs in the browser and responds instantly. Page CONTENT callbacks
# that listen to active-page are unchanged and still run server-side.
# -----------------------------------------------------------------------------

def _nav_trigger_js():
    """Shared JS snippet: id of whatever triggered this clientside callback."""
    return """
        var trig = (window.dash_clientside.callback_context.triggered || [])[0];
        var propId = trig ? trig.prop_id : '';
        var trigId = propId.substring(0, propId.lastIndexOf('.'));
        var trigVal = trig ? trig.value : null;
    """


# --- NAV: clicks → active-page store ---
clientside_callback(
    """
    function() {
        var args = Array.prototype.slice.call(arguments);
        var localVal = args[args.length - 1];
        var pages = %s;
        %s
        if (trigId === 'active-page-local') {
            return pages.indexOf(localVal) !== -1 ? localVal : 'home';
        }
        if (trigId.indexOf('nav-') === 0) {
            return trigId.substring(4);
        }
        return window.dash_clientside.no_update;
    }
    """ % (json.dumps(ALL_PAGES), _nav_trigger_js()),
    Output('active-page', 'data'),
    [Input(f'nav-{p}', 'n_clicks') for p in ALL_PAGES],
    Input('active-page-local', 'data'),
    prevent_initial_call=True
)


# --- Home spotlight / stat cards → jump to the full page ---
# Separate from the sidebar router because those Inputs are keyed on
# `nav-<page>` and reusing those ids would duplicate them. Pattern-matching
# ids plus allow_duplicate lets both write to the same store.
clientside_callback(
    """
    function(clicks) {
        var pages = %s;
        %s
        // Re-rendered Home cards fire with n_clicks 0/null — ignore those.
        if (!trigVal) { return window.dash_clientside.no_update; }
        try {
            var page = JSON.parse(trigId).page;
            return pages.indexOf(page) !== -1 ? page : window.dash_clientside.no_update;
        } catch (e) {
            return window.dash_clientside.no_update;
        }
    }
    """ % (json.dumps(ALL_PAGES), _nav_trigger_js()),
    Output('active-page', 'data', allow_duplicate=True),
    Input({'type': 'home-jump', 'page': ALL}, 'n_clicks'),
    prevent_initial_call=True
)


# My Rank's auto-refresh only goes to the server while that page is open
# and the browser tab is in view.
clientside_callback(
    """
    function(n, active) {
        if (active !== 'my-rank' || document.visibilityState !== 'visible') {
            return window.dash_clientside.no_update;
        }
        return n;
    }
    """,
    Output('mr-tick-ok', 'data'),
    Input('mr-tick', 'n_intervals'),
    State('active-page', 'data'),
    prevent_initial_call=True
)


# --- Read saved page from localStorage on load ---
clientside_callback(
    """
    function() {
        var page = null;
        try { page = localStorage.getItem('fpl_active_page'); } catch (e) {}
        return page || 'home';
    }
    """,
    Output('active-page-local', 'data'),
    Input('active-page-local', 'id'),
)

# --- Write active page to localStorage whenever it changes ---
clientside_callback(
    """
    function(page) {
        if (page) {
            try {
                localStorage.setItem('fpl_active_page', page);
                var sec = %s[page];
                var last = JSON.parse(localStorage.getItem('fpl_section_last') || '{}');
                if (sec) { last[sec] = page; }
                localStorage.setItem('fpl_section_last', JSON.stringify(last));
            } catch (e) {}
        }
        return window.dash_clientside.no_update;
    }
    """ % json.dumps(PAGE_SECTION),
    Output('active-page', 'id'),
    Input('active-page', 'data'),
)


# --- PAGES: show the active page; highlight its tab and section ---
clientside_callback(
    """
    function(active) {
        var pages = %s, pageSection = %s, sections = %s;
        var sec = pageSection[active] || 'home';
        var styles = pages.map(function(p) {
            return p === active ? {'display': 'block'} : {'display': 'none'};
        });
        var tabs = pages.map(function(p) { return p === active ? 'tab active' : 'tab'; });
        var secs = sections.map(function(s) { return s === sec ? 'sec-btn active' : 'sec-btn'; });
        var rows = sections.map(function(s) {
            return s === sec ? {'display': 'flex'} : {'display': 'none'};
        });
        // New page starts at the top, with its tab scrolled into view
        setTimeout(function() {
            var area = document.getElementById('content-area');
            if (area) { area.scrollTop = 0; }
            var tab = document.getElementById('nav-' + active);
            var row = document.getElementById('tabs-' + sec);
            if (tab && row) {
                row.scrollLeft = tab.offsetLeft - (row.clientWidth - tab.offsetWidth) / 2;
            }
        }, 0);
        return styles.concat(tabs, secs, rows);
    }
    """ % (json.dumps(ALL_PAGES), json.dumps(PAGE_SECTION), json.dumps(list(SECTION_PAGES))),
    [Output(f'page-{p}', 'style') for p in ALL_PAGES]
    + [Output(f'nav-{p}', 'className') for p in ALL_PAGES]
    + [Output(f'sec-{s}', 'className') for s in SECTION_PAGES]
    + [Output(f'tabs-{s}', 'style') for s in SECTION_PAGES],
    Input('active-page', 'data')
)


# --- SECTIONS: open the page last used in that section (its first page if
# none, or if you tap the section you're already in) ---
clientside_callback(
    """
    function() {
        var args = Array.prototype.slice.call(arguments);
        var active = args[args.length - 1];
        var sectionPages = %s, pageSection = %s;
        %s
        if (!trigVal || trigId.indexOf('sec-') !== 0) { return window.dash_clientside.no_update; }
        var sec = trigId.substring(4), pages = sectionPages[sec];
        if (!pages) { return window.dash_clientside.no_update; }
        if (pageSection[active] === sec) { return pages[0]; }
        var last = {};
        try { last = JSON.parse(localStorage.getItem('fpl_section_last') || '{}'); } catch (e) {}
        return pages.indexOf(last[sec]) !== -1 ? last[sec] : pages[0];
    }
    """ % (json.dumps(SECTION_PAGES), json.dumps(PAGE_SECTION), _nav_trigger_js()),
    Output('active-page', 'data', allow_duplicate=True),
    [Input(f'sec-{s}', 'n_clicks') for s in SECTION_PAGES],
    State('active-page', 'data'),
    prevent_initial_call=True
)


# --- LAZY PAGES: only render a page when it's opened (or its data changed) ---
# Previously every page's callbacks fired on load and every 2 minutes whether
# visible or not, so the page you were actually looking at queued behind ~20
# hidden ones on Render's single worker. Now each page renders the first time
# it's opened, and again only if the data version has moved since — revisiting
# an up-to-date page costs nothing, because its content is still in the DOM.
clientside_callback(
    """
    function(active, version, rendered) {
        var lazy = %s;
        var noUp = window.dash_clientside.no_update;
        var out = lazy.map(function() { return noUp; });
        var idx = lazy.indexOf(active);
        rendered = rendered || {};
        if (!version || idx === -1 || rendered[active] === version) {
            out.push(noUp);
            return out;
        }
        var next = Object.assign({}, rendered);
        next[active] = version;
        out[idx] = version;
        out.push(next);
        return out;
    }
    """ % json.dumps(LAZY_PAGES),
    [Output(f'visit-{p}', 'data') for p in LAZY_PAGES] + [Output('page-rendered', 'data')],
    [Input('active-page', 'data'), Input('data-version', 'data')],
    State('page-rendered', 'data'),
)


# --- Home-screen app: full reload (fresh data and any newly deployed code) ---
clientside_callback(
    """
    function(n) {
        if (n) { window.location.reload(); }
        return window.dash_clientside.no_update;
    }
    """,
    Output('app-refresh-btn', 'title'),
    Input('app-refresh-btn', 'n_clicks'),
    prevent_initial_call=True
)


@callback(
    [Output('gw-status-text', 'children'), Output('last-updated-text', 'children'),
     Output('data-version', 'data')],
    Input('refresh-interval', 'n_intervals')
)
def update_refresh_status(n):
    gw_text, status_text = _refresh_status_text(n)
    last = DATA.get('last_refresh', 0)
    # Changes only when the data does: a full refresh, or the heavy stats
    # phase finishing after startup. Drives lazy page re-renders.
    version = (f"{int(last)}-{int(bool(DATA.get('heavy_loaded', False)))}"
               f"-{DATA.get('shots_version', 0)}-{int(DATA.get('price_tracker_at') or 0)}"
               f"-{DATA.get('model_score_version', 0)}") if last else None
    return gw_text, status_text, version


def _refresh_status_text(n):
    """Check data freshness every 2 minutes. Trigger background refresh if stale."""
    check_and_refresh()
    # The latest gameweek to have started, as on FPL's own site: it moves on
    # at the next deadline. (Home names the one being planned for.)
    nxt = DATA.get('next_gw') or {}
    gw = (nxt if nxt and _deadline_passed(nxt) else DATA.get('current_gw') or nxt).get('id')
    gw_text = f"GW{gw}" if gw else ""
    last = DATA.get('last_refresh', 0)
    if last > 0:
        refresh_time = datetime.fromtimestamp(last, tz=ZoneInfo('Europe/London')).strftime('%H:%M')
        if DATA.get('refreshing', False):
            return gw_text, "Updating now"
        # The page script keeps the minutes counting between checks
        age = html.Span(f"({max(int((time.time() - last) / 60), 0)}m ago)", **{'data-updated': str(int(last * 1000))})
        more = "" if DATA.get('heavy_loaded', False) else html.Span(", more stats loading", className='hdr-long')
        return gw_text, [f"Updated {refresh_time} ", age, more]
    return gw_text, "Loading"


def filter_data(position, team, max_price, min_minutes, positions_allowed=None):
    # Dash number inputs deliver None whenever the typed value is empty or
    # violates min/max/step — comparing a column against None raises and
    # silently kills the whole page. Coerce every input to a safe value.
    min_minutes = 0 if min_minutes is None else min_minutes
    max_price = 20 if max_price in (None, '') else max_price
    position = position or 'All'
    team = team or 'All'

    data = get_data()
    filtered = data['df_active'].copy()
    if positions_allowed:
        filtered = filtered[filtered['position'].isin(positions_allowed)]
    if position != 'All':
        filtered = filtered[filtered['position'] == position]
    if team != 'All':
        filtered = filtered[filtered['team_name'] == team]
    filtered = filtered[filtered['price'] <= max_price]
    filtered = filtered[filtered['minutes'] >= min_minutes]
    return filtered


# --- Pages that load your team, with your pending transfers applied ---
# The Transfer Planner's settings, in solve_plan's order: every page showing
# the plan uses them, so it's the same plan everywhere
PLAN_SETTINGS = [State('ft-set', 'data'), State('tp-plan-gws', 'value'), State('tp-max-hits', 'value'),
                 State('tp-mode', 'value'), State('tp-league', 'value'), State('tp-keep', 'value'),
                 State('tp-avoid', 'value')]


# The free transfers box: a number you set is kept with its gameweek, and the
# box goes back to Auto when the next one comes round
@callback(Output('ft-set', 'data'), Input('tp-ft', 'value'), State('ft-set', 'data'), prevent_initial_call=True)
def save_ft_choice(value, saved):
    new = None if value in (None, '', FT_AUTO) else {'gw': DATA.get('next_gw_num'), 'n': int(value)}
    if new == saved:
        raise PreventUpdate
    return new


@callback(Output('tp-ft', 'value'), Input('data-version', 'data'), [State('ft-set', 'data'), State('tp-ft', 'value')],
          prevent_initial_call=True)
def show_ft_choice(_version, saved, shown):
    want = ft_choice_for(saved, DATA.get('next_gw_num'))
    if want == shown:
        raise PreventUpdate
    return want


# HOME TAB (dynamic - rebuilds from fresh DATA on each interval tick)
@callback(
    Output('home-content', 'children'),
    Input('visit-home', 'data'),
    prevent_initial_call=True
)
def update_home_tab(n):
    """Rebuild the entire Home tab from current DATA so it reflects refreshed data."""
    _need_visit(n)
    data = get_data()
    df_now = data.get('df_active', pd.DataFrame())
    current_gw_now = data.get('current_gw')
    total_mgrs = data.get('total_managers', 0)

    # Both are null until a gameweek has actually been scored — `or 0` is unsafe
    # for NaN but these are plain ints/None from JSON, so an explicit check is fine.
    avg_gw = (current_gw_now or {}).get('average_entry_score')
    highest_gw = (current_gw_now or {}).get('highest_score')
    avg_gw = 0 if avg_gw is None else avg_gw
    highest_gw = 0 if highest_gw is None else highest_gw

    # Top players
    top_scorer_now = df_now.nlargest(1, 'total_points').iloc[0] if len(df_now) > 0 else None
    most_selected_now = df_now.nlargest(1, 'ownership').iloc[0] if len(df_now) > 0 else None
    _home_thr = adaptive_min_minutes(450, current_gw_now['id'] if current_gw_now else 0)
    best_value_now = df_now[df_now['minutes'] >= _home_thr].nlargest(1, 'points_per_million').iloc[0] if len(
        df_now[df_now['minutes'] >= _home_thr]) > 0 else None
    top_form_now = df_now.nlargest(1, 'form').iloc[0] if len(df_now) > 0 else None

    # Most captained
    most_cap_id = current_gw_now.get('most_captained') if current_gw_now else None
    most_cap = None
    if most_cap_id:
        match = df_now[df_now['id'] == most_cap_id]
        if len(match) > 0:
            most_cap = match.iloc[0]

    # Most vice-captained
    most_vice_id = current_gw_now.get('most_vice_captained') if current_gw_now else None
    most_vice = None
    if most_vice_id:
        match = df_now[df_now['id'] == most_vice_id]
        if len(match) > 0:
            most_vice = match.iloc[0]

    # Chip usage — THIS gameweek
    chips = current_gw_now.get('chip_plays', []) if current_gw_now else []
    total_chips = sum(c['num_played'] for c in chips) if chips else 0

    # Chip usage — SEASON TO DATE, summed across every gameweek. The card
    # above is a weekly snapshot; this is how much of the game has spent each
    # chip so far, which is the number people actually mean.
    season_chips = summarise_chip_usage(data.get('bootstrap_data'))

    gw_label = f"GW{current_gw_now['id']}" if current_gw_now else "This GW"
    return html.Div([
        _home_section_head("Player spotlights", "Who the game is backing, and who's delivering",
                           'captain', 'Captaincy'),
        html.Div([
            _home_person(most_cap, "Most captained", html.Span(f"The most popular captain in {gw_label}")),
            _home_person(most_vice, "Most vice-captained", html.Span(f"The most popular vice in {gw_label}")),
            _home_person(top_scorer_now, "Top scorer", [html.B(
                f"{int(top_scorer_now['total_points'])}" if top_scorer_now is not None else ''), " points"]),
            _home_person(most_selected_now, "Most selected", [html.B(
                f"{most_selected_now['ownership']:.1f}%" if most_selected_now is not None else ''), " owned"]),
            _home_person(best_value_now, "Best value", [html.B(
                f"{best_value_now['points_per_million']:.2f}" if best_value_now is not None else ''),
                " points per £m"], 'value', 'Value'),
            _home_person(top_form_now, "In form", [html.B(
                f"{top_form_now['form']:.1f}" if top_form_now is not None else ''), " form"],
                         'form', 'Form'),
        ], className='people-grid'),

        _home_section_head("Chips", f"Played in {gw_label}, and the share of teams that have used each "
                           f"so far (two chip sets a season, so a share can pass 100%)",
                           'chip-planner', 'Chip planner'),
        _home_chips(chips, season_chips),

        _home_section_head(f"{gw_label} across FPL", "How every manager in the game got on"),
        html.Div([
            _home_tile("Average", f"{avg_gw} pts", "Across every team"),
            _home_tile("Highest", f"{highest_gw} pts", "Best score of the week"),
            _home_tile("Chips played", f"{total_chips:,}" if total_chips else "–", f"In {gw_label}"),
            _home_tile("Managers", f"{total_mgrs:,}", "Playing worldwide"),
        ], className='tile-grid'),
        _home_model_strip(data.get('model_scoreboard') or {}),
    ])


def _countdown_text(deadline_utc, now=None):
    secs = (deadline_utc - (now or datetime.now(timezone.utc))).total_seconds()
    if secs <= 0:
        return "Passed"
    d, h, m = int(secs // 86400), int(secs % 86400 // 3600), int(secs % 3600 // 60)
    if secs < 60:
        return "<1m"
    return f"{d}d {h}h {m}m" if d else (f"{h}h {m}m" if h else f"{m}m")


def _home_title(next_gw):
    if not next_gw or _deadline_passed(next_gw):
        cur = (DATA.get('current_gw') or {}).get('name')
        return [html.H1((next_gw or {}).get('name') or cur or "Season complete"),
                html.P("Under way. Next week's plan appears once FPL opens the next gameweek." if next_gw
                       else "No more deadlines this season.", className='home-hero-sub')]
    deadline = datetime.fromisoformat(next_gw['deadline_time'].replace('Z', '+00:00'))
    local = deadline.astimezone(ZoneInfo('Europe/London'))
    return [html.H1(next_gw['name']),
            html.P([
                # The page script re-counts every element carrying data-deadline
                html.B(_countdown_text(deadline), **{'data-deadline': deadline.isoformat()}),
                f" to the deadline, {local.strftime('%A')} {local.day} {local.strftime('%B')} at "
                f"{local.strftime('%H:%M')}"], className='home-hero-sub')]


def flagged_players(ids):
    """[(id, name, news, chance of playing 0-100)] for the injured, suspended
    and doubtful among these players, the least likely to play first."""
    dfa = DATA.get('df_active', pd.DataFrame())
    if dfa is None or dfa.empty:
        return []
    mine = dfa[dfa['id'].isin([int(i) for i in ids])]
    mine = mine.assign(_a=pd.to_numeric(mine.get('avail_pct'), errors='coerce').fillna(100))
    return [(int(r.id), r.web_name, r.news or f'{r.avail_pct:.0f}% chance of playing', float(r.avail_pct))
            for r in mine[mine['_a'] < 100].sort_values('_a').itertuples()]


def _home_news(line):
    """The Team news row: who in your squad might not play."""
    bad = flagged_players(line['xi'] + line['bench'])
    if not bad:
        return html.Div([html.Dt("Team news"), html.Dd(html.P("Nobody in your squad is flagged.", className='hh-ok'))])
    where = lambda i: "captain" if i == line['cap'] else "starting" if i in line['xi'] else "on your bench"
    title = (f"{bad[0][1]} {'is out' if bad[0][3] <= 0 else 'is a doubt'}" if len(bad) == 1 else
             f"{len(bad)} players flagged")
    return html.Div([html.Dt("Team news"), html.Dd([
        html.Div(title, className='hh-t'),
        *[html.P([html.B(n) if len(bad) > 1 else None, f"{', ' if len(bad) > 1 else ''}{where(i)}: {news}"
                  if len(bad) > 1 else f"{where(i).capitalize()}. {news}"]) for i, n, news, _ in bad]])], className='warn')


def _home_week(got):
    """Your transfer, captain and chip, as headlines, and who's a doubt."""
    q, chip, line = got
    now, name = q['plan']['weeks'][0], q['info']['web_name'].to_dict()
    pts = q['proj'][q['gws'][0]].to_dict()
    if chip['squad'] or chip['xi']:
        move, why = f"None: play your {CHIP_LABELS[chip['chip']]}", "It builds the team shown here."
    elif now['in']:
        pairs = q['pairs'](now)
        move = [html.Div(f"Sell {name[o]}, buy {name[i]}") for o, i in pairs]
        gain = sum(q['proj'].loc[i].sum() - q['proj'].loc[o].sum() for o, i in pairs)
        why = f"{gain:.1f} more projected points over {len(q['gws'])} gameweeks" + (
            f", for a {HIT_COST * now['hits']} point hit" if now['hits'] else "")
    else:
        move, why = no_transfer_reason(now, q['max_hits'])
    row = lambda k, t, w: html.Div([html.Dt(k), html.Dd([html.Div(t, className='hh-t'), html.P(w) if w else None])])
    return html.Dl([
        row("Transfer", move, why),
        row("Captain", name[line['cap']], f"{pts.get(line['cap'], 0):.1f} projected, before doubling. "
                                         f"Vice-captain {name.get(line['vice'], '-')}."),
        row("Chip", f"Play your {CHIP_LABELS[chip['chip']]}" if chip['chip'] else "Don't play one", None),
        _home_news(line),
    ], className='hh-week')


def _home_pitch(got=None):
    """The team to pick, laid out as it lines up."""
    if got is None:
        return html.Div([html.Div(className='pitch-row') for _ in range(4)], className='pitch empty')
    q, chip, line = got
    info, pts = q['info'], q['proj'][q['gws'][0]].to_dict()
    new = set(q['plan']['weeks'][0]['in']) if not (chip['squad'] or chip['xi']) else set()
    doubt = {i for i, *_ in flagged_players(line['xi'])}
    rows = []
    for ps in ('GKP', 'DEF', 'MID', 'FWD'):
        ids = sorted([i for i in line['xi'] if info.at[i, 'position'] == ps], key=lambda i: -pts.get(i, 0))
        rows.append(html.Div([
            html.Div([html.I(className='pl-flag', title="Injury doubt") if i in doubt else None,
                      html.Div(info.at[i, 'web_name'], className='pl-n'),
                      html.Div(f"{pts.get(i, 0) * (1 if i != line['cap'] else 3 if chip['chip'] == '3xc' else 2):.1f}", className='pl-p')],
                     className='pl' + (' cap' if i == line['cap'] else ' new' if i in new else ''))
            for i in ids], className='pitch-row'))
    total = sum(pts.get(i, 0) for i in line['xi']) + pts.get(line['cap'], 0) * (2 if chip['chip'] == '3xc' else 1)
    key = [html.Span([html.I(className='cap'), "Captain, points " + ("tripled" if chip['chip'] == '3xc' else "doubled")])]
    if new & set(line['xi']):
        key.append(html.Span([html.I(className='new'), "New signing"]))
    if doubt:
        key.append(html.Span([html.I(className='doubt'), "Injury doubt"]))
    return html.Div([
        html.Div([html.B(f"{total:.0f} points"), " projected for your best XI"], className='pitch-head'),
        html.Div(rows, className='pitch'), html.Div(key, className='pitch-key')])


def _nth(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _home_league(place, aimed, chosen=True):
    """One mini-league: where you stand and what it takes to move up. aimed:
    it's the league the app's advice is trying to win. chosen: there is one."""
    me, above, below, left = place['me'], place['above'], place['below'], place['left']
    pt = lambda n: f"{n:,} point{'s' if n != 1 else ''}"
    if above:
        near, lead = above[0], above[-1]
        say = f"{pt(near['gap'])} behind {near['player_name']}"
        say += f" and {lead['gap']:,} behind {lead['player_name']} at the top." if lead is not near else "."
        if left:
            each = near['gap'] / left
            say += (f" With {left} gameweek{'s' if left != 1 else ''} left, that's "
                    + (f"{round(each, 1):g} point{'' if round(each, 1) == 1 else 's'} a week to catch "
                       f"{near['player_name']}." if each >= 0.95 else
                       f"less than a point a week to catch {near['player_name']}."))
    elif below:
        say = f"You lead by {pt(-below[0]['gap'])} from {below[0]['player_name']}."
    else:
        say = "You're level at the top."
    rows = [html.Tr([
        html.Td(r['place'], className='num'),
        html.Td([html.Div("You" if r['you'] else r['player_name'], className='nm'), html.Div(r['entry_name'], className='sub')]),
        html.Td(f"{r.get('event_total') or 0}", className='num wk'),
        html.Td(f"{r.get('total') or 0:,}", className='num tot'),
        html.Td("" if r['you'] else "level" if not r['gap'] else f"{abs(r['gap']):,} {'ahead' if r['gap'] > 0 else 'behind'}",
                className='num'),
    ], className='you' if r['you'] else '') for r in place['rows']]
    return html.Div([
        html.Div([html.H2(f"{_nth(me['place'])} in {place['name']}"), html.P(say),
                  html.P("★ Your advice aims to win this league." if aimed else
                         "Just a look: your advice still aims at your ★ league." if chosen else
                         "Your advice isn't aimed at a league yet.", className='hl-aim'),
                  html.Div([_home_jump("Compare squads with your rivals", 'rivals'),
                            html.Button("Aim my advice at this league", id={'type': 'home-aim', 'n': 0}, n_clicks=0,
                                        className='link-btn', style={'display': 'none'} if aimed else {})],
                           className='hl-links')], className='hl-say'),
        html.Table([html.Thead(html.Tr([html.Th(""), html.Th("Manager"), html.Th("Last week", className='num wk'),
                                        html.Th("Total", className='num'), html.Th("From you", className='num')])),
                    html.Tbody(rows)], className='hl-table'),
    ], className='home-league')


@callback(
    [Output('home-title', 'children'), Output('home-week', 'children'), Output('home-pitch', 'children'),
     Output('home-setup', 'style'), Output('home-poll', 'disabled')],
    [Input('active-page', 'data'), Input('saved-team-id', 'data'), Input('saved-league-id', 'data'),
     Input('pending-transfers', 'modified_timestamp'), Input('data-version', 'data'),
     Input('home-poll', 'n_intervals')],
    [*PLAN_SETTINGS, State('pending-transfers', 'data')],
)
@with_pending
def home_week_view(active, team_id, league_id, _ts, version, _n, *settings):
    """The top of Home. Shows the last answer straight away and works out a
    new one in the background, checked for by home-poll."""
    if active not in (None, 'home') or not version:
        raise PreventUpdate                  # typing an ID on another page, or data still loading
    title, nxt = _home_title(DATA.get('next_gw')), DATA.get('next_gw') or {}
    show, hide = {}, {'display': 'none'}
    if not team_id:
        return title, None, _home_pitch(), show, True
    settings = list(settings)
    settings[4] = league_id or settings[4]
    key = _week_key(team_id, settings)
    with _WEEK_LOCK:
        hit = _WEEK_CACHE.get(key)
        old = hit or max((v for v in _WEEK_CACHE.values() if v[1] == int(team_id)), key=lambda v: v[0], default=None)
    # An answer with something missing (FPL not replying) is soon tried again
    whole = bool(hit) and not isinstance(hit[2], str)
    fresh = bool(hit) and time.time() - hit[0] < (WEEK_CACHE_SECS if whole else 120)
    if not fresh:
        start_week_job(key, team_id, settings)
        if ctx.triggered_id == 'home-poll':
            raise PreventUpdate              # still working: leave the page as it is
    if not old:
        return title, html.P("Working out your week. This can take up to a minute.", className='hh-say'), \
            _home_pitch(), hide, False
    got = old[2]
    if isinstance(got, str) or _deadline_passed(nxt):
        note = got if isinstance(got, str) else None
        return title, html.P(note, className='hh-say') if note else None, _home_pitch(), hide, fresh
    return title, _home_week(got), _home_pitch(got), hide, fresh


@callback(
    [Output('home-league-pick', 'options'), Output('home-league-pick', 'value'), Output('home-league-pick', 'style')],
    [Input('active-page', 'data'), Input('saved-team-id', 'data'), Input('saved-league-id', 'data'),
     Input('data-version', 'data')],
    State('home-league-pick', 'value'),
)
def home_leagues(active, team_id, saved, version, now):
    """The leagues to switch between, the one you're trying to win first."""
    if active not in (None, 'home') or not version:
        raise PreventUpdate
    saved = int(saved) if saved else None
    found = my_leagues(team_id) if team_id else []
    if saved and saved not in [g['id'] for g in found or []]:
        found = [{'id': saved, 'name': f"League {saved}"}, *(found or [])]
    found = sorted(found or [], key=lambda g: g['id'] != saved)
    options = [{'label': ("★ " if g['id'] == saved else "") + g['name'], 'value': g['id']} for g in found]
    keep = now if ctx.triggered_id == 'active-page' and now in [g['id'] for g in found] else None
    return options, keep or (found[0]['id'] if team_id and found else None), {} if len(found) > 1 else {'display': 'none'}


@callback(
    Output('home-league', 'children'),
    [Input('home-league-pick', 'value'), Input('saved-league-id', 'data'), Input('data-version', 'data')],
    State('saved-team-id', 'data'),
)
def home_league_view(league_id, saved, version, team_id):
    if not league_id or not team_id or not version:
        return None
    place = my_place(league_id, team_id)
    if not place:
        return html.P("FPL didn't return this league's table. Try again in a minute, or check the league ID on "
                      "This week.", className='hl-none')
    return _home_league(place, bool(saved) and int(saved) == int(league_id), bool(saved))


# "Aim my advice at this league": fills the hidden league box, which every
# other league box and the saved ID follow
clientside_callback(
    "function(n, pick) { return n[0] && pick ? pick : window.dash_clientside.no_update; }",
    Output('home-league-id', 'value', allow_duplicate=True),
    Input({'type': 'home-aim', 'n': ALL}, 'n_clicks'), State('home-league-pick', 'value'), prevent_initial_call=True,
)

# Comparing squads opens the league you were looking at
clientside_callback(
    """function(clicks, pick) {
        var t = window.dash_clientside.callback_context.triggered[0];
        return t && t.value && t.prop_id.indexOf('"rivals"') !== -1 && pick ? pick : window.dash_clientside.no_update;
    }""",
    Output('rv-league-id', 'value', allow_duplicate=True),
    Input({'type': 'home-jump', 'page': ALL}, 'n_clicks'), State('home-league-pick', 'value'), prevent_initial_call=True,
)


def _home_model_strip(board):
    """Model vs FPL in one row; the full scoreboard is in the Model lab."""
    if not board.get('gws'):
        return html.Div([
            html.Div([
                html.P("Model vs FPL's projections", className='tile-label'),
                html.Div("Tracking has started. The first head-to-head appears once a gameweek with "
                         "saved projections has finished.", className='model-verdict'),
                _home_jump("Model lab", 'model-lab'),
            ], style={'gridColumn': '1 / -1'}),
        ], className='model-strip')
    gws = board['gws']
    beats = board['rmse_model'] < board['rmse_fpl']
    pct = (1 - board['rmse_model'] / board['rmse_fpl']) * 100 if board['rmse_fpl'] else 0
    verdict = (f"The model is ahead: its typical error is {pct:.0f}% lower than FPL's xP."
               if beats else
               f"FPL's xP is ahead: its typical error is {abs(pct):.0f}% lower than the model's.")

    def pair(label, model_val, fpl_val, model_better, unit=''):
        return html.Div([
            html.P(label, className='tile-label'),
            html.Div([
                html.B(f"{model_val}{unit}", className='win' if model_better else ''),
                html.Span(f"vs {fpl_val}{unit} FPL"),
            ], className='model-pair'),
        ])

    return html.Div([
        html.Div([
            html.P(f"Model vs FPL | {gws} gameweek{'s' if gws != 1 else ''}", className='tile-label'),
            html.Div(verdict, className='model-verdict'),
            _home_jump("Full scoreboard", 'model-lab'),
        ]),
        pair("Typical error", f"{board['rmse_model']:.2f}", f"{board['rmse_fpl']:.2f}", beats),
        pair("Top 10 picks", f"{board['top10_model']:.1f}", f"{board['top10_fpl']:.1f}",
             board['top10_model'] > board['top10_fpl'], ' pts'),
        pair("Captain test", f"{board['cap_model_pts']}", f"{board['cap_fpl_pts']}",
             board['cap_model_pts'] > board['cap_fpl_pts'], ' pts'),
    ], className='model-strip')


def _home_tile(label, value, sub):
    return html.Div([html.P(label, className='tile-label'), html.Div(value, className='tile-value'),
                     html.Div(sub, className='tile-sub')], className='tile')


def _home_section_head(title, sub, page=None, link=None):
    return html.Div([
        html.Div([html.H2(title), html.P(sub)]),
        _home_jump(link, page) if page else None,
    ], className='section-head')


def _home_person(player, tag, stat, page=None, link=None):
    """Spotlight card. With `page`, the whole card opens that page (the link's
    click area is stretched over the card in CSS)."""
    if player is None:
        return html.Div([html.Div([html.Span(tag, className='person-tag'),
                                   html.Div("Not available yet", className='person-meta')],
                                  className='person-body')], className='person')
    return html.Div([
        player_photo_img(player, style={'width': '54px', 'height': '68px'}),
        html.Div([
            html.Span(tag, className='person-tag'),
            html.Div(player['web_name'], className='person-name'),
            html.Div(f"{player['team_name']} | {player['position']} | £{player['price']:.1f}m",
                     className='person-meta'),
            html.Div([html.Div(stat, className='person-stat'),
                      _home_jump(link, page, 'link-btn person-link') if page else None],
                     className='person-foot'),
        ], className='person-body'),
    ], className='person' + (' linked' if page else ''))


def _home_chips(chips, season_chips):
    this_gw = {chip_name_map.get(c['chip_name'], c['chip_name']): c['num_played'] for c in (chips or [])}
    rows = season_chips.get('rows') or [{'chip': n, 'played': 0, 'pct': 0.0} for n in this_gw]
    if not rows:
        return html.Div("No chip data yet.", className='tile', style={'marginBottom': '28px'})
    return html.Div([
        html.Div([
            html.Div(r['chip'], className='chip-name'),
            html.Div(f"{this_gw.get(r['chip'], 0):,}", className='chip-num'),
            html.Div(f"This GW | {r['pct']:.1f}% of teams this season", className='chip-sub'),
            html.Div(html.Div(style={'width': f"{min(r['pct'], 100):.1f}%"}), className='chip-bar'),
        ], className='chip-tile')
        for r in rows
    ], className='chip-row')


# RANK CONGESTION TOOL
OVERALL_PAGE_SIZE = 50                  # managers per overall-standings page
# Distances above/below you on the Rank Tracker: the five largest of these
# that fit above your rank (capped at 500k), so ~268k shows
# 25k/50k/100k/150k/250k and ~1M shows 50k/100k/150k/250k/500k.
RANK_LADDER = (1, 2, 5, 10, 25, 50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000,
               50_000, 100_000, 150_000, 250_000, 500_000)


def rank_ladder_steps(rank, n=5):
    fit = [d for d in RANK_LADDER if d < rank]
    return fit[-n:] if len(fit) >= n else list(RANK_LADDER[:n])


def fetch_overall_position(position):
    """(points, team name) of the manager at this position in the overall
    standings (ties share a rank number, so the position — FPL's rank_sort —
    is matched, falling back to the nearest one on the page). (None, None)
    if FPL doesn't answer."""
    try:
        page = (int(position) - 1) // OVERALL_PAGE_SIZE + 1
        r = requests.get(f"{FPL_BASE_URL}/leagues-classic/{OVERALL_LEAGUE_ID}/standings/",
                         params={'page_standings': page}, timeout=10)
        r.raise_for_status()
        rows = (r.json().get('standings') or {}).get('results') or []
    except Exception as e:
        print(f"Error fetching overall position {position}: {e}")
        return None, None
    if not rows:
        return None, None
    pos = lambda e: e.get('rank_sort') or e.get('rank') or 0
    best = min(rows, key=lambda e: abs(pos(e) - int(position)))
    return best.get('total'), best.get('entry_name')


# Round-number ranks shown as milestones on My Rank: the four nearest above
# you, and the first one below.
RANK_MILESTONES = (1, 10, 100, 1_000, 5_000, 10_000, 50_000, 100_000, 250_000, 500_000,
                   1_000_000, 2_000_000, 3_000_000, 5_000_000, 10_000_000)


# Milestones drawn on My Rank's track: the nearest below you and up to five above
TRACK_MILESTONES = (100, 1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000,
                    10_000_000)


def _milestone_track(my_pts, marks):
    """A points scale with each milestone rank at the points it holds now and
    you on it. marks: [(rank, points)]. Labels that would collide are left
    off (the table below has every number). None when there's nothing to draw."""
    marks = sorted(((r, p) for r, p in marks if p is not None), key=lambda m: m[1])
    if my_pts is None or not marks:
        return None
    lo, hi = min([p for _, p in marks] + [my_pts]), max([p for _, p in marks] + [my_pts])
    span = max(hi - lo, 1)
    pct = lambda v: 4 + (v - lo) / span * 92
    nxt = min((m for m in marks if m[1] > my_pts), key=lambda m: m[1], default=None)
    you = pct(my_pts)
    # The next level always gets its label; others only where they won't touch
    # one already placed: 15% of the width apart on a phone, 6% on wider screens
    placed = {15: [pct(nxt[1])] if nxt else [], 6: [pct(nxt[1])] if nxt else []}
    items = []
    for r, p in marks:
        x = pct(p)
        is_next = bool(nxt and r == nxt[0])
        fits = {}
        for gap, at in placed.items():
            fits[gap] = is_next or all(abs(x - q) >= gap for q in at)
            if fits[gap] and not is_next:
                at.append(x)
        cls = ('mt-mark' + (' next' if is_next else '')
               + ('' if fits[15] else ' quiet-sm' if fits[6] else ' quiet'))
        items.append(html.Div([
            html.Div(_rank_short(r), className='mt-lab'),
            html.Div(className='mt-tick'),
            html.Div(f"{p:,}", className='mt-pts'),
        ], className=cls, style={'left': f"{x:.2f}%"}))
    head = (html.Div([html.Span("Next level", className='mt-next-l'),
                      html.Span([html.B(f"Top {_rank_short(nxt[0])}"),
                                 html.Span(f" in {nxt[1] - my_pts:,} pt{'s' if nxt[1] - my_pts != 1 else ''}",
                                           className='mt-next-gap')])], className='mt-head')
            if nxt else
            html.Div([html.Span("Next level", className='mt-next-l'),
                      html.B("You're above every milestone shown")], className='mt-head'))
    return html.Div([
        head,
        html.Div([
            html.Div(className='mt-line'),
            html.Div(className='mt-fill', style={'width': f"{you:.2f}%"}),
            *items,
            html.Div([html.Div(className='mt-dot'), html.Div(f"You {my_pts:,}", className='mt-you')],
                     className='mt-me', style={'left': f"{you:.2f}%"}),
        ], className='mt-track', role='img',
           **{'aria-label': f"You are on {my_pts:,} points"
                            + (f", {nxt[1] - my_pts:,} behind the top {_rank_short(nxt[0])}" if nxt else "")}),
    ], className='mt-wrap')


def _rank_short(n):
    return (f"{n // 1_000_000}M" if n >= 1_000_000 and n % 1_000_000 == 0 else
            f"{n // 1_000}k" if n >= 1_000 and n % 1_000 == 0 else f"{n:,}")


def _pts_gap(gap):
    """'12 behind' / '3 ahead' / 'level', from points theirs minus yours."""
    if gap > 0:
        return f"{gap:,} pt{'s' if gap != 1 else ''} behind"
    if gap < 0:
        return f"{-gap:,} pt{'s' if gap != -1 else ''} ahead"
    return "level on points"


def _rank_axis_range(best, worst, log):
    """Reversed y range (better ranks at the top) with room above the best
    point for its label and a little below the worst."""
    if log:
        lo, hi = np.log10(max(best, 1)), np.log10(max(worst, 1))
        pad = max(hi - lo, 0.2)
        return [hi + pad * 0.06, lo - pad * 0.16]
    pad = max(worst - best, 1)
    return [worst + pad * 0.06, max(best - pad * 0.16, 0)]


def _rank_chart(rows):
    """Overall rank each gameweek (better ranks plot higher), best one marked."""
    xs = [r['event'] for r in rows]
    ys = [r['overall_rank'] for r in rows]
    best = min(rows, key=lambda r: r['overall_rank'])
    fig = go.Figure(go.Scatter(
        x=xs, y=ys, mode='lines+markers', line=dict(color=COLORS['primary'], width=3),
        marker=dict(size=7, color=COLORS['primary']),
        customdata=[[r.get('points', 0), r.get('rank') or 0, r.get('total_points', 0)] for r in rows],
        # %{x} already carries the axis's 'GW' prefix
        hovertemplate=('%{x}: overall rank %{y:,}<br>%{customdata[0]} pts that week '
                       '(GW rank %{customdata[1]:,})<br>%{customdata[2]:,} total<extra></extra>')))
    # Label above the best point, nudged inwards at either end, and allowed to
    # draw into the margin so it is never clipped
    pos = ('top right' if best['event'] == xs[0] else 'top left' if best['event'] == xs[-1]
           else 'top center')
    fig.add_trace(go.Scatter(x=[best['event']], y=[best['overall_rank']], mode='markers+text',
                             marker=dict(size=13, color='#00c46a', line=dict(width=2, color='white')),
                             text=[f"Best {best['overall_rank']:,}"], textposition=pos,
                             textfont=dict(color='#0a7d47', size=12), hoverinfo='skip', cliponaxis=False))
    spread = max(ys) / max(min(ys), 1)
    fig.update_layout(
        template='plotly_white', height=300, margin=dict(l=10, r=10, t=44, b=30), showlegend=False,
        font=dict(family=FONT_FAMILY),
        xaxis=dict(title=None, dtick=1 if len(xs) <= 20 else 2, tickprefix='GW', fixedrange=True,
                   range=[xs[0] - 0.5, xs[-1] + 0.5]),
        yaxis=dict(type='log' if spread > 4 else 'linear', tickformat=',d', fixedrange=True, title=None,
                   range=_rank_axis_range(min(ys), max(ys), spread > 4)))
    return dcc.Graph(figure=fig, config={'displayModeBar': False}, style={'height': '300px'})


@callback(
    [Output('mr-content', 'children'), Output('mr-spin', 'children')],
    [Input('visit-my-rank', 'data'), Input('mr-go', 'n_clicks'),
     Input('mr-team-id', 'value'), Input('mr-target', 'value')],
    prevent_initial_call=True
)
def load_my_rank(visit, _n, team_id, target):
    _need_visit(visit)
    return render_my_rank(team_id, target), None


@callback(
    Output('mr-content', 'children', allow_duplicate=True),
    Input('mr-tick-ok', 'data'),
    [State('mr-team-id', 'value'), State('mr-target', 'value')],
    prevent_initial_call=True
)
def refresh_my_rank(_tick, team_id, target):
    """Quiet refresh every couple of minutes while My rank is open (no
    spinner, the page just updates)."""
    if not team_id:
        raise PreventUpdate
    return render_my_rank(team_id, target)


def render_my_rank(team_id, target):
    if not team_id:
        return html.P("Enter your FPL team ID above. It's the number in your team's web address, and "
                      "it's remembered across pages.", className='tp-hint', style={'textAlign': 'center'})
    try:
        team_id = int(team_id)
    except (TypeError, ValueError):
        return html.P("That doesn't look like a team ID.", style={'color': COLORS['danger_text']})
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_entry, f_hist = ex.submit(fetch_team_entry, team_id), ex.submit(fetch_entry_history, team_id)
        entry, history = f_entry.result(), f_hist.result()
    checked = datetime.now(ZoneInfo('Europe/London')).strftime('%H:%M')
    if not entry:
        return html.P("Couldn't load that team from FPL. Check the team ID, or try again shortly.",
                      style={'color': COLORS['danger_text']})
    rank = entry.get('summary_overall_rank')
    if not rank:
        return html.P("No overall rank yet. FPL gives one after your first gameweek is played.",
                      className='tp-hint', style={'textAlign': 'center'})
    rank = int(rank)
    data = get_data()
    total = int(data.get('total_managers') or 0) or None
    try:
        target = int(target) if target else None
    except (TypeError, ValueError):
        target = None
    bad_target = None
    if target and (target < 1 or (total and target > total)):
        bad_target = (f"There's no rank {target:,} to compare with: ranks run from 1 to {total:,}."
                      if total else None)
        target = None
    rows = [dict(r) for r in ((history or {}).get('current') or []) if r.get('overall_rank')]
    # The profile summary is FPL's latest figure; the history's row for the
    # gameweek in progress can lag well behind it. Use the summary for that
    # gameweek so the movement tile and the chart's last point agree with
    # the rank shown.
    ev = entry.get('current_event')
    if ev:
        now = {'event': ev, 'overall_rank': rank,
               'total_points': entry.get('summary_overall_points'),
               'points': entry.get('summary_event_points'), 'rank': entry.get('summary_event_rank')}
        cur = next((r for r in rows if r['event'] == ev), None)
        if cur:
            cur.update({k: v for k, v in now.items() if v is not None})
        elif not rows or rows[-1]['event'] < ev:
            rows.append(now)
    left = max(38 - int((data.get('current_gw') or {}).get('id') or 0), 0)

    # --- Positions to read from the overall standings
    steps = rank_ladder_steps(rank)
    above = [rank - d for d in reversed(steps) if rank - d >= 1]
    below = [rank + d for d in steps if not total or rank + d <= total]
    ms_above = sorted([m for m in RANK_MILESTONES if m < rank], reverse=True)[:4]
    ms_below = [m for m in RANK_MILESTONES if m > rank and (not total or m <= total)][:1]
    tr_above = sorted([m for m in TRACK_MILESTONES if m < rank], reverse=True)[:5]
    tr_below = [m for m in TRACK_MILESTONES if m > rank and (not total or m <= total)][:1]
    wanted = sorted(set(above + [rank] + below + ms_above + ms_below + tr_above + tr_below
                        + ([target] if target else [])))
    with ThreadPoolExecutor(max_workers=8) as ex:
        found = dict(zip(wanted, ex.map(fetch_overall_position, wanted)))
    my_pts = found[rank][0]
    if my_pts is None:
        my_pts = entry.get('summary_overall_points')

    # --- Headline tiles
    pct = (rank / total * 100) if total else None
    pct_txt = (f"Top {pct:.1f}%" if pct is not None and pct >= 0.1 else
               f"Top {pct:.2f}%" if pct is not None else "")
    tiles = [_home_tile("Overall rank", f"{rank:,}",
                        f"{pct_txt} of {total:,} managers" if total else "")]
    if len(rows) >= 2:
        moved = rows[-2]['overall_rank'] - rows[-1]['overall_rank']
        tiles.append(html.Div([
            html.P(f"Since GW{rows[-2]['event']}", className='tile-label'),
            html.Div(("▲ " if moved > 0 else "▼ " if moved < 0 else "") + f"{abs(moved):,}",
                     className='tile-value', style={'color': COLORS['success_text'] if moved > 0 else
                                                    COLORS['danger_text'] if moved < 0 else None}),
            html.Div(f"from {rows[-2]['overall_rank']:,}", className='tile-sub')], className='tile'))
    gw_pts = entry.get('summary_event_points')
    gw_rank = entry.get('summary_event_rank')
    if ev:
        tiles.append(_home_tile(f"GW{ev} points", f"{gw_pts if gw_pts is not None else '—'}",
                                f"Gameweek rank {gw_rank:,}" if gw_rank else ""))
    best = min(rows, key=lambda r: r['overall_rank']) if rows else None
    tiles.append(_home_tile("Total points", f"{int(entry.get('summary_overall_points') or 0):,}",
                            f"Best rank {best['overall_rank']:,} (GW{best['event']})" if best else ""))
    head = html.Div(tiles, className='tile-grid mr-tiles')

    # --- Rank over the season
    chart = None
    if len(rows) >= 2:
        chart = html.Div([
            html.Div([html.Div([html.H3("Rank over the season"),
                                html.P("Your overall rank after each gameweek. Better ranks plot higher.")])],
                     className='lab-card-head'),
            _rank_chart(rows)], style=CARD_STYLE)

    # --- Milestones
    def mrow(label, pos, cls=''):
        pts = found.get(pos, (None, None))[0]
        if pts is None or my_pts is None:
            return html.Tr([html.Td(label), html.Td('—', className='num'), html.Td("couldn't read")],
                           className=cls)
        gap = pts - my_pts
        extra = (f" ({gap / left:.1f} a week over {left} gameweeks left)"
                 if gap > 0 and left and pos < rank else "")
        return html.Tr([html.Td(label), html.Td(f"{pts:,}", className='num'),
                        html.Td(_pts_gap(gap) + extra, className='gap ' + ('behind' if gap > 0 else
                                                                         'ahead' if gap < 0 else ''))],
                       className=cls)
    mrows = [mrow(f"Top {_rank_short(m)}", m) for m in ms_above[::-1]]
    if target and target != rank:
        mrows.append(mrow(f"Rank {target:,} (yours to compare)", target, 'mine'))
    mrows += [mrow(f"Top {_rank_short(m)}", m, 'below') for m in ms_below]
    track = _milestone_track(my_pts, [(m, found.get(m, (None,))[0]) for m in tr_below + tr_above])
    miles = html.Div([
        html.Div([html.Div([html.H3("Milestones"),
                            html.P(f"Points held by the manager at each rank right now, against your "
                                   f"{my_pts:,}." if my_pts is not None else "Points at each rank right now.")])],
                 className='lab-card-head'),
        track,
        html.Div(html.Table([html.Thead(html.Tr([html.Th('Rank'), html.Th('Points'), html.Th('vs you')])),
                             html.Tbody(mrows)], className='tp-weeks mr-table'), className='chart-scroll'),
    ], style=CARD_STYLE) if mrows else None

    # --- Around you
    arows = []
    for rk in above + [rank] + below:
        pts = found[rk][0]
        me = rk == rank
        if me:
            diff, cls = 'you', ''
        elif pts is None or my_pts is None:
            diff, cls = '—', ''
        else:
            d = pts - my_pts
            diff = f"{d:+d} pt{'s' if abs(d) != 1 else ''}" if d else "same points"
            cls = 'behind' if d > 0 else 'ahead' if d < 0 else ''
        arows.append(html.Tr([
            html.Td(f"{rk:,}", className='num'),
            html.Td('' if me else f"{abs(rk - rank):,} {'above' if rk < rank else 'below'}"),
            html.Td(f"{pts:,}" if pts is not None else '—', className='num'),
            html.Td(diff, className='gap ' + cls),
        ], className='me' if me else ''))
    around = html.Div([
        html.Div([html.Div([html.H3("Around you"),
                            html.P("The managers at these ranks right now, and how their points compare with yours.")])],
                 className='lab-card-head'),
        html.Div(html.Table([html.Thead(html.Tr([html.Th('Rank'), html.Th('From you'), html.Th('Points'),
                                                 html.Th('vs you')])),
                             html.Tbody(arows)], className='tp-weeks mr-table'), className='chart-scroll'),
    ], style=CARD_STYLE)

    note = html.P(f"Checked at {checked}; this page checks again every 2 minutes while it's open. Ranks and "
                  "points are FPL's overall standings as of its latest update, which FPL recalculates every so "
                  "often during a gameweek. Managers on the same total share a rank.", className='tp-hint')
    warn = html.P(bad_target, className='tp-hint', style={'color': COLORS['danger_text'], 'marginTop': 0}) \
        if bad_target else None
    return html.Div([warn, head, chart, miles, around, note])


# DEFCON BONUS
@callback(
    [Output('bonus-scatter', 'figure'), Output('bonus-bar', 'figure'), Output('bonus-table', 'data')],
    [Input('bonus-position', 'value'), Input('bonus-team', 'value'), Input('bonus-price', 'value'),
     Input('bonus-minutes', 'value'), Input('visit-defcon-bonus', 'data')],
    prevent_initial_call=True
)
def update_bonus(position, team, max_price, min_minutes, _visit=None):
    _need_visit(_visit)
    filtered = filter_data(position, team, max_price, min_minutes, positions_allowed=SEASON['defcon_positions'])
    filtered = filtered.dropna(subset=['defcon_per_90'])

    scatter_fig = px.scatter(filtered, x='price', y='defcon_per_90', color='position', size='minutes',
                             hover_name='web_name', hover_data=['team_name', 'defcon', 'defcon_vs_bonus'],
                             color_discrete_map={'DEF': COLORS['primary'], 'MID': COLORS['accent'],
                                                 'FWD': COLORS['info']})
    scatter_fig.add_hline(y=SEASON['thresholds'].get('DEF', 10), line_dash="dash", line_color=COLORS['primary'],
                          annotation_text="Defenders need 10", annotation_position="top right")
    scatter_fig.add_hline(y=SEASON['thresholds'].get('MID', 12), line_dash="dash", line_color=COLORS['accent'],
                          annotation_text="Midfielders and forwards need 12", annotation_position="bottom right")
    scatter_fig.update_layout(template='plotly_white', height=400, xaxis_title='Price (£m)',
                              yaxis_title='Defcon per 90',
                              font=dict(family=FONT_FAMILY))

    top_25 = filtered.nlargest(25, 'defcon_vs_bonus')
    bar_fig = go.Figure()
    bar_fig.add_trace(go.Bar(
        x=top_25['web_name'], y=top_25['defcon_vs_bonus'],
        marker_color=[COLORS['primary'] if x >= 0 else MUTED_BAR for x in top_25['defcon_vs_bonus']],
        text=[f'{v:+.1f}' for v in top_25['defcon_vs_bonus']], textposition='outside'
    ))
    bar_fig.add_hline(y=0, line_color='#333', line_width=2)
    bar_fig.update_layout(template='plotly_white', height=400, xaxis_tickangle=-45,
                          yaxis_title='Distance from Threshold', showlegend=False,
                          yaxis=dict(range=[top_25['defcon_vs_bonus'].min() * 1.2, top_25['defcon_vs_bonus'].max() * 1.2]),
                          font=dict(family=FONT_FAMILY))

    cols = ['web_name', 'team_name', 'position', 'price', 'minutes', 'defcon', 'defcon_per_90', 'defcon_vs_bonus',
            'bonus_rate', 'ownership']
    table_data = prepare_table_data(filtered.nlargest(50, 'defcon_vs_bonus'), cols)

    return (tidy_scatter(scatter_fig, 'Price, £m', 'Defcons per 90'), ranked_bars(bar_fig), table_data)


# BONUS CONSISTENCY
@callback(
    [Output('consistency-bar', 'figure'), Output('consistency-scatter', 'figure'), Output('consistency-table', 'data')],
    [Input('consistency-position', 'value'), Input('consistency-team', 'value'), Input('consistency-price', 'value'),
     Input('consistency-games', 'value'), Input('consistency-minutes', 'value'),
     Input('visit-bonus-consistency', 'data')],
    prevent_initial_call=True
)
def update_consistency(position, team, max_price, min_games, min_minutes, _n):
    _need_visit(_n)
    # Guard invalid/blank inputs (Dash sends None for out-of-step values)
    min_games = 1 if min_games is None else min_games
    min_minutes = 0 if min_minutes is None else min_minutes
    max_price = 20 if max_price in (None, '') else max_price
    # Filter to players with consistency data
    data = get_data()
    dfa = data['df_active']
    filtered = dfa[dfa['qualifying_games'].notna()].copy()

    # GW1 fallback: with exactly one gameweek played, season totals ARE the
    # single match — reconstruct per-match consistency exactly from
    # aggregates while the history fetch is still loading in Phase 2.
    if len(filtered) == 0:
        cur = data.get('current_gw')
        if cur and cur.get('id') == 1 and len(dfa) > 0:
            synth = dfa[(dfa['minutes'] >= 60) & (dfa['minutes'] <= 90)].copy()
            if len(synth) > 0:
                synth['qualifying_games'] = 1
                synth['bonus_games'] = (synth['defcon'] >= synth['bonus_threshold']).astype(int)
                synth['hit_rate'] = synth['bonus_games'] * 100.0
                synth['avg_defcon_qualifying'] = synth['defcon'].astype(float)
                synth['max_defcon_game'] = synth['defcon']
                synth['min_defcon_game'] = synth['defcon']
                filtered = synth

    # If Phase 2 hasn't loaded yet, show loading message
    if len(filtered) == 0:
        loading_fig = go.Figure()
        loading_fig.add_annotation(text="Player history data is still loading. Please wait a few minutes and refresh.",
                                   xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                                   font=dict(size=14, color=COLORS['text_light']))
        loading_fig.update_layout(template='plotly_white', height=400)
        return loading_fig, loading_fig, []

    # Apply position filter
    if position != 'All':
        filtered = filtered[filtered['position'] == position]
    else:
        filtered = filtered[filtered['position'].isin(SEASON['defcon_positions'])]

    # Apply team filter
    if team != 'All':
        filtered = filtered[filtered['team_name'] == team]

    # Apply price filter
    filtered = filtered[filtered['price'] <= max_price]

    # Apply Min. minutes filter
    filtered = filtered[filtered['minutes'] >= min_minutes]

    # Apply Min. games filter
    filtered = filtered[filtered['qualifying_games'] >= min_games]

    # Bar chart - Top 25 by hit rate
    top_25 = filtered.nlargest(25, 'hit_rate')

    bar_fig = go.Figure()
    bar_fig.add_trace(go.Bar(
        x=top_25['web_name'],
        y=top_25['hit_rate'],
        marker_color=[COLORS['primary'] if x >= 50 else MUTED_BAR for x in top_25['hit_rate']],
        text=[f"{x:.0f}%" for x in top_25['hit_rate']],
        textposition='outside',
        hovertemplate='%{x}<br>%{customdata[2]}  %{customdata[3]}<br>Hit Rate: %{y:.1f}%<br>Bonus Games: %{customdata[0]}/%{customdata[1]}<extra></extra>',
        customdata=top_25[['bonus_games', 'qualifying_games', 'position', 'team_name']].values
    ))
    bar_fig.add_hline(y=50, line_dash="dash", line_color=COLORS['warning'], annotation_text="50% threshold",
                      annotation_position="right")
    bar_fig.update_layout(template='plotly_white', height=400, xaxis_tickangle=-45,
                          yaxis_title='Bonus Hit Rate (%)', showlegend=False,
                          yaxis=dict(range=[0, max(top_25['hit_rate'].max() * 1.15, 55) if len(top_25) > 0 else 100]),
                          font=dict(family=FONT_FAMILY))

    # Scatter - Hit Rate vs Avg Defcon
    scatter_fig = px.scatter(
        filtered,
        x='avg_defcon_qualifying',
        y='hit_rate',
        color='position',
        size='qualifying_games',
        hover_name='web_name',
        hover_data=['team_name', 'price', 'bonus_games', 'qualifying_games'],
        color_discrete_map={'DEF': COLORS['primary'], 'MID': COLORS['accent'], 'FWD': COLORS['info']}
    )
    scatter_fig.add_hline(y=50, line_dash="dash", line_color='#999', annotation_text="50% hit rate")
    _def_thr = SEASON['thresholds'].get('DEF', 10)
    _mid_thr = SEASON['thresholds'].get('MID', 12)
    scatter_fig.add_vline(x=_def_thr, line_dash="dash", line_color=COLORS['primary'],
                          annotation_text=f"DEF threshold ({_def_thr})")
    scatter_fig.add_vline(x=_mid_thr, line_dash="dash", line_color=COLORS['accent'],
                          annotation_text=f"MID/FWD threshold ({_mid_thr})")
    scatter_fig.update_layout(
        template='plotly_white',
        height=400,
        xaxis_title='Avg Defcon (in 60+ Min. games)',
        yaxis_title='Bonus Hit Rate (%)',
        font=dict(family=FONT_FAMILY)
    )

    # Table data
    cols = ['web_name', 'team_name', 'position', 'price', 'minutes', 'qualifying_games', 'bonus_games', 'hit_rate',
            'starts_60', 'avg_defcon_qualifying', 'max_defcon_game', 'min_defcon_game', 'ownership']
    table_data = prepare_table_data(filtered.nlargest(50, 'hit_rate'), cols)

    return (ranked_bars(bar_fig, (50, 'Half their games')),
            tidy_scatter(scatter_fig, 'Average defcons in games of 60+ minutes', 'Bonus hit rate, %',
                         score=lambda x, y: y + x * 3), table_data)


# DEFCON
@callback(
    [Output('defcon-scatter', 'figure'), Output('defcon-table', 'data')],
    [Input('defcon-position', 'value'), Input('defcon-team', 'value'), Input('defcon-price', 'value'),
     Input('defcon-minutes', 'value'), Input('visit-defcon', 'data')],
    prevent_initial_call=True
)
def update_defcon(position, team, max_price, min_minutes, _visit=None):
    _need_visit(_visit)
    filtered = filter_data(position, team, max_price, min_minutes, positions_allowed=SEASON['defcon_positions'])
    filtered = filtered.dropna(subset=['defcon_per_90', 'expected_defcon'])

    fig = px.scatter(filtered, x='expected_defcon', y='defcon', color='position', size='minutes',
                     hover_name='web_name', hover_data=['team_name', 'price', 'defcon_per_90'],
                     labels={'expected_defcon': 'Expected Def Con', 'defcon': 'Def Cons'},
                     color_discrete_map={'DEF': COLORS['primary'], 'MID': COLORS['accent'], 'FWD': COLORS['info']})
    if len(filtered) > 0:
        max_val = max(filtered['defcon'].max(), filtered['expected_defcon'].max())
        fig.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode='lines', line=dict(dash='dash', color='#999'),
                                 name='Expected'))
    fig.update_layout(template='plotly_white', height=400, font=dict(family=FONT_FAMILY))

    cols = ['web_name', 'team_name', 'position', 'price', 'minutes', 'defcon', 'defcon_per_90', 'expected_defcon',
            'defcon_diff', 'ownership']
    table_data = prepare_table_data(filtered.nlargest(50, 'defcon_per_90'), cols)

    return tidy_scatter(fig, 'Expected defcons', 'Actual defcons', 'As expected'), table_data


# XG
@callback(
    [Output('xg-scatter', 'figure'), Output('xg-table', 'data')],
    [Input('xg-position', 'value'), Input('xg-team', 'value'), Input('xg-price', 'value'), Input('xg-minutes', 'value'), Input('visit-xg', 'data')],
    prevent_initial_call=True
)
def update_xg(position, team, max_price, min_minutes, _visit=None):
    _need_visit(_visit)
    filtered = filter_data(position, team, max_price, min_minutes)
    filtered = filtered.dropna(subset=['expected_goals'])

    fig = px.scatter(filtered, x='expected_goals', y='goals_scored', color='position', size='minutes',
                     hover_name='web_name', hover_data=['team_name', 'price', 'xg_diff'],
                     labels={'expected_goals': 'Expected Goals', 'goals_scored': 'Goals Scored'},
                     color_discrete_map={'GKP': '#666', 'DEF': COLORS['primary'], 'MID': COLORS['accent'],
                                         'FWD': COLORS['info']})
    if len(filtered) > 0:
        max_val = max(filtered['goals_scored'].max(), filtered['expected_goals'].max())
        fig.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode='lines', line=dict(dash='dash', color='#999'),
                                 name='Expected'))
    fig.update_layout(template='plotly_white', height=400, font=dict(family=FONT_FAMILY))

    cols = ['web_name', 'team_name', 'position', 'price', 'goals_scored', 'expected_goals', 'xg_diff', 'assists',
            'expected_assists', 'xa_diff', 'ownership']
    table_data = prepare_table_data(filtered.sort_values('xg_diff').head(50), cols)

    return tidy_scatter(fig, 'Expected goals', 'Goals scored', 'As expected',
                        lambda x, y: abs(y - x) + (x + y) / 4), table_data


# UNDERLYING NUMBERS
@callback(
    [Output('under-scatter', 'figure'), Output('under-table', 'data')],
    [Input('under-position', 'value'), Input('under-team', 'value'), Input('under-price', 'value'),
     Input('under-minutes', 'value'), Input('visit-underlying', 'data')],
    prevent_initial_call=True
)
def update_underlying(position, team, max_price, min_minutes, _visit=None):
    _need_visit(_visit)
    filtered = filter_data(position, team, max_price, min_minutes)
    filtered = filtered.dropna(subset=['xgi_per_90', 'gi_per_90'])

    # Scatter — actual GI/90 vs xGI/90
    fig = px.scatter(filtered, x='xgi_per_90', y='gi_per_90', color='position', size='minutes',
                     hover_name='web_name',
                     hover_data=['team_name', 'price', 'xgi_diff_per_90', 'threat_per_90', 'creativity_per_90'],
                     labels={'xgi_per_90': 'Expected GI per 90', 'gi_per_90': 'Actual GI per 90'},
                     color_discrete_map={'GKP': '#666', 'DEF': COLORS['primary'], 'MID': COLORS['accent'], 'FWD': COLORS['info']})
    if len(filtered) > 0:
        max_val = max(filtered['xgi_per_90'].max(), filtered['gi_per_90'].max(), 0.5)
        fig.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode='lines',
                                 line=dict(dash='dash', color='#999'), name='Expected'))
    fig.update_layout(template='plotly_white', height=400, font=dict(family=FONT_FAMILY))

    # Table — sorted by xGI/90 descending
    cols = ['web_name', 'team_name', 'position', 'price', 'minutes', 'xgi_per_90', 'gi_per_90',
            'xgi_diff_per_90', 'xg_per_90', 'xa_per_90', 'threat_per_90', 'creativity_per_90',
            'ict_per_90', 'bps_per_90', 'form', 'ownership']
    table_data = prepare_table_data(filtered.nlargest(50, 'xgi_per_90'), cols)

    return tidy_scatter(fig, 'Expected goal involvements per 90', 'Actual goal involvements per 90', 'As expected',
                        lambda x, y: abs(y - x) + (x + y) / 4), table_data


# VALUE
@callback(
    [Output('value-scatter', 'figure'), Output('value-table', 'data')],
    [Input('value-position', 'value'), Input('value-team', 'value'), Input('value-price', 'value'),
     Input('value-minutes', 'value'), Input('visit-value', 'data')],
    prevent_initial_call=True
)
def update_value(position, team, max_price, min_minutes, _visit=None):
    _need_visit(_visit)
    filtered = filter_data(position, team, max_price, min_minutes)
    filtered = filtered.dropna(subset=['points_per_million'])

    fig = px.scatter(filtered, x='price', y='total_points', color='position', size='ownership',
                     hover_name='web_name', hover_data=['team_name', 'points_per_million', 'form'],
                     labels={'price': 'Price', 'total_points': 'Total Points'},
                     color_discrete_map={'GKP': '#666', 'DEF': COLORS['primary'], 'MID': COLORS['accent'],
                                         'FWD': COLORS['info']})
    fig.update_layout(template='plotly_white', height=400, font=dict(family=FONT_FAMILY))

    cols = ['web_name', 'team_name', 'position', 'price', 'total_points', 'points_per_million', 'form', 'ownership']
    table_data = prepare_table_data(filtered.nlargest(50, 'points_per_million'), cols)

    return tidy_scatter(fig, 'Price, £m', 'Points this season', score=lambda x, y: y - x * 2), table_data


# FORM
@callback(
    [Output('form-chart', 'figure'), Output('form-table', 'data')],
    [Input('form-position', 'value'), Input('form-team', 'value'), Input('form-price', 'value'),
     Input('form-minutes', 'value'), Input('visit-form', 'data')],
    prevent_initial_call=True
)
def update_form(position, team, max_price, min_minutes, _visit=None):
    _need_visit(_visit)
    filtered = filter_data(position, team, max_price, min_minutes)
    filtered = filtered.dropna(subset=['form_vs_season'])
    top_form = filtered.nlargest(20, 'form_vs_season')

    fig = px.bar(top_form, x='web_name', y='form_vs_season',
                 hover_data=['team_name', 'form', 'ppg'],
                 text=top_form['form_vs_season'].round(1),
                 labels={'form_vs_season': 'Form vs Season', 'web_name': 'Player'})
    fig.update_traces(marker_color=COLORS['primary'], text=[f"{x:+.1f}" for x in top_form['form_vs_season']],
                      hovertemplate='%{x}, %{customdata[0]}<br>%{y:+.1f} on their season average<br>'
                                    'Form %{customdata[1]}, average %{customdata[2]}<extra></extra>')
    fig.update_layout(template='plotly_white', height=400, xaxis_tickangle=-45,
                      font=dict(family=FONT_FAMILY))

    cols = ['web_name', 'team_name', 'position', 'price', 'form', 'ppg', 'form_vs_season',
            'adj_xgi90', 'sched_factor', 'ownership']
    table_data = prepare_table_data(filtered.sort_values('form_vs_season', ascending=False).head(50), cols)

    return ranked_bars(fig), table_data


# CLEAN SHEETS
@callback(
    [Output('cs-chart', 'figure'), Output('cs-table', 'data')],
    [Input('cs-position', 'value'), Input('cs-team', 'value'), Input('cs-price', 'value'), Input('cs-minutes', 'value'), Input('visit-cs', 'data')],
    prevent_initial_call=True
)
def update_cs(position, team, max_price, min_minutes, _visit=None):
    _need_visit(_visit)
    filtered = filter_data(position, team, max_price, min_minutes, positions_allowed=['GKP', 'DEF'])
    filtered = filtered.dropna(subset=['cs_per_90', 'gc_per_90'])

    fig = px.scatter(filtered, x='gc_per_90', y='cs_per_90', color='position', size='minutes',
                     hover_name='web_name', hover_data=['team_name', 'price', 'clean_sheets', 'goals_conceded'],
                     color_discrete_map={'GKP': '#8a7f8f', 'DEF': COLORS['primary']},
                     labels={'gc_per_90': 'Goals Conceded per 90',
                             'cs_per_90': 'Clean Sheet per 90'})
    fig.update_layout(template='plotly_white', height=400, font=dict(family=FONT_FAMILY))

    cols = ['web_name', 'team_name', 'position', 'price', 'minutes', 'clean_sheets', 'cs_per_90', 'goals_conceded',
            'gc_per_90', 'ownership']
    table_data = prepare_table_data(filtered.nlargest(50, 'cs_per_90'), cols)

    return tidy_scatter(fig, 'Goals conceded per 90', 'Clean sheets per 90'), table_data


# FIXTURE DIFFICULTY
@callback(
    [Output('fdr-team-bar', 'figure'), Output('fdr-scatter', 'figure'), Output('fdr-table', 'data')],
    [Input('fdr-position', 'value'), Input('fdr-team', 'value'), Input('fdr-price', 'value'),
     Input('fdr-minutes', 'value'), Input('visit-fixtures', 'data')],
    prevent_initial_call=True
)
def update_fdr(position, team, max_price, min_minutes, _visit=None):
    _need_visit(_visit)
    # Team bar chart uses ALL teams (unfiltered) since FDR is team-level
    data = get_data()
    all_active = data['df_active'].dropna(subset=['avg_fdr_5'])

    # Apply only team filter to the bar chart
    if team != 'All':
        all_for_bar = all_active[all_active['team_name'] == team]
    else:
        all_for_bar = all_active

    team_fdr = all_for_bar.groupby('team_name').agg({
        'avg_fdr_5': 'first',
        'fixture_string': 'first'
    }).reset_index().sort_values('avg_fdr_5')

    bar_fig = go.Figure()
    if len(team_fdr) > 0:
        bar_fig.add_trace(go.Bar(
            x=team_fdr['team_name'],
            y=team_fdr['avg_fdr_5'],
            marker_color=[COLORS['success'] if x <= 2.6 else (MUTED_BAR if x <= 3.5 else COLORS['danger']) for x
                          in team_fdr['avg_fdr_5']],
            text=[f"{x:.2f}" for x in team_fdr['avg_fdr_5']],
            textposition='outside',
            hovertemplate='%{x}<br>Avg FDR: %{y:.2f}<br>Fixtures: %{customdata}<extra></extra>',
            customdata=team_fdr['fixture_string']
        ))
    bar_fig.add_hline(y=3.0, line_dash="dash", line_color='#999', annotation_text="Avg (3.0)",
                      annotation_position="right")
    bar_fig.update_layout(template='plotly_white', height=400, xaxis_tickangle=-45,
                          yaxis_title='Average FDR (Next 5 GWs)', showlegend=False,
                          yaxis=dict(range=[0, 5.5]),
                          font=dict(family=FONT_FAMILY))

    # Player scatter and table use full filters
    filtered = filter_data(position, team, max_price, min_minutes)
    filtered = filtered.dropna(subset=['avg_fdr_5'])

    if len(filtered) == 0:
        empty_fig = go.Figure()
        empty_fig.add_annotation(text="No players match current filters", xref="paper", yref="paper",
                                 x=0.5, y=0.5, showarrow=False, font=dict(size=16, color=COLORS['text_light']))
        empty_fig.update_layout(template='plotly_white', height=400)
        return ranked_bars(bar_fig, (3.0, 'Average')), empty_fig, []

    # Scatter - Total Points vs FDR
    plot_df = filtered.copy()
    plot_df['bubble_size'] = plot_df['form'].fillna(0.1).clip(lower=0.1)
    scatter_fig = px.scatter(
        plot_df,
        x='avg_fdr_5',
        y='total_points',
        color='position',
        size='bubble_size',
        hover_name='web_name',
        hover_data=['team_name', 'price', 'fixture_string'],
        color_discrete_map={'GKP': '#666', 'DEF': COLORS['primary'], 'MID': COLORS['accent'], 'FWD': COLORS['info']}
    )
    scatter_fig.add_vline(x=3.0, line_dash="dash", line_color='#999')
    scatter_fig.update_layout(
        template='plotly_white',
        height=400,
        xaxis_title='Avg Fixture Difficulty (lower = easier)',
        yaxis_title='Total Points',
        font=dict(family=FONT_FAMILY)
    )

    # Table - sorted by FDR (ascending = easiest first)
    cols = ['web_name', 'team_name', 'position', 'price', 'total_points', 'form', 'ownership', 'avg_fdr_5',
            'fixture_string']
    table_data = prepare_table_data(filtered.nsmallest(50, 'avg_fdr_5'), cols)

    return (ranked_bars(bar_fig, (3.0, 'Average')),
            tidy_scatter(scatter_fig, 'Average difficulty of the next five', 'Form',
                         score=lambda x, y: y - x * 2), table_data)


# --- FIXTURE TICKER ---
@callback(
    [Output('ticker-heatmap', 'figure'), Output('ticker-title', 'children'), Output('ticker-heatmap', 'style')],
    [Input('ticker-sort', 'value'), Input('ticker-gws', 'value'),
     Input('visit-fixture-ticker', 'data')],
    prevent_initial_call=True
)
def update_fixture_ticker(sort_by, num_gws, n):
    _need_visit(n)
    data = get_data()
    fixtures_data = data.get('fixtures_data', [])
    teams_df      = data.get('teams_df', pd.DataFrame())
    # Anchor one GW behind the next deadline so the target GW is included.
    # Pre-season this is 0 (target GW1), not 1 — which used to hide GW1.
    current_gw_num = data.get('fixture_anchor_gw')
    if current_gw_num is None:
        current_gw_info = data.get('current_gw')
        current_gw_num = current_gw_info['id'] if current_gw_info else 0

    def _empty(msg):
        fig = go.Figure()
        fig.add_annotation(text=msg, xref='paper', yref='paper',
                           x=0.5, y=0.5, showarrow=False,
                           font=dict(size=16, color=COLORS['text_light']))
        fig.update_layout(template='plotly_white', height=500)
        return [fig, "Fixtures", {}]

    if teams_df.empty or not fixtures_data:
        return _empty('Data loading — please wait...')

    team_id_to_short = dict(zip(teams_df['id'], teams_df['short_name']))
    team_id_to_name  = dict(zip(teams_df['id'], teams_df['name']))
    all_team_ids     = sorted(teams_df['id'].tolist())

    # Remaining fixtures only (event assigned and still to come)
    remaining = [
        f for f in fixtures_data
        if f.get('event') is not None and f['event'] > current_gw_num
    ]

    if not remaining:
        return _empty('No remaining fixtures found.')

    # Window: the next N gameweeks from the upcoming deadline. Everything
    # downstream (matrices, avg-FDR sort, sizing) works off this slice, so the
    # FDR sort ranks teams by their run over the WINDOW you're looking at.
    all_remaining_gws = sorted(set(f['event'] for f in remaining))
    num_gws = int(num_gws or 5)
    remaining_gws = all_remaining_gws[:num_gws]
    showing_all = len(remaining_gws) == len(all_remaining_gws)
    remaining = [f for f in remaining if f['event'] in set(remaining_gws)]

    # Build team × gw → list of {opponent, venue, fdr}
    team_gw = {tid: {gw: [] for gw in remaining_gws} for tid in all_team_ids}

    for f in remaining:
        gw      = f['event']
        home_id = f['team_h']
        away_id = f['team_a']
        h_fdr   = f.get('team_h_difficulty', 3)
        a_fdr   = f.get('team_a_difficulty', 3)
        h_short = team_id_to_short.get(home_id, '???')
        a_short = team_id_to_short.get(away_id, '???')
        if home_id in team_gw and gw in team_gw[home_id]:
            team_gw[home_id][gw].append({'opponent': a_short, 'venue': 'H', 'fdr': h_fdr})
        if away_id in team_gw and gw in team_gw[away_id]:
            team_gw[away_id][gw].append({'opponent': h_short, 'venue': 'A', 'fdr': a_fdr})

    def _avg_fdr(tid):
        vals = [fx['fdr'] for gw in remaining_gws for fx in team_gw[tid][gw]]
        return sum(vals) / len(vals) if vals else 5.0

    sorted_ids   = sorted(all_team_ids, key=(_avg_fdr if sort_by == 'fdr' else lambda t: team_id_to_name[t]))
    sorted_names = [team_id_to_name[tid] for tid in sorted_ids]

    # Build matrices
    # z encoding: 0=BGW  1=FDR1  2=FDR2  3=FDR3  4=FDR4  5=FDR5  6=DGW
    z_matrix     = []
    text_matrix  = []
    hover_matrix = []

    for tid in sorted_ids:
        z_row = []; text_row = []; hover_row = []
        for gw in remaining_gws:
            fixes = team_gw[tid][gw]
            if len(fixes) == 0:
                z_row.append(0)
                text_row.append('BGW')
                hover_row.append('Blank Gameweek')
            elif len(fixes) == 1:
                fx = fixes[0]
                z_row.append(fx['fdr'])
                text_row.append(f"{fx['opponent']} ({fx['venue']})")
                hover_row.append(f"{fx['opponent']} ({fx['venue']})  FDR {fx['fdr']}")
            else:
                z_row.append(6)
                text_row.append('<br>'.join(f"{fx['opponent']} ({fx['venue']})" for fx in fixes))
                hover_row.append('DGW: ' + '  +  '.join(
                    f"{fx['opponent']} ({fx['venue']}) FDR {fx['fdr']}" for fx in fixes))
        z_matrix.append(z_row)
        text_matrix.append(text_row)
        hover_matrix.append(hover_row)

    # Piecewise-constant colorscale — midpoint boundaries between integer z values.
    # zmin=0, zmax=6.  Normalised position of integer n is n/6.
    # Each band is centred on its integer; colour switches at (n + 0.5)/6.
    # All values guaranteed within [0, 1].
    colorscale = [
        [0/6,    '#c9c0cd'],  # 0 BGW  
        [0.5/6,  '#c9c0cd'],
        [0.5/6,  '#4cc58e'],  # 1 FDR1 
        [1.5/6,  '#4cc58e'],
        [1.5/6,  '#b9e6d0'],  # 2 FDR2 
        [2.5/6,  '#b9e6d0'],
        [2.5/6,  '#f1ebf4'],  # 3 FDR3 
        [3.5/6,  '#f1ebf4'],
        [3.5/6,  '#f4b3c8'],  # 4 FDR4 
        [4.5/6,  '#f4b3c8'],
        [4.5/6,  '#e76b93'],  # 5 FDR5 
        [5.5/6,  '#e76b93'],
        [5.5/6,  '#ffd15c'],  # 6 DGW  (gold: outside the green-to-pink scale)
        [1.0,    '#ffd15c'],
    ]

    # Adaptive sizing: fewer columns = bigger, clearer cells. Past 15 columns
    # no font is small enough to avoid overlap, so drop cell text entirely and
    # let colour + hover carry the information.
    n_cols = len(remaining_gws)
    if n_cols <= 8:
        cell_font, tick_font, show_text = 13, 16, True
    elif n_cols <= 12:
        cell_font, tick_font, show_text = 11, 14, True
    elif n_cols <= 15:
        cell_font, tick_font, show_text = 9, 12, True
    else:
        cell_font, tick_font, show_text = 9, 10, False

    height = max(520, len(sorted_ids) * 34 + 120)

    fig = go.Figure(go.Heatmap(
        z=z_matrix,
        x=[f"GW{gw}" for gw in remaining_gws],
        y=sorted_names,
        text=text_matrix,
        customdata=hover_matrix,
        texttemplate='%{text}' if show_text else '',
        colorscale=colorscale,
        zmin=0,
        zmax=6,
        showscale=False,
        hovertemplate='<b>%{y}</b>  %{x}<br>%{customdata}<extra></extra>',
        xgap=2,
        ygap=2,
        textfont=dict(size=cell_font, color='#333333'),
    ))

    # Fixed cell width rather than fitting the viewport. A 380px phone
    # divided by six columns gives 50px cells in which nothing is legible;
    # the .chart-scroll container scrolls sideways instead.
    _cell_w = 74 if n_cols > 4 else 96
    fig.update_layout(
        template='plotly_white',
        height=height,
        font=dict(family=FONT_FAMILY, size=12),
        xaxis=dict(side='top', tickangle=0 if n_cols <= 15 else -45,
                   fixedrange=True, tickfont=dict(size=tick_font)),
        yaxis=dict(autorange='reversed', fixedrange=True, tickfont=dict(size=14)),
        margin=dict(l=108, r=4, t=40, b=6),
    )

    if showing_all:
        title = "Rest of the season"
    else:
        title = (f"GW{remaining_gws[0]} to GW{remaining_gws[-1]}"
                 if len(remaining_gws) > 1 else f"GW{remaining_gws[0]}")

    return [fig, title, {'minWidth': f'{112 + _cell_w * max(n_cols, 1)}px',
                         'maxWidth': f'{112 + (170 if n_cols > 2 else 320) * max(n_cols, 1)}px'}]


# --- OWNERSHIP DIFFERENTIALS ---
@callback(
    [Output('diff-scatter', 'figure'), Output('diff-bar', 'figure'), Output('diff-table', 'data')],
    [Input('diff-position', 'value'), Input('diff-team', 'value'), Input('diff-price', 'value'),
     Input('diff-max-own', 'value'), Input('diff-minutes', 'value'), Input('diff-horizon', 'value'),
     Input('diff-start', 'value'), Input('diff-hide-out', 'value'), Input('visit-differentials', 'data')],
    prevent_initial_call=True
)
def update_differentials(position, team, max_price, max_own, min_minutes, horizon='five', min_start=50,
                         hide_out=('hide',), _visit=None):
    """Low-owned players ranked by projected points. On a 2025/26 replay the
    projection's top 10 under 15% ownership scored 18.5 points over the
    next five gameweeks against 15.8 for the old PPG/form/ownership score
    (4.3 vs 3.3 over one); adding form or PPG back in made it worse."""
    _need_visit(_visit)
    proj_col = 'proj_pts_next' if horizon == 'next' else 'proj_pts_5'
    horizon_txt = 'next GW' if horizon == 'next' else 'next 5 GWs'
    filtered = filter_data(position, team, max_price, min_minutes)
    filtered = filtered[filtered['ownership'] <= max_own]
    if proj_col in filtered.columns:
        filtered = filtered[pd.to_numeric(filtered[proj_col], errors='coerce').notna()]
    if hide_out and 'avail_pct' in filtered.columns:
        filtered = filtered[pd.to_numeric(filtered['avail_pct'], errors='coerce').fillna(100) >= 50]
    if min_start and 'start_rate' in filtered.columns:
        sr = pd.to_numeric(filtered['start_rate'], errors='coerce')
        filtered = filtered[sr.isna() | (sr >= float(min_start))]   # no history yet: kept

    if len(filtered) == 0 or proj_col not in filtered.columns:
        empty_fig = go.Figure()
        empty_fig.add_annotation(text="No players match these filters. Try a higher ownership limit, lower "
                                      "minutes or start security.",
                                 xref="paper", yref="paper",
                                 x=0.5, y=0.5, showarrow=False, font=dict(size=14, color=COLORS['text_light']))
        empty_fig.update_layout(template='plotly_white', height=400)
        return empty_fig, empty_fig, []

    filtered = filtered.copy()
    proj = pd.to_numeric(filtered[proj_col], errors='coerce')
    filtered['diff_swing'] = (proj * (1 - pd.to_numeric(filtered['ownership'], errors='coerce') / 100)).round(1)

    plot_df = filtered.assign(_proj=proj,
                              bubble_size=pd.to_numeric(filtered.get('p_10'), errors='coerce')
                              .fillna(1).clip(lower=1))
    scatter_fig = px.scatter(
        plot_df, x='ownership', y='_proj', color='position', size='bubble_size',
        hover_name='web_name',
        hover_data={'team_name': True, 'price': True, 'diff_swing': True, 'bubble_size': False,
                    '_proj': ':.1f'},
        labels={'_proj': f'Projected pts ({horizon_txt})', 'diff_swing': 'Swing',
                'team_name': 'Team', 'price': 'Price', 'ownership': 'Own%'},
        color_discrete_map={'GKP': '#666', 'DEF': COLORS['primary'], 'MID': COLORS['accent'],
                            'FWD': COLORS['info']}
    )
    scatter_fig.update_layout(template='plotly_white', height=400, xaxis_title='Ownership %',
                              yaxis_title=f'Projected points ({horizon_txt})',
                              font=dict(family=FONT_FAMILY))

    top_25 = filtered.assign(_proj=proj).nlargest(25, '_proj')
    bar_fig = go.Figure()
    bar_fig.add_trace(go.Bar(
        x=top_25['web_name'], y=top_25['_proj'],
        marker_color=COLORS['primary'],
        text=[f"{x:.1f}" for x in top_25['_proj']],
        textposition='outside',
        hovertemplate=('%{x}<br>Projected: %{y:.1f}<br>Own: %{customdata[0]:.1f}%<br>'
                       'Swing: %{customdata[1]:+.1f}<extra></extra>'),
        customdata=top_25[['ownership', 'diff_swing']].values
    ))
    bar_fig.update_layout(template='plotly_white', height=400, xaxis_tickangle=-45,
                          yaxis_title=f'Projected points ({horizon_txt})', showlegend=False,
                          yaxis=dict(range=[0, float(top_25['_proj'].max()) * 1.15]),
                          font=dict(family=FONT_FAMILY))

    cols = ['web_name', 'team_name', 'position', 'price', 'proj_pts_5', 'proj_pts_next', 'diff_swing',
            'p_10', 'start_rate', 'ownership', 'own_delta_dl', 'top_eo', 'form', 'ppg', 'fixture_string']
    table_data = prepare_table_data(filtered.assign(_proj=proj).nlargest(50, '_proj'), cols)

    return (tidy_scatter(scatter_fig, 'Owned by, % of managers', f'Projected points, {horizon_txt}'),
            ranked_bars(bar_fig), table_data)


@callback(
    [Output('diff-max-own', 'value'), Output('diff-max-own-input', 'value')],
    [Input('diff-max-own', 'value'), Input('diff-max-own-input', 'value')],
    prevent_initial_call=True
)
def sync_max_own(slider_val, input_val):
    """Keep the ownership slider and number box in step (one callback, so
    Dash doesn't see two callbacks feeding each other in a loop). Any value
    from 0 to 100 can be typed; an empty box is left alone."""
    if ctx.triggered_id == 'diff-max-own-input':
        if input_val is None:
            raise PreventUpdate
        val = max(0.0, min(100.0, float(input_val)))
        return val, (val if val != input_val else dash.no_update)
    if slider_val is None:
        raise PreventUpdate
    return dash.no_update, slider_val


# --- FIXTURE SWING DETECTOR ---
@callback(
    Output('fdr-swing-table', 'data'),
    Input('visit-fixtures', 'data'),
    prevent_initial_call=True
)
def update_fixture_swings(_n):
    _need_visit(_n)
    data = get_data()
    fixtures_data = data.get('fixtures_data', [])
    teams_df = data.get('teams_df', pd.DataFrame())
    anchor = data.get('fixture_anchor_gw')
    if anchor is None:
        cur = data.get('current_gw')
        anchor = cur['id'] if cur else 0
    if teams_df.empty or not fixtures_data:
        return []
    ratings = data.get('team_ratings')
    near = calculate_custom_fdr(fixtures_data, teams_df, anchor, num_gameweeks=3, ratings=ratings)
    far = calculate_custom_fdr(fixtures_data, teams_df, anchor + 3, num_gameweeks=3, ratings=ratings)
    name_map = dict(zip(teams_df['id'], teams_df['name']))
    rows = []
    for tid in name_map:
        n_ = near.get(tid, {})
        f_ = far.get(tid, {})
        if n_.get('att_fdr') is None or f_.get('att_fdr') is None:
            continue
        rows.append({
            'team': name_map[tid],
            'now_att': n_['att_fdr'], 'later_att': f_['att_fdr'],
            # Positive = the later run is easier (difficulty falls): an improvement
            'att_swing': round(n_['att_fdr'] - f_['att_fdr'], 2),
            'now_def': n_.get('def_fdr'), 'later_def': f_.get('def_fdr'),
            'def_swing': round((n_.get('def_fdr') or 3) - (f_.get('def_fdr') or 3), 2),
        })
    rows.sort(key=lambda r: r['att_swing'], reverse=True)
    return rows


# --- CAPTAIN Optimiser ---
@callback(
    [Output('cap-bar', 'figure'), Output('cap-ha-scatter', 'figure'), Output('cap-table', 'data'),
     Output('cap-odds-note', 'children'), Output('cap-mine', 'children'), Output('cap-mode', 'value')],
    [Input('cap-position', 'value'), Input('cap-team', 'value'), Input('cap-price', 'value'),
     Input('cap-minutes', 'value'), Input('cap-mode', 'value'),
     Input('visit-captain', 'data'), Input('mine-key', 'data')],
    [State('saved-team-id', 'data'), State('saved-league-id', 'data'), State('pending-transfers', 'data')],
    prevent_initial_call=True
)
@with_pending
def update_captain(position, team, max_price, min_minutes, mode, _n, _key, team_id, league_id):
    """
    Captain ranking, env-aware. Protect mode ranks by projected points
    (which now scale attacking output by the fixture's goal environment, so
    'elite striker vs promoted side at home' beats 'good week last week').
    Protect and Chase both rank by projected points, with top-manager
    ownership breaking near-ties (see CAPTAIN_TIEBREAK_PTS): popular picks
    when protecting, differentials when chasing. Ceiling ranks by P(15+).
    Until a mode is picked it follows the league you're trying to win: Chase
    when someone is above you there, otherwise Protect. Your own players are
    marked. Defensive: any failure renders an error message, never a dead page.
    """
    _need_visit(_n)
    mine, place = set(), None
    try:
        mine = my_players(team_id)
        place = my_place(league_id, team_id) if team_id and league_id else None
    except Exception as e:
        print(f"  Captain picks: your team is unavailable (non-fatal): {e}")
    mode = mode or ('chase' if place and place['above'] else 'ev')
    try:
        filtered = filter_data(position, team, max_price, min_minutes,
                               positions_allowed=SEASON['outfield_positions'])
        filtered = filtered.dropna(subset=['captain_score'])
        filtered = filtered[filtered['captain_score'] > 0]

        # Ceiling ranks on P(15+ TOTAL points) — every scoring route, not
        # just goal involvements. Protect and Chase rank on expected points;
        # ownership only breaks near-ties, in opposite directions.
        order = None
        if mode == 'ceiling' and 'p_15' in filtered.columns and filtered['p_15'].notna().any():
            rank_col, rank_label = 'p_15', 'P(15+ points) %'
        elif mode == 'ceiling' and 'haul_pct' in filtered.columns and filtered['haul_pct'].notna().any():
            rank_col, rank_label = 'haul_pct', 'Haul probability (%)'
        elif 'proj_pts_next' in filtered.columns and filtered['proj_pts_next'].notna().any():
            rank_col, rank_label = 'proj_pts_next', 'Projected points (next GW)'
            eo = (pd.to_numeric(filtered['top_eo'], errors='coerce')
                  if 'top_eo' in filtered.columns else pd.Series(np.nan, index=filtered.index))
            if eo.isna().all():
                eo = pd.to_numeric(filtered.get('ownership'), errors='coerce')
            eo = eo.fillna(0).clip(0, 100) / 100.0
            sign = -1.0 if mode == 'chase' else 1.0
            order = (pd.to_numeric(filtered['proj_pts_next'], errors='coerce').fillna(0)
                     + sign * CAPTAIN_TIEBREAK_PTS * (eo - 0.5))
        else:
            rank_col, rank_label = 'captain_score', 'Captain score'
        filtered = filtered.assign(
            _order=order if order is not None else pd.to_numeric(filtered[rank_col], errors='coerce'))

        if len(filtered) == 0:
            empty_fig = go.Figure()
            empty_fig.add_annotation(text="No captain candidates found. Try reducing the min. minutes",
                                     xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                                     font=dict(size=14, color=COLORS['text_light']))
            empty_fig.update_layout(template='plotly_white', height=400)
            return empty_fig, empty_fig, [], _scorer_odds_note(), None, mode

        # The top 20 by the mode's ranking, drawn tallest first. In Protect /
        # Chase the ranking nudges near-ties by ownership, so it can differ
        # from bar height: the ranking's top pick is starred instead.
        top_20 = filtered.nlargest(20, '_order').copy()
        top_20['_rank'] = np.arange(1, len(top_20) + 1)
        top_20 = top_20.sort_values(rank_col, ascending=False, kind='mergesort')
        env_series = pd.to_numeric(top_20.get('fix_mult_next'), errors='coerce').fillna(1.0) \
            if 'fix_mult_next' in top_20.columns else pd.Series(1.0, index=top_20.index)
        bar_fig = go.Figure()
        bar_fig.add_trace(go.Bar(
            x=[("\u2605 " if rk == 1 else "") + nm + (f" ({v})" if v in ('H', 'A') else "")
               for nm, rk, v in zip(top_20['web_name'], top_20['_rank'], top_20['next_venue'])],
            y=top_20[rank_col],
            marker_color=[COLORS['primary'] if int(i) in mine or not mine else MUTED_BAR for i in top_20['id']],
            marker_line=dict(color=[COLORS['primary'] if rk == 1 else 'rgba(0,0,0,0)'
                                    for rk in top_20['_rank']], width=2),
            text=[f"{v:.1f}" for v in top_20[rank_col]],
            textposition='outside',
            hovertemplate=('%{x}<br>' + rank_label + ': %{y:.2f}<br>'
                           'Captain rank: #%{customdata[5]}<br>'
                           'vs %{customdata[0]} (%{customdata[1]})<br>'
                           'Fixture: \u00d7%{customdata[2]:.2f}<br>'
                           'Proj: %{customdata[3]:.2f}  |  Haul: %{customdata[4]:.0f}%'
                           '<extra></extra>'),
            customdata=np.column_stack([
                top_20['next_opponent'].fillna(''),
                top_20['next_venue'].fillna(''),
                env_series,
                pd.to_numeric(top_20.get('proj_pts_next'), errors='coerce').fillna(0),
                pd.to_numeric(top_20.get('haul_pct'), errors='coerce').fillna(0),
                top_20['_rank'],
            ]),
        ))
        bar_fig.update_layout(template='plotly_white', height=400, xaxis_tickangle=-45,
                              yaxis_title=rank_label, showlegend=False,
                              yaxis=dict(range=[0, float(top_20[rank_col].max()) * 1.15]),
                              font=dict(family=FONT_FAMILY))

        ha_filtered = filtered.dropna(subset=['home_ppg', 'away_ppg'])
        ha_scatter = px.scatter(
            ha_filtered, x='away_ppg', y='home_ppg', color='position',
            hover_name='web_name',
            hover_data=['team_name', 'next_opponent', 'next_venue', 'price'],
            color_discrete_map={'DEF': COLORS['primary'], 'MID': COLORS['accent'],
                                'FWD': COLORS['info']}
        )
        if len(ha_filtered) > 0:
            max_val = max(ha_filtered['home_ppg'].max(), ha_filtered['away_ppg'].max(), 1)
            ha_scatter.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode='lines',
                                            line=dict(dash='dash', color='#999'), name='Equal'))
        else:
            ha_scatter.add_annotation(text="Home/away splits appear once enough matches are played",
                                      xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                                      font=dict(size=13, color=COLORS['text_light']))
        ha_scatter.update_layout(template='plotly_white', height=400,
                                 xaxis_title='Away PPG', yaxis_title='Home PPG')

        cols = ['web_name', 'team_name', 'position', 'price', 'proj_pts_next',
                'p_10', 'p_15', 'goal_pct_model', 'goal_pct_mkt', 'captain_score',
                'haul_pct', 'fix_mult_next', 'ep_next', 'form', 'ppg',
                'xgi_per_90', 'next_att_fdr', 'venue_ppg', 'start_rate', 'avail_pct',
                'set_pieces', 'top_eo',
                'next_opponent', 'next_venue', 'next_fdr',
                'home_ppg', 'away_ppg', 'bps_per_90', 'ownership']
        filtered['mine'] = [int(int(i) in mine) for i in filtered['id']]
        cols = [c for c in cols if c in filtered.columns] + ['mine']
        table_data = prepare_table_data(filtered.nlargest(50, '_order'), cols)
        unit = {'p_15': '% chance of 15+', 'haul_pct': '% chance of a haul'}.get(rank_col, ' pts')

        return (ranked_bars(bar_fig),
                tidy_scatter(ha_scatter, 'Points per game away', 'Points per game at home', 'Equal',
                             lambda x, y: abs(y - x) + (x + y) / 4), table_data, _scorer_odds_note(),
                _captain_summary(filtered, rank_col, unit, team_id, mine, place, mode),
                mode)

    except Exception as e:
        import traceback
        traceback.print_exc()
        err_fig = go.Figure()
        err_fig.add_annotation(text=f"Captain page error: {e}", xref="paper", yref="paper",
                               x=0.5, y=0.5, showarrow=False,
                               font=dict(size=13, color=COLORS['danger_text']))
        err_fig.update_layout(template='plotly_white', height=400)
        return err_fig, err_fig, [], None, None, mode


def _captain_summary(rows, rank_col, unit, team_id, mine, place, mode):
    """Your best captain beside the best in the game, and what the bars mean."""
    def tile(label, r):
        fixture = f"{r['next_opponent']} ({r['next_venue']})" if r.get('next_opponent') else "No fixture"
        return html.Div([html.P(label, className='tile-label'), html.Div(r['web_name'], className='tile-value'),
                         html.Div(f"{float(r[rank_col]):.1f}{unit} | {fixture}", className='tile-sub')], className='tile')
    best = rows.nlargest(1, '_order').iloc[0]
    own = rows[rows['mine'] == 1]
    tiles = []
    if len(own):
        # Home may have settled a near-tie by what your rivals will do: say the same here
        yours = own.nlargest(1, '_order').iloc[0]
        with _WEEK_LOCK:
            seen = [v for v in _WEEK_CACHE.values() if v[1] == int(team_id) and not isinstance(v[2], str)]
        plan_cap = max(seen, key=lambda v: v[0])[2][2]['cap'] if seen and mode != 'ceiling' else None
        if plan_cap is not None and (own['id'] == plan_cap).any():
            yours = own[own['id'] == plan_cap].iloc[0]
        if int(yours['id']) == int(best['id']):
            tiles = [tile("Best captain, and in your team", yours)]
        else:
            tiles = [tile("Best in your team", yours), tile("Best in the game, not in your team"
                                                            if int(best['id']) not in mine else "Highest ranked here", best)]
    says = []
    if place and place['above'] and mode == 'chase':
        says.append(f"You're {_nth(place['me']['place'])} in {place['name']}, so near-ties go to players fewer top managers own.")
    elif place and not place['above'] and mode == 'ev':
        says.append(f"You lead {place['name']}, so near-ties go to the popular pick.")
    says.append("Dark bars are your players." if mine else
                "Add your team ID on My squad and your own players are marked here.")
    says.append("(H) is at home, (A) away. The star is the top pick once ownership has settled near-ties.")
    return html.Div([html.Div(tiles, className='tile-grid') if tiles else None,
                     html.P(" ".join(says), className='card-p', style={'margin': '14px 0 0' if tiles else 0})])


def _scorer_odds_note():
    """One line on whether bookmakers' scorer odds are in this week's
    projections."""
    data = DATA
    st = data.get('scorer_odds') or {}
    gw = data.get('next_gw_num')
    if not ODDS_API_KEY:
        msg = ("Goal % (bookies) needs an odds API key (ODDS_API_KEY); projections use the "
               "model's goal chances alone.")
    elif not PLAYER_ODDS_ENABLED:
        msg = "Bookmakers' scorer odds are switched off (PLAYER_ODDS=0)."
    elif st.get('gw') == gw and st.get('lams'):
        when = _to_utc_naive(st.get('fetched_at'))
        ago = f"{(datetime.utcnow() - when).total_seconds() / 3600:.0f}h ago" if when else ''
        msg = (f"Bookmakers' anytime-scorer odds are in for {len(st['lams'])} players across "
               f"{st.get('matches', 0)} GW{gw} matches (pulled {ago}): projected goals are half "
               f"the model, half the market. Where Goal % (model) and Goal % (bookies) disagree, "
               f"the market may know something the numbers don't (team news, a role change).")
    elif st.get('error'):
        msg = (f"Bookmakers' scorer odds aren't available ({st['error']}); projections use the "
               f"model's goal chances alone.")
    else:
        msg = ("Bookmakers' scorer odds are pulled within 3 days of the deadline (and again in "
               "the last 30 hours); until then projections use the model's goal chances alone.")
    return html.P(msg, className='tp-hint', style={'margin': '0'})


# --- TRANSFER TRENDS ---
@callback(
    [Output('xfer-risers-bar', 'figure'), Output('xfer-fallers-bar', 'figure'),
     Output('xfer-scatter', 'figure'), Output('xfer-table', 'data'),
     Output('xfer-delta-basis', 'children'), Output('xfer-table', 'sort_by')],
    [Input('xfer-position', 'value'), Input('xfer-team', 'value'),
     Input('xfer-price', 'value'), Input('xfer-minutes', 'value'), Input('visit-transfers', 'data')],
    prevent_initial_call=True
)
def update_transfers(position, team, max_price, min_minutes, _visit=None):
    _need_visit(_visit)
    filtered = filter_data(position, team, max_price, min_minutes)
    filtered = filtered.dropna(subset=['net_transfers_gw'])

    risers = filtered.nlargest(20, 'net_transfers_gw')
    risers_fig = go.Figure()
    risers_fig.add_trace(go.Bar(
        x=risers['web_name'], y=risers['net_transfers_gw'],
        marker_color=COLORS['success'],
        text=[f"{int(x):,}" for x in risers['net_transfers_gw']],
        textposition='outside',
        hovertemplate='%{x}<br>Net In: +%{y:,.0f}<br>Price: %{customdata[0]:.1f}<br>Own: %{customdata[1]:.1f}%<extra></extra>',
        customdata=risers[['price', 'ownership']].values
    ))
    risers_fig.update_layout(template='plotly_white', height=380, xaxis_tickangle=-45,
                             yaxis_title='Net Transfers In', showlegend=False,
                             yaxis=dict(range=[0, risers['net_transfers_gw'].max() * 1.1]),
                             font=dict(family=FONT_FAMILY))

    fallers = filtered.nsmallest(20, 'net_transfers_gw')
    fallers_fig = go.Figure()
    fallers_fig.add_trace(go.Bar(
        x=fallers['web_name'], y=fallers['net_transfers_gw'],
        marker_color=COLORS['danger'],
        text=[f"{abs(int(x)):,}" for x in fallers['net_transfers_gw']],
        textposition='outside',
        hovertemplate='%{x}<br>Net out: %{y:,.0f}<br>Price: %{customdata[0]:.1f}<br>Own: %{customdata[1]:.1f}%<extra></extra>',
        customdata=fallers[['price', 'ownership']].values
    ))
    fallers_fig.update_layout(template='plotly_white', height=380, xaxis_tickangle=-45,
                              yaxis_title='Net Transfers Out', showlegend=False,
                              yaxis=dict(range=[fallers['net_transfers_gw'].min() * 1.1, 0]),
                              font=dict(family=FONT_FAMILY))

    scatter_fig = px.scatter(
        filtered[filtered['ownership'] >= 1],
        x='net_transfers_gw', y='cost_change_start',
        color='position', size='ownership',
        hover_name='web_name',
        hover_data=['team_name', 'price', 'form', 'transfers_in_gw', 'transfers_out_gw'],
        color_discrete_map={'GKP': '#666', 'DEF': COLORS['primary'], 'MID': COLORS['accent'], 'FWD': COLORS['info']}
    )
    scatter_fig.add_hline(y=0, line_dash='dash', line_color='#999')
    scatter_fig.add_vline(x=0, line_dash='dash', line_color='#999')
    scatter_fig.update_layout(template='plotly_white', height=400,
                              xaxis_title='Net Transfers This GW', yaxis_title='Season Price Change (m)',
                              font=dict(family=FONT_FAMILY))

    sorted_by_activity = filtered.copy()
    sorted_by_activity['abs_net'] = sorted_by_activity['net_transfers_gw'].abs()
    cols = ['web_name', 'team_name', 'position', 'price', 'transfers_in_gw', 'transfers_out_gw',
            'net_transfers_gw', 'transfer_ratio', 'price_status', 'price_progress', 'price_predicted',
            'own_delta_dl',
            'price_delta_dl', 'cost_change_start', 'form', 'ownership']
    for c in ('price_status', 'price_progress', 'price_predicted'):
        if c not in sorted_by_activity.columns:
            sorted_by_activity[c] = None
    table_data = prepare_table_data(sorted_by_activity.nlargest(50, 'abs_net'), cols)

    basis = get_data().get('delta_basis') or 'this gameweek'
    _pt = get_data().get('price_tracker_at')
    tracker_txt = (f"Price Status, Progress and Predicted come straight from FPL's official price "
                   f"change tracker (read at {datetime.fromtimestamp(_pt, tz=ZoneInfo('Europe/London')):%H:%M}; "
                   f"a price changes when progress reaches \u00b1100% at the overnight update). "
                   if _pt else "FPL's price tracker isn't available right now, so those columns are empty. ")
    note = (tracker_txt + f"Own \u0394 and \u00a3 \u0394 are the change since {basis}, so an "
            f"international break is covered in full. Ownership at the deadline comes from each "
            f"player's FPL history (the owners FPL recorded that gameweek, over the managers "
            f"playing it); players without one use net transfers since the deadline.")
    return (ranked_bars(risers_fig), ranked_bars(fallers_fig),
            tidy_scatter(scatter_fig, 'Net transfers this gameweek', 'Price change this season, £m',
                         score=lambda x, y: abs(x)), table_data, note, [])


# Price Status sorts by meaning, not alphabetically: rises first, then no
# change, then drops (reversed on the second click).
PRICE_STATUS_ORDER = {'Very likely to rise': 0, 'Likely to rise': 1, 'Unlikely to change': 2,
                      'Likely to drop': 3, 'Very likely to drop': 4, 'Calibrating': 5, 'Locked': 6}


@callback(
    Output('xfer-table', 'data', allow_duplicate=True),
    Input('xfer-table', 'sort_by'),
    State('xfer-table', 'data'),
    prevent_initial_call=True
)
def sort_xfer_table(sort_by, rows):
    if not sort_by or not rows:
        raise PreventUpdate
    col, desc = sort_by[0]['column_id'], sort_by[0]['direction'] == 'desc'

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    if col == 'price_status':
        # Within a status, the strongest move first (by FPL's predicted %)
        def key(r):
            pred = num(r.get('price_predicted')) or 0.0
            return (PRICE_STATUS_ORDER.get(r.get('price_status'), 7), -pred)
        return sorted(rows, key=key, reverse=desc)
    present = [r for r in rows if r.get(col) not in (None, '')]
    missing = [r for r in rows if r.get(col) in (None, '')]
    if all(num(r.get(col)) is not None for r in present):
        present.sort(key=lambda r: num(r.get(col)), reverse=desc)
    else:
        present.sort(key=lambda r: str(r.get(col)).lower(), reverse=desc)
    return present + missing   # blanks always last


def _team_goals_vs_xg(fixtures, ledger):
    """Season-to-date goals and xG for and against per team, over the
    matches the xG ledger covers (so the two are like for like)."""
    out = {}
    for f in fixtures or []:
        if not (f.get('finished') or f.get('finished_provisional')):
            continue
        if f.get('team_h_score') is None or f.get('team_a_score') is None:
            continue
        for tid, gf, ga in ((f['team_h'], f['team_h_score'], f['team_a_score']),
                            (f['team_a'], f['team_a_score'], f['team_h_score'])):
            rec = ((ledger or {}).get(tid) or {}).get(f.get('id')) or {}
            if rec.get('xgc') is None or rec.get('xgf') is None:
                continue
            s_ = out.setdefault(tid, {'n': 0, 'gf': 0, 'ga': 0, 'xgf': 0.0, 'xga': 0.0})
            s_['n'] += 1
            s_['gf'] += gf
            s_['ga'] += ga
            s_['xgf'] += float(rec['xgf'])
            s_['xga'] += float(rec['xgc'])
    return out


def _rating_word(mult, higher_is):
    """'strong' / 'average' / 'weak' for an attack multiplier, or 'leaky' /
    'average' / 'tight' for a goals-against one."""
    if higher_is == 'attack':
        return 'strong' if mult >= 1.1 else 'weak' if mult <= 0.9 else 'average'
    return 'leaky' if mult >= 1.1 else 'tight' if mult <= 0.9 else 'average'


def _goals_vs_xg_line(team, stats, view):
    """'Chelsea so far: conceded 12 from 8.8 xG' plus what it suggests.
    Goals running well ahead of or behind the chances rarely lasts."""
    if not stats or not stats.get('n'):
        return []
    if view == 'defence':
        g, x = stats['ga'], stats['xga']
        line = f"{team} so far: conceded {g} from {x:.1f} xG ({stats['n']} games)"
        if g >= x + 1.5:
            verdict = "more than their chances allowed: bad luck or keeper"
        elif g <= x - 1.5:
            verdict = "fewer than their chances allowed: lucky, may not last"
        else:
            verdict = "in line with the chances they allow"
    else:
        g, x = stats['gf'], stats['xgf']
        line = f"{team} so far: scored {g} from {x:.1f} xG ({stats['n']} games)"
        if g >= x + 1.5:
            verdict = "more than their chances: hot finishing, may not last"
        elif g <= x - 1.5:
            verdict = "fewer than their chances: should pick up"
        else:
            verdict = "in line with the chances they create"
    return [line, f"  \u2192 {verdict}"]


def _outlook_why(row, gw, fx, view, fmt, ratings, names, id_by_short, season_gx, odds):
    """Tap/hover text for one Fixture outlook cell: the number, then what
    drives it — the opponent's rating, this team's rating, the venue, the
    team's goals against its xG so far, and whether market odds are in."""
    tid, team = row['tid'], row['name']
    lines = [f"<b>{team} \u007c GW{gw}</b>"]
    for opp_short, venue, val, exp_goals in fx:
        opp_id = id_by_short.get(opp_short)
        opp = names.get(opp_id, opp_short)
        where = 'home' if venue == 'H' else 'away'
        if view == 'defence':
            lines.append(f"v {opp} ({where}): clean sheet {val:.0f}%")
            lines.append(f"  {opp} expected to score {exp_goals:.2f}")
        else:
            lines.append(f"v {opp} ({where}): expected goals {exp_goals:.2f}")
        if ratings and opp_id is not None:
            if view == 'defence':
                o = float(np.exp(ratings['att'].get(opp_id, 0.0)))
                lines.append(f"  {opp} attack \u00d7{o:.2f} ({_rating_word(o, 'attack')})")
            else:
                o = float(np.exp(ratings['def'].get(opp_id, 0.0)))
                lines.append(f"  {opp} defence \u00d7{o:.2f} ({_rating_word(o, 'against')})")
        if odds and opp_id is not None and (odds.get(tid) or {}).get(opp_id):
            lines.append("  bookmaker odds included")
    if ratings:
        if view == 'defence':
            own = float(np.exp(ratings['def'].get(tid, 0.0)))
            lines.append(f"{team} defence \u00d7{own:.2f} ({_rating_word(own, 'against')})")
        else:
            own = float(np.exp(ratings['att'].get(tid, 0.0)))
            lines.append(f"{team} attack \u00d7{own:.2f} ({_rating_word(own, 'attack')})")
        n_mkt = (ratings.get('n_market_upcoming') or 0) + (ratings.get('n_market_past') or 0)
        lines.append("  (\u00d71.00 = league average, from xG this season"
                     + (" + last" if ratings.get('n_last') else "")
                     + (" and bookmaker prices" if n_mkt else "") + ")")
    lines += _goals_vs_xg_line(team, season_gx.get(tid), view)
    return '<br>'.join(lines)


# --- FIXTURE OUTLOOK: modelled grid, not FDR integers ---
@callback(
    [Output('fo-heatmap', 'figure'), Output('fo-table', 'children'),
     Output('fo-why-store', 'data'), Output('fo-heatmap', 'style')],
    [Input('visit-fixture-outlook', 'data'), Input('fo-gws', 'value'),
     Input('fo-view', 'value'), Input('fo-sort', 'value'), Input('fo-basis', 'value')],
    prevent_initial_call=True
)
def update_fixture_outlook(page, n_gws, view, sort_by, basis='all'):
    _need_visit(page)
    blank = go.Figure(); blank.update_layout(template='plotly_white', height=320)

    data = get_data()
    fixtures, teams_df = data.get('fixtures_data'), data.get('teams_df')
    if not fixtures or teams_df is None or teams_df.empty:
        return blank, html.P("Data not loaded yet.", style={'color': COLORS['text_light']}), {}, {}

    try:
        n_gws = max(1, min(38, int(n_gws or 6)))
    except (TypeError, ValueError):
        n_gws = 6

    anchor_gw = data.get('fixture_anchor_gw') or (data.get('next_gw_num', 1) - 1)
    odds = data.get('odds_lambdas')
    ledger = data.get('xg_ledger')
    ratings = data.get('team_ratings')
    if basis == 'season':
        # How teams have actually played: no bookmaker prices (in the ratings
        # or on single fixtures) and no FPL difficulty ratings
        ratings, odds = season_only_ratings(data), None
        if not ratings:
            return blank, html.P("Not enough matches this season to rate teams on xG alone yet.",
                                 style={'color': COLORS['text_light']}), {}, {}

    if view == 'defence':
        model = calculate_expected_clean_sheets(fixtures, teams_df, anchor_gw,
                                                num_gws=n_gws, odds_lambdas=odds,
                                                xg_ledger=ledger, ratings=ratings)
        # fixtures: (gw, opp, venue, p_cs) — p_cs already a probability
        cell_fn = lambda v: v * 100
        fmt = '{:.0f}%'
        total_label, total_fmt = 'Expected CS', '{:.2f}'
        good_high = True
    else:
        genv = calculate_goal_environment(fixtures, teams_df, anchor_gw,
                                          num_gws=n_gws, odds_lambdas=odds,
                                          xg_ledger=ledger, ratings=ratings)
        model = genv
        # fixtures: (gw, opp, venue, env_ratio) — convert ratio to goals
        cell_fn = None
        fmt = '{:.2f}'
        total_label, total_fmt = 'Expected goals', '{:.2f}'
        good_high = True

    lg_avg = 1.40
    for v in model.values():
        if isinstance(v, dict) and v.get('league_avg_goals'):
            lg_avg = v['league_avg_goals']
            break

    short = dict(zip(teams_df['id'], teams_df['short_name']))
    names = dict(zip(teams_df['id'], teams_df['name']))
    id_by_short = {v: k for k, v in short.items()}
    season_gx = _team_goals_vs_xg(fixtures, ledger)
    gws = sorted({gw for v in model.values()
                  for (gw, *_rest) in (v.get('fixtures') or []) if gw})[:n_gws]
    if not gws:
        return blank, html.P("No upcoming fixtures in range.",
                             style={'color': COLORS['text_light']}), {}, {}

    rows = []
    for tid, v in model.items():
        cells = {g: [] for g in gws}
        for (gw, opp, ven, val) in (v.get('fixtures') or []):
            if gw in cells:
                # (opponent, venue, cell value, expected goals: against for
                # the defence view, for the attack view)
                exp_goals = (-np.log(max(val, 1e-6)) if view == 'defence' else val * lg_avg)
                cells[gw].append((opp, ven, val * 100 if view == 'defence' else val * lg_avg, exp_goals))
        vals = [x[2] for g in gws for x in cells[g]]
        if not vals:
            continue
        rows.append({
            'tid': tid, 'name': names.get(tid, '?'), 'cells': cells,
            'total': sum(vals), 'worst': min(vals), 'n': len(vals),
        })
    if not rows:
        return blank, html.P("No fixtures to show.", style={'color': COLORS['text_light']}), {}, {}

    if sort_by == 'name':
        rows.sort(key=lambda r: r['name'])
    else:
        rows.sort(key=lambda r: r['total'], reverse=(sort_by == 'total'))

    # Cell geometry: a fixed width per gameweek beats fitting the screen,
    # because a 380px phone divided by 6 columns gives 45px cells in which
    # nothing is readable. The container scrolls instead.
    compact = len(gws) > 4
    cell_w = 74 if compact else 96
    size = {'minWidth': f'{112 + cell_w * len(gws)}px', 'maxWidth': f'{112 + 170 * len(gws)}px'}   # labels + cells

    z, text, hover = [], [], []
    why = {}      # "Team|GWn" -> full explanation, shown under the grid on tap
    for r in rows:
        zr, tr, hr = [], [], []
        for g in gws:
            fx = r['cells'][g]
            if not fx:
                zr.append(None); tr.append('BGW'); hr.append('Blank gameweek')
            else:
                tot = sum(x[2] for x in fx)
                zr.append(tot)
                label = ' + '.join(f"{o} ({vn})" for o, vn, *_ in fx)
                if len(fx) > 1:
                    tr.append(f"DGW<br>{fmt.format(tot)}")
                elif compact:
                    # Narrow cells: opponent only on the top line, no venue
                    # brackets, so the number underneath stays legible.
                    tr.append(f"{fx[0][0]}<br>{fmt.format(tot)}")
                else:
                    tr.append(f"{label}<br>{fmt.format(tot)}")
                why[f"{r['name']}|GW{g}"] = _outlook_why(r, g, fx, view, fmt, ratings, names,
                                                          id_by_short, season_gx, odds)
                # Short label: a long one is clipped at the edge of a phone
                # screen; the full reasons appear under the grid on tap.
                hr.append(f"{r['name']} \u00b7 GW{g}<br>{label}: {fmt.format(tot)}"
                          f"<br><i>tap for why</i>")
        z.append(zr); text.append(tr); hover.append(hr)

    fig = go.Figure(go.Heatmap(
        z=z, x=[f"GW{g}" for g in gws], y=[r['name'] for r in rows],
        text=text, texttemplate='%{text}',
        textfont={'size': 13, 'family': FONT_FAMILY},
        hovertext=hover, hoverinfo='text',
        hoverlabel=dict(align='left', font=dict(size=12, family=FONT_FAMILY)),
        colorscale=[[0, '#ec86a8'], [0.25, '#f5bccf'], [0.5, '#f7f3f8'],
                    [0.75, '#a9e0c5'], [1, '#4cc58e']],
        showscale=False, xgap=2, ygap=2))
    fig.update_layout(template='plotly_white',
                      height=max(360, 40 * len(rows) + 40),
                      margin=dict(t=34, b=6, l=108, r=4),
                      xaxis=dict(side='top', fixedrange=True,
                                 tickfont={'size': 14}),
                      yaxis=dict(autorange='reversed', fixedrange=True, tickfont={'size': 14}),
                      font=dict(family=FONT_FAMILY))

    table = _table(
        data=[{'team': r['name'], 'total': round(r['total'], 2),
               'per_fix': round(r['total'] / r['n'], 2),
               'worst': round(r['worst'], 2), 'n': r['n']} for r in rows],
        columns=[
            {'name': 'Team', 'id': 'team'},
            {'name': f'{total_label} (window)', 'id': 'total', 'type': 'numeric',
             'format': {'specifier': '.2f'}},
            {'name': 'Per fixture', 'id': 'per_fix', 'type': 'numeric',
             'format': {'specifier': '.2f'}},
            {'name': 'Worst GW', 'id': 'worst', 'type': 'numeric',
             'format': {'specifier': '.2f'}},
            {'name': 'Fixtures', 'id': 'n', 'type': 'numeric'},
        ],
        sort_action='native',
        style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER,
        style_data=TABLE_STYLE_DATA,
        style_data_conditional=[{'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'}])
    return fig, table, why, size


@callback(
    Output('fo-why', 'children'),
    [Input('fo-heatmap', 'clickData'), Input('fo-why-store', 'data')],
    prevent_initial_call=True
)
def show_outlook_why(click, why):
    """The reasons behind a tapped Fixture outlook cell, in a panel under
    the grid (readable on a phone, unlike a hover label). A redrawn grid
    (new view, window or sort) clears the panel."""
    if ctx.triggered_id != 'fo-heatmap' or not click or not why:
        return None
    pt = (click.get('points') or [{}])[0]
    text = why.get(f"{pt.get('y')}|{pt.get('x')}")
    if not text:
        return None
    lines = text.split('<br>')
    body = []
    for i, ln in enumerate(lines):
        plain = ln.replace('<b>', '').replace('</b>', '')
        indent = plain.startswith('  ')
        body.append(html.Div(plain.strip(), style={
            'fontWeight': '700' if i == 0 else '400',
            'fontSize': '16px' if i == 0 else '14px',
            'marginLeft': '14px' if indent else '0',
            'color': COLORS['text_light'] if indent else COLORS['text_dark'],
            'marginBottom': '6px' if i == 0 else '2px'}))
    return html.Div(body, style={'backgroundColor': '#f8f9fa', 'border': '1px solid #e0e0e0',
                                 'borderRadius': '6px', 'padding': '12px 14px'})


# --- PROJECTIONS ---
# Every player's projected points for the next gameweek (with the parts
# behind the number) or the next five, week by week. Same figures as the
# rest of the app and the ones the Model Lab scores.
PJ_HORIZON = 5
PJ_PARTS = [('xp_appear', 'Playing'), ('xp_goals', 'Goals'), ('xp_assists', 'Assists'),
            ('xp_cs', 'Clean sheet'), ('xp_defcon', 'Defcon'), ('xp_saves', 'Saves'),
            ('xp_bonus', 'Bonus'), ('xp_gc', 'Conceded')]


def _pj_num(v, nd=1):
    """Rounded float, or None for a missing value (NaN isn't valid JSON)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if (v != v or v in (float('inf'), float('-inf'))) else round(v, nd)


def _pj_fixtures(fixtures_data, teams_df, gws):
    """{team id: {gameweek: 'LIV (H)'}}; a double reads 'LIV (H) + EVE (A)',
    a blank gameweek is simply missing."""
    short = dict(zip(teams_df['id'], teams_df['short_name'])) if teams_df is not None and len(teams_df) else {}
    out = {}
    for f in fixtures_data or []:
        g = f.get('event')
        if g not in gws:
            continue
        for me, opp, venue in ((f['team_h'], f['team_a'], 'H'), (f['team_a'], f['team_h'], 'A')):
            out.setdefault(me, {}).setdefault(g, []).append(f"{short.get(opp, '?')} ({venue})")
    return {t: {g: ' + '.join(v) for g, v in d.items()} for t, d in out.items()}


def projection_rows(data, view):
    """(rows, gameweeks) for the Projections table: one dict per player."""
    dfa, nxt = data.get('df_active'), data.get('next_gw_num')
    if dfa is None or dfa.empty or not nxt:
        return [], []
    last = max((e.get('id') or 0 for e in (data.get('bootstrap_data') or {}).get('events') or []), default=38) or 38
    gws = [g for g in range(int(nxt), int(nxt) + (PJ_HORIZON if view == 'five' else 1)) if g <= last]
    if not gws:
        return [], []
    fx = _pj_fixtures(data.get('fixtures_data'), data.get('teams_df'), set(gws))
    proj = None
    if view == 'five':
        proj, _ = planner_projections(data, gws)
    start_scale = 100.0 if pd.to_numeric(dfa.get('start_rate'), errors='coerce').max() <= 1.5 else 1.0
    rows = []
    for r in dfa.to_dict('records'):
        pid, team = int(r['id']), r.get('team')
        avail = _pj_num(r.get('avail_pct'), 0)
        row = {'id': pid, 'name': r.get('web_name'), 'team': r.get('team_name'), 'pos': r.get('position'),
               'price': _pj_num(r.get('price')), 'own': _pj_num(r.get('ownership')),
               'avail': 100 if avail is None else avail,
               'news': (r.get('news') or '') if (avail is not None and avail < 100) else ''}
        team_fx = fx.get(team, {})
        if view == 'five':
            if pid not in proj.index:
                continue
            week = [float(proj.at[pid, g]) for g in gws]
            row.update({f'g{g}': round(v, 1) for g, v in zip(gws, week)})
            row['total'] = round(sum(week), 1)
            row['avg'] = round(sum(week) / len(gws), 1)
            row['fixtures'] = ', '.join(team_fx.get(g, 'none') for g in gws)
            # FPL publishes xP for the next gameweek only, so the comparison
            # covers that week alone
            ep = _pj_num(r.get('ep_next'))
            row['ep'] = ep
            row['diff'] = round(week[0] - ep, 1) if ep is not None else None
        else:
            p, ep = _pj_num(r.get('proj_pts_next'), 2), _pj_num(r.get('ep_next'))
            sr = _pj_num(r.get('start_rate'), 3)
            row.update({'proj': _pj_num(p), 'ep': ep,
                        'diff': round(p - ep, 1) if p is not None and ep is not None else None,
                        'fixture': team_fx.get(gws[0], 'No fixture'),
                        'mins': _pj_num(r.get('exp_mins_next'), 0),
                        'start': None if sr is None else round(sr * start_scale),
                        'p10': _pj_num(r.get('p_10'), 0)})
            row.update({c: _pj_num(r.get(c)) for c, _ in PJ_PARTS})
        rows.append(row)
    return rows, gws


def _pj_columns(view, gws):
    num = lambda name, cid, spec='.1f': {'name': name, 'id': cid, 'type': 'numeric', 'format': {'specifier': spec}}
    head = [{'name': 'Player', 'id': 'name'}, {'name': 'Team', 'id': 'team'}, {'name': 'Pos', 'id': 'pos'},
            num('£m', 'price')]
    tail = [num('Owned %', 'own'), {'name': 'News', 'id': 'news'}]
    if view == 'five':
        return (head + [num('Total', 'total'), num('Per GW', 'avg')] + [num(f'GW{g}', f'g{g}') for g in gws]
                + [num(f'FPL xP GW{gws[0]}', 'ep'), num(f'vs FPL GW{gws[0]}', 'diff', '+.1f'),
                   {'name': 'Fixtures', 'id': 'fixtures'}] + tail)
    return (head + [{'name': 'Fixture', 'id': 'fixture'}, num('Projected', 'proj'), num('FPL xP', 'ep'),
                    num('v FPL', 'diff', '+.1f'), num('Mins', 'mins', '.0f'), num('Start %', 'start', '.0f')]
            + [num(label, c) for c, label in PJ_PARTS] + [num('10+ pts %', 'p10', '.0f')] + tail)


def _pj_styles(view, gws):
    st = [{'if': {'column_id': 'name'}, 'fontWeight': '700'},
          {'if': {'column_id': 'total' if view == 'five' else 'proj'}, 'fontWeight': '800',
           'backgroundColor': '#f6f0f8'},
          *_mine_rows('name'),
          {'if': {'filter_query': '{avail} < 100', 'column_id': 'news'}, 'backgroundColor': '#fff8e1',
           'color': '#7a5600'},
          {'if': {'filter_query': '{avail} < 50', 'column_id': 'news'}, 'backgroundColor': '#fde8ef',
           'color': COLORS['danger_text']}]
    if view == 'five':
        for g in gws:
            c = f'g{g}'
            st += [{'if': {'filter_query': f'{{{c}}} >= 4.5', 'column_id': c}, 'backgroundColor': '#e6fff2'},
                   {'if': {'filter_query': f'{{{c}}} >= 6', 'column_id': c}, 'backgroundColor': '#b9f5d3',
                    'fontWeight': '700'},
                   {'if': {'filter_query': f'{{{c}}} < 1', 'column_id': c}, 'color': '#a99fae'}]
    st += [{'if': {'filter_query': '{diff} >= 1', 'column_id': 'diff'}, 'color': COLORS['success_text'],
            'fontWeight': '700'},
           {'if': {'filter_query': '{diff} <= -1', 'column_id': 'diff'}, 'color': COLORS['danger_text'],
            'fontWeight': '700'}]
    return st


@callback(
    [Output('pj-top', 'children'), Output('pj-title', 'children'), Output('pj-sub', 'children'),
     Output('pj-table', 'columns'), Output('pj-table', 'data'), Output('pj-table', 'style_data_conditional'),
     Output('pj-table', 'sort_by'), Output('pj-table', 'page_current'), Output('pj-note', 'children')],
    [Input('visit-projections', 'data'), Input('pj-view', 'value'), Input('pj-position', 'value'),
     Input('pj-team', 'value'), Input('pj-price', 'value'), Input('pj-search', 'value'),
     Input('pj-own', 'value'), Input('mine-key', 'data')],
    [State('saved-team-id', 'data'), State('pending-transfers', 'data')],
    prevent_initial_call=True
)
@with_pending
def render_projections(visit, view, position, team, max_price, search, max_own=None, _key=None, team_id=None):
    _need_visit(visit)
    view = 'five' if view == 'five' else 'next'
    data = get_data()
    rows, gws = projection_rows(data, view)
    if not rows:
        return (html.Div(), "No upcoming gameweek", "Projections return when the next gameweek is scheduled.",
                [], [], [], [], 0, "")
    key = 'total' if view == 'five' else 'proj'
    mine = my_players(team_id)
    for r in rows:
        r['mine'] = int(r['id'] in mine)
    if team and team != 'All':
        rows = [r for r in rows if r['team'] == team]
    if max_price not in (None, ''):
        try:
            rows = [r for r in rows if r['price'] is not None and r['price'] <= float(max_price)]
        except (TypeError, ValueError):
            pass
    if max_own not in (None, ''):
        try:
            cap = min(max(float(max_own), 0.0), 100.0)
            rows = [r for r in rows if r['own'] is not None and r['own'] <= cap]
        except (TypeError, ValueError):
            pass
    # Best pick per position, within the team, price and ownership filters
    names = {'GKP': 'Goalkeeper', 'DEF': 'Defender', 'MID': 'Midfielder', 'FWD': 'Forward'}
    tiles = []
    for pos, label in names.items():
        pool = [r for r in rows if r['pos'] == pos and r.get(key) is not None]
        if not pool:
            continue
        b = max(pool, key=lambda r: r[key])
        where = b['fixture'] if view == 'next' else f"{b['avg']:.1f} a week"
        tiles.append(html.Div([html.P(f"Top {label.lower()}" + (", yours" if b['mine'] else ""), className='tile-label'),
                               html.Div(b['name'], className='tile-value', style={'fontSize': '22px'}),
                               html.Div(f"{b[key]:.1f} pts | {where}", className='tile-sub')], className='tile'))
    top = html.Div(tiles, className='tile-grid') if tiles else html.Div()

    if position and position != 'All':
        rows = [r for r in rows if r['pos'] == position]
    q = (search or '').strip().lower()
    if q:
        rows = [r for r in rows if q in str(r['name']).lower()]
    rows.sort(key=lambda r: -(r.get(key) or 0))

    if view == 'five':
        title = f"Gameweeks {gws[0]} to {gws[-1]}" if len(gws) > 1 else f"Gameweek {gws[0]}"
        sub = ("Projected points week by week, each against that week's opponent. Greener cells are bigger "
               "weeks; doubles count both matches and blanks count nothing. FPL only publishes its xP for "
               f"the next gameweek, so FPL xP and vs FPL cover GW{gws[0]} alone.")
    else:
        title = f"Gameweek {gws[0]}"
        sub = ("Projected points and where they come from. The eight parts from Playing to Conceded add up to "
               "the projection. v FPL is the model minus FPL's own xP.")
    if mine:
        sub = [sub, html.Span([html.I(className='mine-key'), "Your players"], className='mine-line')]
    parts = []
    dl = _uk_when((data.get('next_gw') or {}).get('deadline_time'))
    if dl:
        parts.append(f"Gameweek {gws[0]} deadline: {dl}")
    last = data.get('last_refresh') or 0
    if last:
        when = datetime.fromtimestamp(last, tz=ZoneInfo('Europe/London'))
        parts.append(f"Projections updated {when:%a} {when:%H:%M}")
    parts.append("Refreshed about every 3 hours")
    return (top, title, sub, _pj_columns(view, gws), rows, _pj_styles(view, gws),
            [{'column_id': key, 'direction': 'desc'}], 0, " | ".join(parts) + ".")


# --- SEASON REPLAY INPUTS (offline tuning) ---
# Not on any page: run_backtest / run_backtest_sweep replay the season with
# only the data each deadline had. Use from a Python shell, e.g.
#   inp = _gather_backtest_inputs(get_data(), DATA['df_active'], DATA['fixtures_data'])
#   run_backtest_sweep(inp['histories'], inp['meta'], DATA['fixtures_data'], DATA['teams_df'], inp['gws'])
def _gather_backtest_inputs(data, dfa, fixtures):
    """
    Player histories, metadata, gameweeks and priors for the walk-forward
    backtest and the parameter sweep. Fetches missing histories within a
    time budget (Render kills long requests) and caches them, so a second
    press picks up where the first left off. Returns a dict, or a message
    string when there isn't enough to work with yet.
    """
    finished_gws = sorted({f['event'] for f in fixtures
                           if f.get('event') and (f.get('finished') or
                                                  f.get('finished_provisional'))})
    # GW1 has no prior history to reconstruct from, so scoring starts at GW2
    gws = [g for g in finished_gws if g >= 2]
    if not gws:
        return ("No completed gameweeks with a prior gameweek to learn from yet. "
                "The backtest becomes available from GW2.")


    # Fetch budget. Render kills long-running HTTP requests, and fetching
    # ~600 element-summaries inside a callback blows straight through that —
    # the spinner then hangs forever with nothing in the logs. So: seed from
    # whatever the refresh already pulled, restrict to players with a real
    # sample, and time-box the rest. A partial fetch still produces a valid
    # backtest over fewer players; a killed request produces nothing.
    t_start = time.time()
    cached = dict(data.get('backtest_histories') or {})
    seed = data.get('player_histories') or {}
    for _k, _v in seed.items():
        cached.setdefault(int(_k), _v)

    wanted = dfa[dfa['minutes'] >= BACKTEST_MIN_MINUTES]['id'].astype(int).tolist()
    missing = [p for p in wanted if p not in cached]
    print(f"[backtest] {len(wanted)} players in scope, {len(missing)} to fetch, "
          f"budget {BACKTEST_FETCH_BUDGET}s")

    if missing:
        for i in range(0, len(missing), BACKTEST_CHUNK):
            if time.time() - t_start > BACKTEST_FETCH_BUDGET:
                print(f"[backtest] fetch budget spent, continuing with "
                      f"{len(cached)} players")
                break
            chunk = missing[i:i + BACKTEST_CHUNK]
            cached.update(fetch_player_history_batch(chunk, max_workers=10))
            print(f"[backtest] fetched {min(i + BACKTEST_CHUNK, len(missing))}"
                  f"/{len(missing)} ({time.time() - t_start:.0f}s)")
        with DATA_LOCK:
            DATA['backtest_histories'] = cached

    usable = {k: v for k, v in cached.items() if k in set(wanted)}
    if len(usable) < 30:
        return (f"Only {len(usable)} player histories available. Press the button "
                f"again — each press fetches another batch and keeps what it already has.")
    print(f"[backtest] scoring {len(usable)} players over GWs {gws}")

    # Start-of-season price (today's minus this season's change), so the
    # price prior can't see rises earned by the results being predicted
    _start_price = (pd.to_numeric(dfa['price'], errors='coerce')
                    - pd.to_numeric(dfa.get('cost_change_start', 0), errors='coerce').fillna(0))
    meta = {int(r.id): {'position': r.position, 'team': int(r.team),
                        'web_name': r.web_name, 'pen_rank': getattr(r, 'pen_rank', None),
                        'price': float(p) if pd.notna(p) else None}
            for r, p in zip(dfa.itertuples(), _start_price)}
    priors = data.get('last_season_priors', {})
    return {'histories': usable, 'meta': meta, 'gws': gws, 'priors': priors,
            't_start': t_start}


# --- MODEL LAB ---
# One job: how close the app's projections and FPL's xP came to the points
# actually scored. Both are the last numbers saved before each deadline
# (record_predictions); refresh_model_scoreboard scores finished gameweeks.

def _uk_when(ts_iso):
    """'Sat 7 Nov, 11:00' (UK time) from a UTC ISO timestamp."""
    dt = _to_utc_naive(ts_iso) if ts_iso else None
    if not dt:
        return None
    dt = dt.replace(tzinfo=timezone.utc).astimezone(ZoneInfo('Europe/London'))
    return f"{dt:%a} {dt.day} {dt:%b}, {dt:%H:%M}"


def _lab_tracked_gws():
    """Gameweeks with projections locked in at the deadline: the GitHub log
    when it's set up, otherwise whatever this server has saved."""
    logs = DATA.get('pred_logs') or {}
    return sorted(gw for gw, v in logs.items() if v.get('source') == 'github' or not model_log_enabled())


def _lab_footer(board):
    """A quiet line on what's tracked and what's next, plus a warning only
    if this gameweek's projections couldn't be saved."""
    parts, tracked = [], _lab_tracked_gws()
    if tracked:
        parts.append(f"Tracked since Gameweek {tracked[0]}")
    nxt, dl = board.get('next_gw'), _uk_when(board.get('next_deadline'))
    live = [g for g in board.get('pending') or [] if g != nxt]
    if live:
        parts.append(f"Gameweek {live[-1]} is scored once it finishes")
    if nxt and dl:
        parts.append(f"Gameweek {nxt} projections lock at the deadline, {dl}")
    st = DATA.get('model_log_status') or {}
    warn = bool(model_log_enabled() and st and not st.get('ok'))
    return html.Div([
        html.Div("This gameweek's projections couldn't be saved yet. It tries again at the next refresh.",
                 className='lab-warn') if warn else None,
        html.P(" | ".join(parts) + ".", className='lab-note') if parts else None,
    ])


def _lab_vs(label, m, f, better, fmt, note):
    """One head-to-head tile: model vs FPL xP, the better one in green."""
    win = None
    if m is not None and f is not None and m != f:
        win = 'model' if (m < f) == (better == 'lower') else 'fpl'

    def side(key, name, v):
        return html.Div([html.Div(name, className='vs-who'),
                         html.Div(fmt(v) if v is not None else '\u2013', className='vs-num')],
                        className='vs-side win' if win == key else 'vs-side')
    return html.Div([html.P(label, className='tile-label'),
                     html.Div([side('model', 'Model', m), side('fpl', 'FPL xP', f)], className='vs-row'),
                     html.Div(note, className='tile-sub')], className='tile')


@callback(
    [Output('lab-scoreboard', 'children'), Output('lab-gw', 'options'), Output('lab-gw', 'value'),
     Output('lab-gw-section', 'style')],
    Input('visit-model-lab', 'data'),
    State('lab-gw', 'value'),
    prevent_initial_call=True
)
def render_lab_scoreboard(page, chosen):
    _need_visit(page)
    board = DATA.get('model_scoreboard')
    if board is None and DATA.get('bootstrap_data'):
        board = refresh_model_scoreboard()
    board = board or {}
    hidden = {'display': 'none'}

    if not board.get('gws'):
        tracked = [g for g in _lab_tracked_gws() if g in (board.get('pending') or [])]
        first = tracked[0] if tracked else board.get('next_gw')
        return html.Div([
            html.Div([
                html.P("No results yet", className='tile-label'),
                html.Div(f"The first comparison arrives when Gameweek {first} finishes." if first else
                         "The first comparison arrives after the next gameweek.", className='lab-empty-title'),
                html.P("Before every deadline, the app's projection and FPL's xP for every player are locked "
                       "in. Once the gameweek is over, both are checked against the points scored, and the "
                       "results build up here week by week.", className='lab-empty-text'),
            ], className='lab-empty'),
            _lab_footer(board),
        ]), [], None, hidden

    b, per = board, board['per_gw']
    n = b['gws']
    plural = 's' if n != 1 else ''
    ahead, behind = b['rmse_model'] < b['rmse_fpl'], b['rmse_model'] > b['rmse_fpl']
    pct = abs(b['rmse_fpl'] - b['rmse_model']) / max(b['rmse_fpl'], 1e-9) * 100
    title = "The model is ahead" if ahead else ("FPL's xP is ahead" if behind else "Level so far")
    text = (f"Its typical error is {pct:.0f}% {'lower' if ahead else 'higher'} than FPL's xP "
            f"({b['rmse_model']:.2f} vs {b['rmse_fpl']:.2f} points), and it was the more accurate of the two "
            f"in {b['won_model']} of {n} gameweek{plural}." if (ahead or behind) else
            f"Both have a typical error of {b['rmse_model']:.2f} points.")
    verdict = html.Div([
        html.P(f"After {n} gameweek{plural} | {b['n']:,} player projections", className='tile-label'),
        html.H2(title), html.P(text, className='lab-verdict-text'),
        _lab_footer(board),
    ], className='lab-verdict behind' if behind else 'lab-verdict')

    tiles = html.Div([
        _lab_vs("Typical error", b['rmse_model'], b['rmse_fpl'], 'lower', lambda v: f"{v:.2f}",
                "Points a projection is usually out by. Lower is better."),
        _lab_vs("Closer to the score", b['closer_model'], b['closer_fpl'], 'higher', lambda v: f"{v:.0f}%",
                "Share of players whose projection was nearer."),
        _lab_vs("Top 10 picks", b['top10_model'], b['top10_fpl'], 'higher', lambda v: f"{v:.1f}",
                "Average points of each one's 10 highest projections."),
        _lab_vs("Captain pick", b['cap_model_pts'], b['cap_fpl_pts'], 'higher', lambda v: f"{v:d}",
                f"Points from each one's top projection, {n} gameweek{plural}."),
    ], className='tile-grid')

    x = [f"GW{g['gw']}" for g in per]
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Model', x=x, y=[g['rmse_model'] for g in per], marker_color=COLORS['primary'],
                         text=[f"{g['rmse_model']:.2f}" for g in per], textposition='outside',
                         hovertemplate='%{x}<br>Model: %{y:.2f} pts<extra></extra>'))
    fig.add_trace(go.Bar(name='FPL xP', x=x, y=[g['rmse_fpl'] for g in per], marker_color=MUTED_BAR,
                         text=[f"{g['rmse_fpl']:.2f}" for g in per], textposition='outside',
                         hovertemplate='%{x}<br>FPL xP: %{y:.2f} pts<extra></extra>'))
    top = max(max(g['rmse_model'], g['rmse_fpl']) for g in per)
    fig.update_layout(template='plotly_white', barmode='group', height=280, bargap=0.35,
                      font=dict(family=FONT_FAMILY), yaxis=dict(title='Typical error (pts)', range=[0, top * 1.25]),
                      legend=dict(orientation='h', y=1.14, x=0.5, xanchor='center'),
                      margin=dict(t=40, b=30, l=50, r=10))
    chart = html.Div([
        html.Div([html.Div([html.H3("Typical error by gameweek"),
                            html.P("How far off each one was, week by week. Lower is better.")])],
                 className='lab-card-head'),
        dcc.Graph(figure=fig, config={'displayModeBar': False}),
    ], style=CARD_STYLE)

    rows = [{'gw': f"GW{g['gw']}" + ('' if g.get('final', True) else ' (provisional)'),
             'err_m': g['rmse_model'], 'err_f': g['rmse_fpl'],
             'top_m': g['top10_model'], 'top_f': g['top10_fpl'],
             'cap_m': f"{g['cap_model']} ({g['cap_model_pts']})",
             'cap_f': f"{g['cap_fpl']} ({g['cap_fpl_pts']})",
             'win': {'model': 'Model', 'fpl': 'FPL', 'tie': 'Level'}[g['winner']]} for g in reversed(per)]
    gw_table = html.Div([
        html.Div([html.Div([html.H3("Every gameweek"),
                            html.P("Typical error, the average points of each one's top 10, and its "
                                   "number-one pick.")])], className='lab-card-head'),
        _table(
            data=rows,
            columns=[{'name': 'GW', 'id': 'gw'},
                     {'name': 'Error: Model', 'id': 'err_m', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                     {'name': 'Error: FPL', 'id': 'err_f', 'type': 'numeric', 'format': {'specifier': '.2f'}},
                     {'name': 'Top 10: Model', 'id': 'top_m', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                     {'name': 'Top 10: FPL', 'id': 'top_f', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                     {'name': 'No.1 pick: Model', 'id': 'cap_m'}, {'name': 'No.1 pick: FPL', 'id': 'cap_f'},
                     {'name': 'More accurate', 'id': 'win'}],
            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
            style_data_conditional=[
                {'if': {'filter_query': '{win} = "Model"', 'column_id': 'win'},
                 'backgroundColor': '#e6fff2', 'color': COLORS['success_text'], 'fontWeight': '700'},
                {'if': {'filter_query': '{win} = "FPL"', 'column_id': 'win'},
                 'backgroundColor': '#e6f6f8', 'color': COLORS['info_text'], 'fontWeight': '700'},
            ]),
        html.Details([
            html.Summary("How this is measured"),
            html.P("Every player with both projections counts, using the last numbers saved before the "
                   "deadline and the points FPL awarded. Typical error is the root-mean-square miss: the usual "
                   "size of the gap between projection and score, with big misses weighing more. A haul nobody "
                   "could see coming still counts, for both sides alike. Results marked provisional are "
                   "re-checked once FPL confirms the gameweek's bonus points."),
        ], className='lab-how'),
    ], style=CARD_STYLE)

    hauls = _lab_hauls_card(b, per)

    gws = [g['gw'] for g in per]
    value = chosen if chosen in gws else gws[-1]
    options = [{'label': f"Gameweek {g}", 'value': g} for g in reversed(gws)]
    return html.Div([verdict, tiles, hauls, chart, gw_table]), options, value, {'display': 'block'}


def _lab_hauls_card(b, per):
    """'Catching hauls': 10+ point scores among each side's top 20 picks."""
    if 'hauls' not in b:
        return None
    n = b['gws']
    m, f, total, chance = b['hauls_model'], b['hauls_fpl'], b['hauls'], b['hauls_chance']
    def big(label, val, win):
        return html.Div([html.Div(label, className='vs-who'), html.Div(str(val), className='vs-num')],
                        className='vs-side win' if win else 'vs-side')
    head = html.Div([
        big('Model', m, m > f), big('FPL xP', f, f > m),
        html.Div([html.Div('By chance', className='vs-who'), html.Div(f"{chance:.1f}", className='vs-num')],
                 className='vs-side'),
    ], className='vs-row haul-row')
    rows = []
    for g in reversed(per):
        if 'hauls' not in g:
            continue
        rows.append(html.Tr([
            html.Td(f"GW{g['gw']}", className='num'),
            html.Td(str(g['hauls']), className='num'),
            html.Td([html.B(str(g['hauls_model'])),
                     html.Div(', '.join(g['haul_names_model']), className='haul-names') if g['haul_names_model'] else None],
                    className='win' if g['hauls_model'] > g['hauls_fpl'] else ''),
            html.Td([html.B(str(g['hauls_fpl'])),
                     html.Div(', '.join(g['haul_names_fpl']), className='haul-names') if g['haul_names_fpl'] else None],
                    className='win' if g['hauls_fpl'] > g['hauls_model'] else ''),
        ]))
    return html.Div([
        html.Div([html.Div([html.H3("Catching hauls"),
                            html.P(f"Of the {total} scores of {HAUL_PTS}+ points in {n} gameweek{'s' if n != 1 else ''}, "
                                   f"how many were among each one's top {HAUL_TOP_N} picks before the deadline. "
                                   f"'By chance' is what {HAUL_TOP_N} players picked at random would have caught.")])],
                 className='lab-card-head'),
        head,
        html.Div(html.Table([html.Thead(html.Tr([html.Th('GW'), html.Th(f'Hauls ({HAUL_PTS}+)'),
                                                 html.Th(f'Model top {HAUL_TOP_N}'), html.Th(f'FPL top {HAUL_TOP_N}')])),
                             html.Tbody(rows)], className='tp-weeks haul-table'), className='chart-scroll'),
    ], style=CARD_STYLE)


@callback(
    [Output('lab-gw-table', 'data'), Output('lab-gw-summary', 'children')],
    [Input('lab-gw', 'value'), Input('lab-played', 'value'), Input('lab-search', 'value')],
    prevent_initial_call=True
)
def render_lab_gw_table(gw, played, search):
    """Player-by-player for one scored gameweek."""
    if gw is None:
        raise PreventUpdate
    gw = int(gw)
    log = (DATA.get('pred_logs') or {}).get(gw) or {}
    res = ((DATA.get('gw_actuals') or {}).get(gw) or {}).get('points') or {}
    df = DATA.get('df')
    info = ({int(r.id): (r.web_name, r.team_name, r.position) for r in
             df[['id', 'web_name', 'team_name', 'position']].itertuples(index=False)}
            if df is not None and not df.empty else {})
    q = (search or '').strip().lower()
    rows = []
    for pid, (p, f) in (log.get('rows') or {}).items():
        if pid not in res or p is None or f is None:
            continue
        pts, mins = res[pid]
        if played and not mins:
            continue
        name, team, pos = info.get(int(pid), (f"#{pid}", '', ''))
        if q and q not in str(name).lower():
            continue
        dm, dfp = abs(p - pts), abs(f - pts)
        rows.append({'name': name, 'team': team, 'pos': pos, 'proj': round(float(p), 1),
                     'ep': round(float(f), 1), 'pts': int(pts),
                     'closer': 'Model' if dm < dfp else ('FPL' if dfp < dm else 'Level')})
    g = next((x for x in (DATA.get('model_scoreboard') or {}).get('per_gw') or [] if x['gw'] == gw), None)
    summary = (f"Gameweek {gw}: typical error {g['rmse_model']:.2f} for the model and {g['rmse_fpl']:.2f} for "
               f"FPL across {g['n']:,} players. The model was closer for {g['closer_model']:.0f}% of them, "
               f"FPL for {g['closer_fpl']:.0f}%." if g else "")
    return rows, summary


# --- THIS WEEK: one set of instructions, and a record of how they do ---
CHIP_LABELS = {'bboost': 'Bench Boost', '3xc': 'Triple Captain', 'freehit': 'Free Hit', 'wildcard': 'Wildcard'}


def week_chip(team_id):
    """{'chip' (played this week, or None), 'why', 'squad', 'xi'} from the
    Chip planner's own picks; squad/xi only for a Wildcard or Free Hit."""
    got = analyse_chip_windows(1, team_id, 10, None, plans_only=True)
    if not isinstance(got, dict) or not got['plans']:
        return {'chip': None, 'why': "No chip advice available.", 'squad': None, 'xi': None}
    p, first = got['plans'][0], got['first']
    st = p['st']
    best = {'bboost': p['bb'][0], '3xc': p['tc'][0], 'freehit': p['fh'][0] if p['fh_worth'] else None,
            'wildcard': p.get('wc_pick')}
    held = [k for k in best if k in st and not st[k]['used'] and st[k]['gws']]
    out = {'chip': None, 'why': '', 'squad': None, 'xi': None}
    later = []
    for k in held:
        r = best[k]
        # Before a big double is scheduled, the chips it suits wait for it
        if k == '3xc' and p['await_double']:
            r = None
        by = f" Use it by GW{st[k]['hi']}." if st[k]['hi'] < 38 else ''
        if r and r['gw'] == first:
            out['chip'] = k
            out['why'] = {
                'bboost': lambda: f"Your bench projects {r['bb_value']:.1f} points, its best week in range.",
                '3xc': lambda: f"{r['tc_name']} projects {r['tc_pts']:.1f}, his best week in range.",
                'freehit': lambda: f"Worth about {r['fh_excess']:.1f} points more than in a normal week.",
                'wildcard': lambda: f"Gains about {r['gain']:.1f} points over GW{r['gws'][0]}–{r['gws'][-1]}.",
            }[k]() + by
            if k == 'wildcard':
                out['squad'] = [int(i) for i in r['squad']]
            elif k == 'freehit':
                out['xi'] = [int(d['id']) for d in r['fh_detail']]
        elif r:
            later.append(f"{CHIP_LABELS[k]}: GW{r['gw']} looks best.{by}")
        elif p['await_double'] and k != 'freehit':
            later.append(f"{CHIP_LABELS[k]}: hold for a big double gameweek.")
    if not out['chip']:
        out['why'] = " ".join(later) or ("Nothing worth playing yet." if held else "None left in this set.")
    return out


def week_lineup(ids, pts, info, rivals=None, xi=None):
    """{'xi', 'bench' (keeper first, then auto-sub order), 'cap', 'vice'}."""
    ids = [int(i) for i in ids if int(i) in info.index]
    players = [{'id': i, 'position': info.at[i, 'position'], 'proj': float(pts.get(i, 0.0))} for i in ids]
    if xi is None:
        xi = [q['id'] for q in pick_best_xi(players)[0]]
    dfa = DATA.get('df_active', pd.DataFrame())
    sec = dict(zip(dfa['id'], pd.to_numeric(dfa.get('start_rate'), errors='coerce'))) if len(dfa) else {}
    likely = lambda i: 1.0 if pd.isna(sec.get(i, np.nan)) else max(float(sec[i]) / 100, 0.3)
    bench = sorted([q for q in players if q['id'] not in xi],
                   key=lambda q: (q['position'] != 'GKP', -q['proj'] * likely(q['id'])))
    cap, vice = choose_captain(xi, pts, rivals)
    return {'xi': [int(i) for i in xi], 'bench': [q['id'] for q in bench], 'cap': cap, 'vice': vice}


def _without_pending(fn):
    """fn() as if no hidden transfers had been added."""
    keep = getattr(_PENDING_TLS, 'value', None)
    _PENDING_TLS.value = None
    try:
        return fn()
    finally:
        _PENDING_TLS.value = keep


def _swap(ids, moves):
    ids = [int(i) for i in ids]
    for o, i in moves:
        if int(o) in ids and int(i) not in ids:
            ids[ids.index(int(o))] = int(i)
    return ids


def advice_entry(data, team_id, q, chip, prev=None):
    """What gets saved for the week: the advised team, and the same squad left
    alone, each with lineup and captain. Once transfers you've made are added,
    the advice given before them stands (only its lineup and chip update)."""
    gw, pts, info = q['gws'][0], q['proj'][q['gws'][0]].to_dict(), q['info']
    base = _without_pending(lambda: _load_entry_squad(team_id, data))
    base = q['squad'] if isinstance(base, str) else base[0]
    done = [[int(o), int(i)] for o, i in (_pending_for(team_id) or {}).get('moves') or []]
    now = q['plan']['weeks'][0]
    if done and prev:
        moves, hits = prev['moves'], prev['hits']
    else:
        moves = done + [[int(o), int(i)] for o, i in q['pairs'](now)]
        hits = max(len(moves) - q['ft']['start'], 0)
    if chip['squad'] or chip['xi']:
        moves, hits = [], 0
    squad = chip['squad'] or _swap(base, moves)
    app = week_lineup(chip['xi'] or squad, pts, info, q['rivals'], xi=chip['xi'])
    # Bench Boost and Triple Captain apply to both, so the comparison is about transfers and lineup
    return {'gw': gw, 'at': datetime.utcnow().isoformat(timespec='seconds'), 'moves': moves, 'hits': hits,
            'chip': chip['chip'], 'app': app, 'hold': week_lineup(base, pts, info)}


def lineup_points(line, pts, positions, chip=None):
    """Points a lineup scored, with FPL's auto-subs and vice-captain rule.
    pts: {player id: (points, minutes)}."""
    get = lambda i: pts.get(int(i), (0, 0))
    field, bench = list(line['xi']), list(line['bench'])
    if chip == 'bboost':
        field += bench
    else:
        pos = lambda i: positions.get(int(i))
        for b in bench:
            if get(b)[1] <= 0:
                continue
            for k, out in enumerate(field):
                if get(out)[1] > 0 or (pos(b) == 'GKP') != (pos(out) == 'GKP'):
                    continue
                n = Counter(pos(i) for i in field[:k] + [b] + field[k + 1:])
                if n['DEF'] >= 3 and n['MID'] >= 2 and n['FWD'] >= 1:
                    field[k] = b
                    break
    cap = line['cap'] if get(line['cap'])[1] > 0 else line['vice'] if line.get('vice') else line['cap']
    return sum(get(i)[0] for i in field) + (2 if chip == '3xc' else 1) * get(cap)[0]


# --- where the advice is kept: the browser, and the GitHub log when it's on
def _advice_path(team_id):
    return f"advice/{int(team_id)}.json"


def load_advice(team_id, store):
    """{gw: entry} from the browser and the GitHub log, the later copy of each
    gameweek winning."""
    tid = str(int(team_id))
    logs = [(store or {}).get(tid) or {}]
    if model_log_enabled():
        cache = DATA.setdefault('advice_logs', {})
        if tid not in cache:
            try:
                cache[tid] = _gh_get_json(_advice_path(team_id)) or {}
            except Exception as e:
                print(f"  Advice log unavailable ({type(e).__name__}: {e})")
        logs.append(cache.get(tid) or {})
    out = {}
    for log in logs:
        for gw, e in log.items():
            if int(gw) not in out or (e.get('at') or '') > (out[int(gw)].get('at') or ''):
                out[int(gw)] = e
    return out


def save_advice(team_id, log):
    """Keep the log on GitHub too, so it survives a cleared browser. Runs in
    the background; the browser copy stands if it fails."""
    if not model_log_enabled():
        return
    data = {str(g): e for g, e in log.items()}
    DATA.setdefault('advice_logs', {})[str(int(team_id))] = data

    def run():
        try:
            _gh_put_json(_advice_path(team_id), data, f"Advice for GW{max(log)}")
        except Exception as e:
            print(f"  Advice log save failed (kept in the browser): {e}")
    threading.Thread(target=run, daemon=True).start()


def _gw_points(gw, events):
    """{player id: (points, minutes)} for a finished gameweek, or None."""
    ev = events.get(gw) or {}
    got = (DATA.get('gw_actuals') or {}).get(gw) or DATA.setdefault('advice_points', {}).get(gw)
    if got and got.get('final'):
        return {int(k): v for k, v in got['points'].items()}
    if not (ev.get('finished') or (_deadline_passed(ev) and _gw_matches_over(gw))):
        return None
    try:
        pts = fetch_gw_actuals(gw)
    except Exception as e:
        print(f"  GW{gw} points unavailable ({e})")
        return None
    DATA.setdefault('advice_points', {})[gw] = {'points': pts, 'final': bool(ev.get('finished') and ev.get('data_checked'))}
    return pts


def advice_record(team_id, store):
    """How the instructions have done: week by week against what you scored and
    against making no transfers, and what each suggested transfer has gained."""
    log = load_advice(team_id, store)
    if not log:
        return None
    data = get_data()
    df = data.get('df', pd.DataFrame())
    positions, names = dict(zip(df['id'].astype(int), df['position'])), dict(zip(df['id'].astype(int), df['web_name']))
    events = {e.get('id'): e for e in (data.get('bootstrap_data') or {}).get('events') or []}
    hist = {int(r['event']): r for r in (fetch_entry_history(int(team_id)) or {}).get('current') or []}
    pts = {}
    for g in range(min(log), int(data.get('next_gw_num') or 39)):
        got = _gw_points(g, events)
        if got:
            pts[g] = got
    rows, tot = [], [0, 0, 0]
    for g in sorted(log):
        if g not in pts or g not in hist:
            continue
        e = log[g]
        app = lineup_points(e['app'], pts[g], positions, e.get('chip')) - HIT_COST * e.get('hits', 0)
        hold = lineup_points(e['hold'], pts[g], positions, e.get('chip') if e.get('chip') in ('bboost', '3xc') else None)
        you = int(hist[g].get('points') or 0) - int(hist[g].get('event_transfers_cost') or 0)
        rows.append((g, app, you, hold))
        tot = [a + b for a, b in zip(tot, (app, you, hold))]
    title = html.H3("Is it working?", className='card-h')
    if not rows:
        return html.Div([title, html.P(f"GW{max(log)}'s instructions are saved. The first result shows here once that "
                                       "gameweek finishes.", className='card-p', style={'margin': 0})], style=CARD_STYLE)
    n = len(rows)
    d_you, d_hold = tot[0] - tot[1], tot[0] - tot[2]
    say = lambda d, more, less, level: f"{abs(d)} point{'s' if abs(d) != 1 else ''} {more if d > 0 else less}" if d else level
    line = (f"Over {n} gameweek{'s' if n != 1 else ''}, following it exactly would have scored "
            f"{say(d_you, 'more', 'fewer', 'the same')} than you did, and {say(d_hold, 'more', 'fewer', 'the same')} "
            "than making no transfers.").replace("the same than", "the same as")
    moves = []
    for g in sorted(log):
        for o, i in log[g].get('moves') or []:
            wk = [w for w in range(g, g + 5) if w in pts]
            if wk:
                d = sum(pts[w].get(i, (0, 0))[0] - pts[w].get(o, (0, 0))[0] for w in wk)
                moves.append(html.Div([html.Span(f"GW{g}", className='gw'),
                                       html.Div([names.get(o, o), " → ", html.B(names.get(i, i))], className='w'),
                                       html.Span(f"{d:+d} in {len(wk)} week{'s' if len(wk) != 1 else ''}", className='pt')],
                                      className='tpn-row'))
    return html.Div([
        title, html.P(line, className='card-p'),
        html.P("Too few weeks to judge yet: one captain can swing it.", className='tpn-sub') if n < 5 else None,
        html.Table([html.Thead(html.Tr([html.Th(h) for h in ("Gameweek", "The app", "You", "No transfers")])),
                    html.Tbody([html.Tr([html.Td(f"GW{g}"), *[html.Td(str(v)) for v in vals]]) for g, *vals in rows] +
                               [html.Tr([html.Td("Total"), *[html.Td(str(v)) for v in tot]], className='sum')])],
                   className='wk-rec'),
        html.Div([html.H4("Transfers it suggested"),
                  html.P("Points gained by the player bought over the one sold, for up to five weeks.", className='tpn-sub'),
                  html.Div(moves, style={'marginTop': '8px'})], className='tpn-later') if moves else None,
        html.Details([html.Summary("How this is worked out"),
                      html.P("The app's score is the team, captain, chip and hits from the last time you got your "
                             "instructions before the deadline, with auto-subs. Each week starts from your real team, so "
                             "the weeks stand alone. \"No transfers\" is last week's squad with the app's lineup and captain.")],
                     className='lab-how'),
    ], style=CARD_STYLE)


_WEEK_CACHE = {}                 # {key: (time, team, (plan, chip, line-up))}
_WEEK_JOBS = {}                  # {key: start time} being worked out in the background for Home
_WEEK_LOCK = threading.Lock()
WEEK_CACHE_SECS = 1800


def _week_key(team_id, settings):
    return json.dumps([int(team_id), list(settings), _pending_for(team_id), DATA.get('next_gw_num'),
                       DATA.get('last_refresh'), bool(DATA.get('heavy_loaded'))], default=str)


def week_decisions(data, team_id, settings):
    """(plan, chip, line-up) for the coming gameweek, or an error string. This
    Week and Home both show this, so they can't disagree."""
    q = solve_plan(data, team_id, *settings)
    if isinstance(q, str):
        return q
    chip = week_chip(int(team_id))
    pts = q['proj'][q['gws'][0]].to_dict()
    line = week_lineup(chip['xi'] or chip['squad'] or q['plan']['weeks'][0]['squad'], pts, q['info'], q['rivals'],
                       xi=chip['xi'])
    return q, chip, line


def _save_week(key, team_id, got):
    with _WEEK_LOCK:
        _WEEK_CACHE[key] = (time.time(), int(team_id), got)
        for k in sorted(_WEEK_CACHE, key=lambda k: _WEEK_CACHE[k][0])[:-3]:      # keep the last three
            del _WEEK_CACHE[k]


_LEAGUE_CACHE = {}               # {key: (time, answer)} for Home's league table
LEAGUE_CACHE_SECS = 600


def _league_cached(key, fetch):
    """fetch(), remembered for ten minutes or until the data refreshes. A
    failure isn't remembered, so the next look tries again."""
    key = (*key, str(DATA.get('last_refresh')))
    with _WEEK_LOCK:
        hit = _LEAGUE_CACHE.get(key)
    if hit and time.time() - hit[0] < LEAGUE_CACHE_SECS:
        return hit[1]
    got = fetch()
    if got:
        with _WEEK_LOCK:
            _LEAGUE_CACHE[key] = (time.time(), got)
            for k in sorted(_LEAGUE_CACHE, key=lambda k: _LEAGUE_CACHE[k][0])[:-20]:
                del _LEAGUE_CACHE[k]
    return got


def my_leagues(team_id):
    """[{'id', 'name', 'rank'}] for the classic leagues this manager joined,
    leaving out the ones FPL adds everybody to (Overall, country, club...)."""
    got = ((my_entry(team_id) or {}).get('leagues') or {}).get('classic') or []
    return [{'id': int(g['id']), 'name': g.get('name') or f"League {g['id']}", 'rank': g.get('entry_rank')}
            for g in got if g.get('league_type') != 's']


def my_entry(team_id):
    return _league_cached(('entry', int(team_id)), lambda: fetch_team_entry(int(team_id)))


def my_players(team_id):
    """The ids of the players you'll have next gameweek, transfers you've
    added included (inside a with_pending callback), or an empty set."""
    cur = (DATA.get('current_gw') or {}).get('id')
    if not team_id or not cur:
        return set()
    got = _league_cached(('squad', int(team_id), json.dumps(_pending_for(team_id), default=str)),
                         lambda: (fetch_team_picks(int(team_id), cur, planning=True) or {}).get('picks'))
    return {int(p['element']) for p in got or []}


def my_place(league_id, team_id):
    """league_position for one of your leagues, remembered."""
    rank = next((g.get('rank') for g in my_leagues(team_id) or [] if g['id'] == int(league_id)), None)
    return _league_cached(('table', int(league_id), int(team_id)),
                          lambda: league_position(get_data(), league_id, team_id, rank))


def league_position(data, league_id, team_id, rank=None):
    """Where you stand in a mini-league: {'name', 'me', 'above' [nearest
    first], 'below' [nearest first], 'rows', 'left'}, or None. rank: your
    place in it, to find you beyond the first page of a big league."""
    rank = int(rank or 1)
    pages = sorted({1} | {(r - 1) // 50 + 1 for r in (max(rank - 2, 1), rank, rank + 2)})
    name, found = None, {}
    for n in pages:
        got, entries = fetch_league_standings(int(league_id), max_entries=50, page=n)
        name = name or got
        found.update({int(e['entry']): e for e in entries or []})
    entries = sorted(found.values(), key=lambda e: -(e.get('total') or 0))
    k = next((i for i, e in enumerate(entries) if int(e['entry']) == int(team_id)), None)
    if k is None:
        return None
    me = entries[k]
    keep = sorted({0, *range(max(k - 2, 0), min(k + 3, len(entries)))})
    rows = [{**entries[i], 'gap': (entries[i].get('total') or 0) - (me.get('total') or 0), 'you': i == k,
             'place': entries[i].get('rank')
             or 1 + sum((e.get('total') or 0) > (entries[i].get('total') or 0) for e in entries)} for i in keep]
    return {'name': name, 'rows': rows, 'me': next(r for r in rows if r['you']),
            'above': [r for r in reversed(rows) if r['gap'] > 0], 'below': [r for r in rows if r['gap'] < 0],
            'left': max(38 - int((data.get('current_gw') or {}).get('id') or 38), 0)}


def start_week_job(key, team_id, settings):
    """Work the week out in the background, so opening Home never holds up
    the rest of the app."""
    with _WEEK_LOCK:
        if time.time() - _WEEK_JOBS.get(key, 0) < 180:
            return
        _WEEK_JOBS[key] = time.time()
    pending = getattr(_PENDING_TLS, 'value', None)

    def run():
        _PENDING_TLS.value = pending
        try:
            data = get_data()
            try:
                got = week_decisions(data, team_id, settings)
            except Exception as e:
                print(f"  Home: this week's plan is unavailable (non-fatal): {e}")
                got = "This week's plan couldn't be worked out. Home tries again in a couple of minutes."
            _save_week(key, team_id, got)
        finally:
            _PENDING_TLS.value = None
            with _WEEK_LOCK:
                _WEEK_JOBS.pop(key, None)
    threading.Thread(target=run, daemon=True).start()


def week_sheet(team_id, settings, store):
    """(the page, the entry to save or None)."""
    say = lambda t: (html.Div(html.P(t, style={'margin': 0, 'fontWeight': '600'}), style=CARD_STYLE), None)
    if not team_id:
        return say("Enter your team ID.")
    data = get_data()
    nxt = data.get('next_gw') or {}
    if _deadline_passed(nxt):
        return say(f"The GW{nxt.get('id')} deadline has passed. New instructions are ready once FPL opens the next "
                   "gameweek, usually within the hour.")
    try:
        key = _week_key(team_id, settings)
        with _WEEK_LOCK:
            hit = _WEEK_CACHE.get(key)
        if hit and not isinstance(hit[2], str) and time.time() - hit[0] < WEEK_CACHE_SECS:
            got = hit[2]                         # Home has already worked it out
        else:
            got = week_decisions(data, team_id, settings)
            if isinstance(got, str):
                return say(got)
            _save_week(key, team_id, got)
        q, chip, line = got
        prev = load_advice(team_id, store).get(q['gws'][0])
        entry = advice_entry(data, team_id, q, chip, prev)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return say(f"Couldn't work out this week's instructions: {e}")

    gw, now, info, rivals = q['gws'][0], q['plan']['weeks'][0], q['info'], q['rivals']
    pts, name = q['proj'][gw].to_dict(), info['web_name'].to_dict()
    span = f"GW{q['gws'][0]}–{q['gws'][-1]}" if len(q['gws']) > 1 else f"GW{gw}"
    items = []

    def item(k, t, *body):
        items.append(html.Div([html.Div(str(len(items) + 1), className='n'),
                               html.Div([html.Div(k, className='k'), html.Div(t, className='t'), *body], className='b')],
                              className='wk-item'))

    # Transfer
    done = [(int(o), int(i)) for o, i in (_pending_for(team_id) or {}).get('moves') or []]
    done_p = [html.P("Already made: " + ", ".join(f"{name.get(o, _pname(o))} → {name.get(i, _pname(i))}"
                                                 for o, i in done) + ".")] if done else []
    if chip['squad'] or chip['xi']:
        item("Transfer", f"None: play your {CHIP_LABELS[chip['chip']]}",
             html.P("The team below is the one it builds. Prices and positions are on the Chip planner."), *done_p)
    elif now['in']:
        pairs = q['pairs'](now)
        item("Transfer", [html.Div(f"Sell {name[o]}, buy {name[i]}") for o, i in pairs],
             *[html.P(f"{name[i]} projects {q['proj'].loc[i].sum():.1f} points over {span}, against "
                      f"{q['proj'].loc[o].sum():.1f} for {name[o]}.") for o, i in pairs],
             html.P(f"Costs {HIT_COST * now['hits']} points, and still worth it." if now['hits'] else
                    f"Uses {len(now['in'])} of your {now['ft_before']} free transfer{'s' if now['ft_before'] != 1 else ''}."),
             *done_p,
             html.Div([html.Button("I've made this transfer" if len(pairs) == 1 else f"I've bought {name[i]}",
                                   id={'type': 'tp-apply', 'out': int(o), 'in': int(i), 'at': 'dd'}, n_clicks=0,
                                   className='tp-cmp') for o, i in pairs], className='btns',
                      style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '8px'}))
    else:
        title, why = no_transfer_reason(now, q['max_hits'])
        item("Transfer", title, html.P(why), *done_p)

    # Captain
    cap, vice = line['cap'], line['vice']
    why = f"{name[cap]} projects {pts.get(cap, 0):.1f} points."
    best = max(line['xi'], key=lambda i: pts.get(i, 0))
    if best != cap:
        why += (f" {name[best]} projects {pts[best]:.1f}, but it's close, and " +
                ("the managers above you are likely to captain him." if rivals['posture'] == 'chase' else
                 f"your chasers are likely to captain {name[cap]}."))
    elif rivals:
        n = len(rivals['snaps'])
        k = sum(_likely_captain(sn, pts) == cap for sn in rivals['snaps'].values())
        who = "managers above you" if rivals['posture'] == 'chase' else "closest chasers"
        if n == 1:
            why += f" {rivals['targets'][0]['name']} {'is' if k else 'is not'} likely to captain him too."
        else:
            some = f"None of the {n} {who} is" if not k else f"All {n} {who} are" if k == n else \
                f"{k} of the {n} {who} {'is' if k == 1 else 'are'}"
            why += f" {some} likely to captain him too."
    item("Captain", f"{name[cap]}" + (", triple captain" if chip['chip'] == '3xc' else ''),
         html.P(why), html.P(f"Vice-captain {name.get(vice, '-')}."))
    # Chip
    item("Chip", f"Play your {CHIP_LABELS[chip['chip']]}" if chip['chip'] else "Don't play one", html.P(chip['why']))
    # Team
    rows = []
    for ps in ('GKP', 'DEF', 'MID', 'FWD'):
        ids = sorted([i for i in line['xi'] if info.at[i, 'position'] == ps], key=lambda i: -pts.get(i, 0))
        rows.append(html.Div([html.Span(ps, className='pos'), html.Div(", ".join(name[i] for i in ids))], className='tpn-line'))
    total = sum(pts.get(i, 0) for i in line['xi']) + pts.get(cap, 0) * (2 if chip['chip'] == '3xc' else 1) + (
        sum(pts.get(i, 0) for i in line['bench']) if chip['chip'] == 'bboost' else 0)
    item("Starting XI", f"{total:.0f} points projected", *rows,
         html.P([html.B("Bench, in order: "), ", ".join(name[i] for i in line['bench'])]) if line['bench'] else None)
    # Fitness
    bad = flagged_players(line['xi'] + line['bench'])
    item("Before the deadline", "Check the team news",
         *[html.P([html.B(n), f": {news}"]) for _, n, news, _ in bad],
         html.P(("Nobody else in your squad is flagged." if len(bad) else "Nobody in your squad is flagged.") +
                " If that changes, get your instructions again."))
    aim = None
    if rivals:
        t = rivals['targets']
        aim = f"{rivals['league']}: " + ", ".join(
            f"{x['name']} {abs(x['gap']):.0f} {'ahead' if x['gap'] > 0 else 'behind'}" for x in t) + "."
    elif settings[4]:
        aim = "Your team isn't in the top of that league's table, or it couldn't be loaded, so this goes for most points."
    page = html.Div([
        html.Div([html.H3(f"Gameweek {gw}"), html.Div(f"Deadline {_uk_when(nxt.get('deadline_time')) or 'to be confirmed'}",
                                                       className='tpn-sub')], className='wk-head'),
        html.P(aim, className='tpn-sub', style={'margin': '0 0 14px'}) if aim else None,
        *items], style=CARD_STYLE)
    log = load_advice(team_id, store)
    log[gw] = entry
    save_advice(team_id, log)
    return page, entry


def _pname(pid):
    df = DATA.get('df')
    hit = df[df['id'] == pid] if df is not None else []
    return hit.iloc[0]['web_name'] if len(hit) else str(pid)


# --- PRICE ALERTS (squad-aware) ---
def check_price_alerts(n_clicks, team_id):
    if not team_id:
        return html.P("Enter your team ID.", style={'color': COLORS['text_light'], 'marginTop': '10px'})
    data = get_data()
    cur = data.get('current_gw')
    if not cur:
        return html.P("Squads load after the GW1 deadline.",
                      style={'color': COLORS['text_light'], 'marginTop': '10px'})
    picks_data = fetch_team_picks(int(team_id), cur['id'], planning=True)
    if not picks_data or 'picks' not in picks_data:
        return html.P("Could not load that squad — check the team ID.",
                      style={'color': COLORS['danger_text'], 'marginTop': '10px'})
    squad_ids = {pk['element'] for pk in picks_data['picks']}
    dfa = data.get('df_active', pd.DataFrame())
    if dfa.empty or 'price_change_likelihood' not in dfa.columns:
        return html.P("Price data still loading.", style={'color': COLORS['text_light']})

    mine = dfa[dfa['id'].isin(squad_ids)]
    fall_risk = mine[mine['price_change_likelihood'] <= -40].sort_values('price_change_likelihood')
    # Buy-before-rise: strong projections you DON'T own, near a rise
    others = dfa[~dfa['id'].isin(squad_ids)]
    rise_soon = others[(others['price_change_likelihood'] >= 40)]
    rise_soon = rise_soon.nlargest(8, 'proj_pts_5')

    def _mini_table(frame, extra_col, extra_name):
        cols = ['web_name', 'team_name', 'position', 'price', extra_col, 'proj_pts_5', 'own_delta_dl']
        return _table(
            data=prepare_table_data(frame, cols),
            columns=[
                {'name': 'Player', 'id': 'web_name'}, {'name': 'Team', 'id': 'team_name'},
                {'name': 'Pos', 'id': 'position'},
                {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                {'name': extra_name, 'id': extra_col, 'type': 'numeric', 'format': {'specifier': '.0f'}},
                {'name': 'Next 5 proj', 'id': 'proj_pts_5', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                {'name': 'Own \u0394', 'id': 'own_delta_dl', 'type': 'numeric', 'format': {'specifier': '+.1f'}},
            ],
            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
        )

    blocks = []
    if len(fall_risk) > 0:
        blocks.append(html.H4(f"\u26a0 Fall risk in YOUR squad ({len(fall_risk)})",
                              style={'color': COLORS['danger_text'], 'margin': '16px 0 8px 0'}))
        blocks.append(_mini_table(fall_risk, 'price_change_likelihood', 'Fall Risk'))
    else:
        blocks.append(html.P("\u2713 No imminent fall risk in your squad.",
                             style={'color': COLORS['success_text'], 'fontWeight': '600', 'marginTop': '12px'}))
    if len(rise_soon) > 0:
        blocks.append(html.H4("Rising soon (you don't own — buy before the price does)",
                              style={'color': COLORS['success_text'], 'margin': '16px 0 8px 0'}))
        blocks.append(_mini_table(rise_soon, 'price_change_likelihood', 'Rise Score'))
    return html.Div(blocks)


# --- SQUAD BUILDER chip-target options ---
@callback(
    Output('sq-chip-gw', 'options'),
    Input('visit-squad-builder', 'data'),
    prevent_initial_call=True
)
def populate_chip_gw_options(page):
    _need_visit(page)
    data = get_data()
    anchor_gw = data.get('fixture_anchor_gw')
    if anchor_gw is None:
        cur = data.get('current_gw')
        anchor_gw = cur['id'] if cur else 0
    gws = [g for g in range(anchor_gw + 1, anchor_gw + 11) if g <= 38]
    # Flag likely DGWs from fixture counts so the dropdown self-documents
    fixtures_data = data.get('fixtures_data', [])
    counts = {}
    for f in fixtures_data:
        g = f.get('event')
        if g in gws:
            counts[g] = counts.get(g, 0) + 1
    opts = []
    for g in gws:
        n_fix = counts.get(g, 0)
        tag = ' (DGW!)' if n_fix > 10 else (' (blanks)' if 0 < n_fix < 10 else '')
        opts.append({'label': f'GW{g}{tag}', 'value': g})
    return opts


# --- SQUAD BUILDER ---
@callback(
    Output('sq-results', 'children'),
    Input('sq-build-btn', 'n_clicks'),
    [State('sq-budget', 'value'),
     State('sq-objective', 'value'),
     State('sq-must-include', 'value'),
     State('sq-must-exclude', 'value'),
     State('sq-chip-gw', 'value')],
    prevent_initial_call=True
)
def build_squad(n_clicks, budget, objective, must_include, must_exclude, chip_gw):
    import traceback
    try:
        # Budget comes from a free-typed number box: treat blank/invalid as
        # £100.0m, clamp to 75-110 and round to one decimal place.
        try:
            budget = round(min(max(float(budget), 75.0), 110.0), 1)
        except (TypeError, ValueError):
            budget = 100.0
        data = get_data()
        df_now = data['df_active'].copy()

        # Chip-target emphasis: add each player's projection in the target
        # GW to the objective, so the wildcard draft is pulled toward squads
        # that peak (bench included) exactly when you plan to Bench Boost.
        if chip_gw and all(c in df_now.columns for c in NB_PARTS):
            try:
                lookup = build_gw_fixture_lookup(
                    data.get('fixtures_data', []), data.get('teams_df', pd.DataFrame()),
                    [int(chip_gw)], xg_ledger=data.get('xg_ledger'),
                    odds_lambdas=data.get('odds_lambdas'),
                    ratings=data.get('team_ratings')).get(int(chip_gw), {})
                df_now['chip_gw_proj'] = project_pool_for_gw(
                    df_now, lookup,
                    avail_col_for_week(int(chip_gw) - int(data.get('next_gw_num') or chip_gw) + 1)).values
                base_obj = objective if objective in df_now.columns else 'ppg'
                df_now['chip_weighted'] = (
                    pd.to_numeric(df_now[base_obj], errors='coerce').fillna(0) +
                    df_now['chip_gw_proj'])
                objective = 'chip_weighted'
            except Exception as _e:
                print(f"  Chip emphasis failed (using base objective): {_e}")

        result = build_optimal_squad(
            df_now,
            budget=budget,
            objective=objective or 'ppg',
            must_include=must_include or [],
            must_exclude=must_exclude or [],
            min_minutes=0
        )

        if result is None:
            return html.Div([
                html.Div([
                    html.P(
                        "⚠️ No feasible squad found. Try raising the budget or removing pinned players.",
                        style={'color': COLORS['danger_text'], 'fontSize': '15px', 'textAlign': 'center', 'margin': '0'}
                    )
                ], style=CARD_STYLE)
            ])

        obj_col = objective if objective in result.columns else 'ppg'
        obj_labels = {
            'ppg': 'Points per game',
            'form': 'Form',
            'expected_goal_involvements': 'xGI',
            'total_points': 'Total points',
            'blended': 'Blended score',
            'proj_pts_next': 'Projected points (next GW)',
            'proj_pts_5': 'Projected points (next 5 GWs)',
            'proj_pts_8': 'Projected points (next 8 GWs)',
            'chip_weighted': 'Projection, weighted to your chip week',
        }
        obj_label = obj_labels.get(objective, objective)
        short_label = {
            'ppg': 'PPG', 'form': 'form', 'expected_goal_involvements': 'xGI',
            'total_points': 'pts', 'blended': 'score',
            'proj_pts_next': 'proj pts', 'proj_pts_5': 'proj pts',
            'proj_pts_8': 'proj pts', 'chip_weighted': 'proj pts',
        }.get(objective, '')

        total_cost = result['price'].sum()
        remaining = budget - total_cost
        total_score = result[obj_col].sum()
        teams_used = result['team_name'].nunique()

        # Summary cards
        summary = html.Div([
            build_stat_card("Total cost", f"£{total_cost:.1f}m", f"£{remaining:.1f}m left"),
            build_stat_card(obj_label, f"{total_score:,.0f}", "All 15 players added up"),
            build_stat_card("Clubs used", str(teams_used), "At most 3 players from each"),
        ], className='sq-facts sq-sum')

        # Squad cards by position
        pos_order = ['GKP', 'DEF', 'MID', 'FWD']

        pos_cards = []
        for pos in pos_order:
            pos_df = result[result['position'] == pos].sort_values(obj_col, ascending=False)
            if pos_df.empty:
                continue
            rows = []
            for _, p in pos_df.iterrows():
                score_val = p.get(obj_col, 0)
                if pd.isna(score_val):
                    score_val = 0
                # Two stacked columns (name/club left, price/score right) so a row
                # never runs past the card edge on a phone.
                rows.append(html.Div([
                    html.Div([
                        html.Div([
                            html.Span(p['web_name'], className='sq-name',
                                      style={'fontWeight': '600', 'fontSize': '15px',
                                             'color': COLORS['text_dark']}),
                        ], style={'display': 'flex', 'alignItems': 'center', 'minWidth': '0'}),
                        html.Div(p['team_name'],
                                 style={'color': COLORS['text_light'], 'fontSize': '13px',
                                        'marginTop': '2px'}),
                    ], className='sq-row-left'),
                    html.Div([
                        html.Div(f"£{p['price']:.1f}m",
                                 style={'color': COLORS['primary'], 'fontWeight': '600',
                                        'fontSize': '14px'}),
                        html.Div(f"{score_val:.1f} {short_label}" if obj_col in ('ppg', 'form', 'expected_goal_involvements')
                                 else f"{score_val:.0f} {short_label}",
                                 style={'color': COLORS['text_light'], 'fontSize': '13px',
                                        'marginTop': '2px', 'whiteSpace': 'nowrap'}),
                    ], className='sq-row-right'),
                ], className='sq-row'))
            pos_cards.append(html.Div([
                html.H4({'GKP': 'Goalkeepers', 'DEF': 'Defenders', 'MID': 'Midfielders', 'FWD': 'Forwards'}[pos],
                        style={'color': COLORS['primary'], 'marginBottom': '8px', 'fontWeight': '700'}),
                html.Div(rows)
            ], className='sq-pos-card', style=CARD_STYLE))

        squad_display = html.Div([
            html.Div([
                html.H3("Your squad", style={'color': COLORS['primary'], 'margin': '0 0 4px 0'}),
                html.P(f"Optimised for: {obj_label}", style={'color': COLORS['text_light']})
            ], style={'marginBottom': '20px'}),
            html.Div(pos_cards, className='sq-cols')
        ])

        # Score breakdown bar chart
        result_plot = result.assign(
            pos_order=result['position'].map({'GKP': 0, 'DEF': 1, 'MID': 2, 'FWD': 3})
        ).sort_values(['pos_order', obj_col], ascending=[True, False])

        bar_fig = ranked_bars(go.Figure(go.Bar(
            x=result_plot['web_name'], y=result_plot[obj_col], text=result_plot[obj_col].round(1),
            marker_color=[COLORS['primary'] if p in ('DEF', 'FWD') else MUTED_BAR for p in result_plot['position']],
            customdata=result_plot[['team_name', 'price', 'position']].values,
            hovertemplate='%{x}, %{customdata[2]}<br>%{customdata[0]}, £%{customdata[1]:.1f}m<br>%{y:.1f}<extra></extra>')))
        club_counts = result['team_name'].value_counts()
        club_fig = ranked_bars(go.Figure(go.Bar(
            x=list(club_counts.index), y=list(club_counts), text=[str(v) for v in club_counts],
            marker_color=COLORS['primary'], hovertemplate='%{x}: %{y}<extra></extra>')))

        # Full table
        table_cols_config = [
            {'name': 'Player', 'id': 'web_name'},
            {'name': 'Team', 'id': 'team_name'},
            {'name': 'Pos', 'id': 'position'},
            {'name': 'Price', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
            {'name': 'Points', 'id': 'total_points', 'type': 'numeric'},
            {'name': 'PPG', 'id': 'ppg', 'type': 'numeric', 'format': {'specifier': '.2f'}},
            {'name': 'Form', 'id': 'form', 'type': 'numeric', 'format': {'specifier': '.1f'}},
            {'name': 'xGI', 'id': 'expected_goal_involvements', 'type': 'numeric', 'format': {'specifier': '.2f'}},
            {'name': 'Own%', 'id': 'ownership', 'type': 'numeric', 'format': {'specifier': '.1f'}},
        ]
        if objective == 'blended' and 'blended' in result.columns:
            table_cols_config.append(
                {'name': 'Blended', 'id': 'blended', 'type': 'numeric', 'format': {'specifier': '.2f'}}
            )

        display_col_ids = [c['id'] for c in table_cols_config if c['id'] in result.columns]
        table_data = prepare_table_data(
            result.assign(
                pos_order=result['position'].map({'GKP': 0, 'DEF': 1, 'MID': 2, 'FWD': 3})
            ).sort_values(['pos_order', obj_col], ascending=[True, False]),
            display_col_ids
        )

        full_table = html.Div([
            html.H4("Full details", className='card-h'),
            _table(
                data=table_data,
                columns=table_cols_config,
                sort_action='native',
                style_cell=TABLE_STYLE_CELL,
                style_header=TABLE_STYLE_HEADER,
                style_data=TABLE_STYLE_DATA,
                style_data_conditional=[
                    {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                    {'if': {'filter_query': '{position} = "GKP"', 'column_id': 'position'},
                     'backgroundColor': '#fff8e1', 'fontWeight': '600'},
                    {'if': {'filter_query': '{position} = "DEF"', 'column_id': 'position'}, 'color': COLORS['primary'],
                     'fontWeight': '600'},
                    {'if': {'filter_query': '{position} = "MID"', 'column_id': 'position'}, 'color': COLORS['accent'],
                     'fontWeight': '600'},
                    {'if': {'filter_query': '{position} = "FWD"', 'column_id': 'position'}, 'color': COLORS['info_text'],
                     'fontWeight': '600'},
                ]
            )
        ], style=CARD_STYLE)

        return html.Div([
            summary,
            squad_display,
            html.Div([
                html.H3("Where the points come from", className='card-h'),
                html.P("What each player adds to the total.", className='card-p'),
                dcc.Graph(figure=bar_fig, config={'displayModeBar': False})
            ], style=CARD_STYLE),
            html.Div([
                html.H3("Players per club", className='card-h'),
                html.P("FPL allows three from each.", className='card-p'),
                dcc.Graph(figure=club_fig, config={'displayModeBar': False})
            ], style=CARD_STYLE),
            full_table,
        ])

    except Exception as e:
        return html.Div([
            html.Div([
                html.P(f"Error: {str(e)}", style={'color': COLORS['danger_text'], 'fontWeight': '600'}),
                html.Pre(traceback.format_exc(),
                         style={'fontSize': '12px', 'color': COLORS['text_light'], 'whiteSpace': 'pre-wrap'})
            ], style=CARD_STYLE)
        ])


# =============================================================================
# MY SQUAD CALLBACK
# =============================================================================

STATUS_LABELS = {
    'a': ('✓ Fit',        COLORS['success_text']),
    'd': ('⚠ Doubt',      COLORS['warning_text']),
    'i': ('✗ Injured',    COLORS['danger_text']),
    's': ('✗ Suspended',  COLORS['danger_text']),
    'n': ('✗ N/A',        COLORS['danger_text']),
    'u': ('✗ N/A',        COLORS['danger_text']),
}


def load_my_squad(n_clicks, team_id, plan=None):
    if not team_id:
        return html.P("Please enter your FPL team ID above.",
                      style={'color': COLORS['text_light'], 'textAlign': 'center', 'padding': '40px 0'})

    team_id = int(team_id)

    entry = fetch_team_entry(team_id)
    if not entry:
        return html.Div([html.Div([
            html.P(f"Could not load team ID {team_id}. Please check the ID and try again.",
                   style={'color': COLORS['danger_text'], 'fontWeight': '600'})
        ], style=CARD_STYLE)])

    data = get_data()
    current_gw_info = data.get('current_gw')
    # Picks only exist once a deadline has passed. Pre-season there is no
    # current gameweek at all, so asking for GW1 picks just 404s.
    if not current_gw_info:
        target = data.get('next_gw_num', 1)
        return html.Div([html.Div([
            html.P(f"The season hasn't started yet — squads become available "
                   f"after the GW{target} deadline.",
                   style={'color': COLORS['text_light'], 'fontWeight': '600',
                          'textAlign': 'center', 'padding': '40px 0'})
        ], style=CARD_STYLE)])
    gw_num = current_gw_info['id']
    df_all = data.get('df', pd.DataFrame())
    fixtures_data = data.get('fixtures_data', [])
    fixture_difficulty = data.get('fixture_difficulty', {})

    picks_data = fetch_team_picks(team_id, gw_num)
    if not picks_data:
        return html.Div([html.Div([
            html.P("Could not load squad picks. The gameweek may not have started yet, "
                   "or the team ID is incorrect.",
                   style={'color': COLORS['danger_text'], 'fontWeight': '600'})
        ], style=CARD_STYLE)])

    picks = picks_data.get('picks', [])
    entry_history = picks_data.get('entry_history', {})
    active_chip = picks_data.get('active_chip')

    pick_map = {p['element']: p for p in picks}
    player_ids = list(pick_map.keys())

    squad_df = df_all[df_all['id'].isin(player_ids)].copy()
    if squad_df.empty:
        return html.Div([html.Div([
            html.P("No player data found for this squad. Try refreshing.",
                   style={'color': COLORS['danger_text']})
        ], style=CARD_STYLE)])

    squad_df['pick_position'] = squad_df['id'].map(lambda x: pick_map[x]['position'])
    squad_df['is_captain']    = squad_df['id'].map(lambda x: pick_map[x].get('is_captain', False))
    squad_df['is_vice']       = squad_df['id'].map(lambda x: pick_map[x].get('is_vice_captain', False))
    try:
        _prices = estimate_selling_prices(squad_df, fetch_entry_transfers(team_id),
                                          fetch_entry_chips(team_id))
    except Exception as _e:
        print(f"  Selling price calculation failed (non-fatal): {_e}")
        _prices = {}
    squad_df['selling_price'] = squad_df['id'].map(
        lambda x: _prices.get(int(x), (None, None))[0])
    squad_df['purchase_price'] = squad_df['id'].map(
        lambda x: _prices.get(int(x), (None, None))[1])
    squad_df['selling_price'] = squad_df['selling_price'].fillna(squad_df['price'])
    squad_df['form'] = pd.to_numeric(squad_df['form'], errors='coerce').fillna(0)
    squad_df['avg_fdr_5'] = squad_df['team'].map(
        lambda x: fixture_difficulty.get(x, {}).get('avg_fdr', 3.0)
    )
    squad_df['fixture_string'] = squad_df['team'].map(
        lambda x: fixture_difficulty.get(x, {}).get('fixture_string', '')
    )

    squad_team_ids = squad_df['team'].unique().tolist()
    bgw_dgw_flags = get_squad_fixture_flags(squad_team_ids, fixtures_data, gw_num, num_gws=5)
    squad_df['bgw_dgw'] = squad_df['team'].map(lambda x: bgw_dgw_flags.get(x, ''))
    squad_df['status_label'] = squad_df['status'].map(
        lambda x: STATUS_LABELS.get(x, ('? Unknown', COLORS['text_light']))[0]
    )
    squad_df = squad_df.sort_values('pick_position').reset_index(drop=True)

    # --- This week's transfer, from the shared plan ---
    moves = []
    if isinstance(plan, dict):
        _pj, _inf = plan['proj'], plan['info']
        moves = [{'out': o, 'in': i, 'out_name': _inf.at[o, 'web_name'], 'in_name': _inf.at[i, 'web_name'],
                  'in_club': _inf.at[i, 'team_name'], 'in_price': float(_inf.at[i, 'price']),
                  'diff': float(_pj.loc[i].sum() - _pj.loc[o].sum())} for o, i in plan['pairs'](plan['plan']['weeks'][0])]
    sell_map = {mv['out']: mv for mv in moves}

    # --- Manager info card ---
    mgr_name     = (entry.get('player_first_name', '') + ' ' + entry.get('player_last_name', '')).strip()
    team_name_e  = entry.get('name', 'My Team')
    overall_rank = entry.get('summary_overall_rank')
    total_pts    = entry.get('summary_overall_points', 0)
    # Same source as rank and total (the profile summary), so all three move
    # together; the picks' gameweek figure can lag behind it
    gw_pts       = (entry['summary_event_points']
                    if entry.get('current_event') == gw_num and entry.get('summary_event_points') is not None
                    else entry_history.get('points', 0))
    bank_m       = entry_history.get('bank', entry.get('last_deadline_bank', 0)) / 10
    team_value_m = entry_history.get('value', entry.get('last_deadline_value', 0)) / 10
    transfer_cost = entry_history.get('event_transfers_cost', 0)
    chip_str     = f" | Chip: {active_chip.upper()}" if active_chip else ''
    rank_str     = f"{overall_rank:,}" if overall_rank else 'N/A'

    manager_card = html.Div([
        html.Div([
            html.Div([
                html.H3(team_name_e,
                        style={'color': COLORS['primary'], 'margin': '0 0 4px 0', 'fontSize': '22px'}),
                html.P(f"{mgr_name}{chip_str}",
                       style={'color': COLORS['text_light'], 'margin': '0', 'fontSize': '14px'}),
            ]),
            html.Div([
                html.Div([
                    html.Span(label, style={'color': COLORS['text_light'], 'fontSize': '14px', 'display': 'block'}),
                    html.Span(value, style={'color': color, 'fontSize': '22px', 'fontWeight': '700'}),
                ])
                for label, value, color in [
                    ("GW points",    f"{gw_pts}" + (f" (-{transfer_cost})" if transfer_cost else ''), COLORS['primary']),
                    ("Overall rank", rank_str,                 COLORS['primary']),
                    ("Team value",   f"£{team_value_m:.1f}m", COLORS['primary']),
                    ("In the bank",  f"£{bank_m:.1f}m",       COLORS['success_text']),
                    ("Total points", f"{total_pts}",           COLORS['primary']),
                ]
            ], className='sq-facts'),
        ], className='sq-head'),
    ], style=CARD_STYLE)

    # --- Squad table builder ---
    pos_colors = {'GKP': '#666', 'DEF': COLORS['primary'], 'MID': COLORS['accent'], 'FWD': COLORS['info']}

    def build_squad_section(title, rows_df):
        rows = []
        for _, r in rows_df.iterrows():
            status_text, status_color = STATUS_LABELS.get(r.get('status', 'a'), ('? Unknown', COLORS['text_light']))
            fdr = r.get('avg_fdr_5')
            fdr_color = (COLORS['success_text'] if fdr and fdr <= 2.5
                         else COLORS['warning_text'] if fdr and fdr <= 3.5
                         else COLORS['danger_text'])

            cap_badge = None
            if r.get('is_captain'):
                cap_badge = html.Span('C', style={
                    'backgroundColor': COLORS['secondary'], 'color': COLORS['primary'],
                    'borderRadius': '50%', 'width': '20px', 'height': '20px',
                    'display': 'inline-flex', 'alignItems': 'center', 'justifyContent': 'center',
                    'fontWeight': '800', 'fontSize': '11px', 'marginLeft': '6px'
                })
            elif r.get('is_vice'):
                cap_badge = html.Span('V', style={
                    'backgroundColor': '#ccc', 'color': COLORS['primary'],
                    'borderRadius': '50%', 'width': '20px', 'height': '20px',
                    'display': 'inline-flex', 'alignItems': 'center', 'justifyContent': 'center',
                    'fontWeight': '800', 'fontSize': '11px', 'marginLeft': '6px'
                })

            bgw_dgw = r.get('bgw_dgw', '')
            bgw_cell = []
            _mv = sell_map.get(int(r.get('id', 0)))
            if _mv:
                bgw_cell.append(html.Span(f"SELL \u2192 {_mv['in_name']}", style={
                    'backgroundColor': COLORS['danger'], 'color': 'white',
                    'padding': '2px 8px', 'borderRadius': '6px', 'display': 'inline-block',
                    'fontSize': '11px', 'fontWeight': '700', 'marginRight': '4px', 'whiteSpace': 'nowrap'
                }))
            if 'BGW' in bgw_dgw:
                bgw_cell.append(html.Span('BGW', style={
                    'backgroundColor': '#d0d0d0', 'color': '#555',
                    'padding': '2px 6px', 'borderRadius': '6px',
                    'fontSize': '11px', 'fontWeight': '600', 'marginRight': '4px'
                }))
            if 'DGW' in bgw_dgw:
                bgw_cell.append(html.Span('DGW', style={
                    'backgroundColor': COLORS['success'], 'color': COLORS['primary'],
                    'padding': '2px 6px', 'borderRadius': '6px',
                    'fontSize': '11px', 'fontWeight': '600', 'marginRight': '4px'
                }))

            rows.append(html.Tr([
                html.Td(
                    html.Span(r.get('position', ''),
                              style={'color': pos_colors.get(r.get('position', ''), '#333'),
                                     'fontWeight': '700', 'fontSize': '12px'}),
                    style={'padding': '10px 12px', 'width': '50px'}
                ),
                html.Td(
                    html.Div(
                        [html.Span(r.get('web_name', ''), style={'fontWeight': '600'}),
                         cap_badge or ''],
                        style={'display': 'flex', 'alignItems': 'center'}
                    ),
                    style={'padding': '10px 12px'}
                ),
                html.Td(r.get('team_name', ''),
                        style={'padding': '10px 12px', 'color': COLORS['text_light'], 'fontSize': '13px'}),
                html.Td([
                    html.Div(f"£{r.get('selling_price', r.get('price', 0)):.1f}m"),
                    html.Div(f"bought £{r['purchase_price']:.1f}m",
                             style={'fontSize': '11px', 'color': COLORS['text_light']})
                    if pd.notna(r.get('purchase_price')) and
                    abs(r['purchase_price'] - r.get('selling_price', 0)) >= 0.05 else None,
                ], style={'padding': '10px 12px'}),
                html.Td(f"{r.get('form', 0):.1f}", style={'padding': '10px 12px'}),
                html.Td(
                    html.Span(f"{fdr:.2f}" if fdr else 'N/A',
                              style={'color': fdr_color, 'fontWeight': '700'}),
                    style={'padding': '10px 12px'}
                ),
                html.Td(r.get('fixture_string', ''),
                        style={'padding': '10px 12px', 'fontSize': '12px',
                               'color': COLORS['text_light']}),
                html.Td(
                    html.Span(status_text,
                              style={'color': status_color, 'fontWeight': '600', 'fontSize': '12px'}),
                    style={'padding': '10px 12px'}
                ),
                html.Td(html.Div(bgw_cell), style={'padding': '10px 12px'}),
            ], style={
                'borderBottom': '1px solid #e0e0e0',
                'backgroundColor': ('#fde8ef' if _mv else
                                    '#fff8e1' if r.get('pick_position', 0) > 11 else 'white')
            }))

        header = html.Tr([
            html.Th(col, style={**TABLE_STYLE_HEADER, 'padding': '10px 12px'})
            for col in ['Pos', 'Player', 'Club', 'Selling price', 'Form',
                        'Avg FDR', 'Next 5 fixtures', 'Status', 'Flags']
        ])

        return html.Div([
            html.H4(title, style={'color': COLORS['primary'], 'marginBottom': '12px'}),
            html.Div([
                html.Table(
                    [html.Thead(header), html.Tbody(rows)],
                    style={'width': '100%', 'borderCollapse': 'collapse', 'fontSize': '14px'}
                )
            ], style={'overflowX': 'auto'})
        ], style=CARD_STYLE)

    starters_section = build_squad_section(
        f"Starting XI, GW{gw_num}",
        squad_df[squad_df['pick_position'] <= 11]
    )
    bench_section = build_squad_section(
        "Bench",
        squad_df[squad_df['pick_position'] > 11]
    )

    # --- Fitness concerns ---
    concern_df = squad_df[squad_df['status'] != 'a']
    injury_section = None
    if len(concern_df) > 0:
        items = []
        for _, r in concern_df.iterrows():
            status_text, status_color = STATUS_LABELS.get(r.get('status', 'a'), ('? Unknown', COLORS['text_light']))
            news = r.get('news', '')
            items.append(html.Div([
                html.Span(r['web_name'],
                          style={'fontWeight': '700', 'color': COLORS['primary']}),
                html.Span(f" ({r['team_name']}, {r['position']}) — ",
                          style={'color': COLORS['text_light']}),
                html.Span(status_text,
                          style={'color': status_color, 'fontWeight': '600'}),
                html.Span(f" | {news}" if news else '',
                          style={'color': COLORS['text_light'], 'fontSize': '13px'}),
            ], style={'marginBottom': '8px'}))

        injury_section = html.Div([
            html.H4("Fitness concerns",
                    style={'color': COLORS['danger_text'], 'marginBottom': '12px'}),
            html.Div(items)
        ], style=CARD_STYLE)

    # --- Lineup advisor: optimal XI vs your picks + projected bench order ---
    lineup_section = html.Div()
    try:
        dfa = data.get('df_active', pd.DataFrame())
        squad_ids = [pk['element'] for pk in picks_data['picks']]
        adv = dfa[dfa['id'].isin(squad_ids)].copy()
        if len(adv) >= 11 and 'proj_pts_next' in adv.columns:
            players = []
            for r in adv.itertuples():
                proj = 0.0 if pd.isna(r.proj_pts_next) else float(r.proj_pts_next)
                sec = 1.0 if pd.isna(getattr(r, 'start_rate', np.nan)) else float(r.start_rate) / 100
                players.append({'id': int(r.id), 'name': r.web_name, 'position': r.position,
                                'proj': proj, 'order_score': proj * max(sec, 0.3)})
            xi, bench = pick_best_xi(players)
            xi_ids = {pl['id'] for pl in xi}
            current_xi_ids = {pk['element'] for pk in picks_data['picks']
                              if pk.get('multiplier', 0) > 0 or pk.get('position', 16) <= 11}
            promote = [pl for pl in xi if pl['id'] not in current_xi_ids]
            demote_ids = current_xi_ids - xi_ids
            demote = [pl for pl in players if pl['id'] in demote_ids]

            bench_gk = [pl for pl in bench if pl['position'] == 'GKP']
            bench_out = sorted([pl for pl in bench if pl['position'] != 'GKP'],
                               key=lambda pl: -pl['order_score'])
            bench_order = bench_gk + bench_out

            advice = []
            if promote:
                # Proper bulleted list; the bullet colour comes from .lineup-list in the CSS
                advice.append(html.Ul([
                    html.Li(["Start ", html.Strong(pin['name']),
                             f" ({pin['proj']:.1f} proj) over ",
                             html.Strong(pout['name']), f" ({pout['proj']:.1f} proj)"],
                            style={'marginBottom': '6px'})
                    for pin, pout in zip(promote, demote)
                ], className='lineup-list',
                   style={'color': COLORS['text_dark'], 'paddingLeft': '22px', 'margin': '0 0 6px 0'}))
            else:
                advice.append(html.P("\u2713 Your XI is already the best one.",
                                     style={'color': COLORS['success_text'], 'fontWeight': '600',
                                            'marginBottom': '6px'}))
            advice.append(html.P([html.Strong("Recommended bench order: "),
                                  ',  '.join(
                                      f"{i}. {pl['name']}" for i, pl in enumerate(bench_order, 1))],
                                 style={'color': COLORS['text_dark'], 'marginTop': '10px'}))
            advice.append(html.P("Bench order decides which auto-subs you get — highest "
                                 "projection x start-security first (bench GK is fixed in slot 1).",
                                 style={'color': COLORS['text_light'], 'fontSize': '13px'}))
            lineup_section = html.Div([
                html.H3("Best line-up", className='card-h'),
                *advice
            ], style=CARD_STYLE)
    except Exception as _e:
        print(f"  Lineup advisor failed (non-fatal): {_e}")

    try:
        rank_card = build_rank_card(fetch_entry_history(team_id), overall_rank)
    except Exception as _e:
        print(f"  Rank card failed (non-fatal): {_e}")
        rank_card = html.Div()

    # --- This week's transfer card ---
    transfers_section = html.Div()
    if isinstance(plan, dict):
        g0, g1 = plan['gws'][0], plan['gws'][-1]
        hits = plan['plan']['weeks'][0]['hits']
        body = [html.P([html.B(f"{mv['out_name']} → {mv['in_name']}"),
                        f" ({mv['in_club']}, £{mv['in_price']:.1f}m): {mv['diff']:+.1f} projected points over "
                        f"GW{g0}–{g1}"], style={'margin': '0 0 6px'}) for mv in moves] or \
               [html.P("No transfer: nothing gains enough.", style={'margin': 0, 'fontWeight': '600'})]
        transfers_section = html.Div([
            html.H3("This week's transfer", className='card-h'),
            html.Div(body + ([html.P(f"Costs {HIT_COST * hits} points.")] if hits else [])),
            html.P("The same plan as the This week and Transfer planner pages.", className='tpn-sub'),
        ], style=CARD_STYLE)

    return html.Div([
        rank_card,
        manager_card,
        transfers_section,
        lineup_section,
        starters_section,
        bench_section,
        injury_section or html.Div(),
    ])


# =============================================================================
# RUN
# =============================================================================

# =============================================================================
# TRANSFER PLANNER CALLBACKS
# =============================================================================

def _tp_label(r, pts=None):
    base = f"{r.web_name} ({r.team_name} {r.position} £{r.price:.1f}m)"
    return base if pts is None else f"{base} | {pts:.1f} pts next 5"


@callback(
    [Output('tp-keep', 'options'), Output('tp-avoid', 'options')],
    Input('tp-player-out', 'options'),
    prevent_initial_call=True
)
def populate_keep_avoid_options(opts):
    return opts or [], opts or []


@callback(
    Output('tp-player-out', 'options'),
    Input('visit-transfer-planner', 'data'),
    prevent_initial_call=True
)
def populate_transfer_out_options(page):
    """Everyone, by name: you know who you're selling."""
    _need_visit(page)
    data = get_data()
    dfa = data.get('df_active', pd.DataFrame())
    if dfa.empty:
        return []
    return [{'label': lb, 'value': int(r.id), 'search': _player_search_text(data, r.id, lb)}
            for r in dfa.sort_values('web_name').itertuples() for lb in [_tp_label(r)]]


@callback(
    Output('tp-player-in', 'options'),
    [Input('visit-transfer-planner', 'data'), Input('tp-player-out', 'value')],
    prevent_initial_call=True
)
def populate_transfer_in_options(page, out_id):
    """Same position as the player going out first, best 5-week projection
    at the top; everyone else after (searching still finds anyone)."""
    _need_visit(page)
    data = get_data()
    dfa = data.get('df_active', pd.DataFrame())
    if dfa.empty:
        return []
    d = dfa.assign(tp_p5=pd.to_numeric(dfa.get('proj_pts_5'), errors='coerce').fillna(0.0))
    pos = None
    if out_id:
        hit = d[d['id'] == out_id]
        pos = hit.iloc[0]['position'] if len(hit) else None
        d = d[d['id'] != out_id]
    d = d.assign(tp_same=(d['position'] == pos) if pos else True)
    d = d.sort_values(['tp_same', 'tp_p5'], ascending=[False, False])
    return [{'label': lb, 'value': int(r.id), 'search': _player_search_text(data, r.id, lb)}
            for r in d.itertuples() for lb in [_tp_label(r, r.tp_p5)]]


@callback(
    Output('tp-result', 'children'),
    [Input('tp-player-out', 'value'), Input('tp-player-in', 'value'),
     Input('tp-horizon', 'value'), Input('tp-hit', 'value')]
)
def update_transfer_gain(out_id, in_id, horizon, hit):
    if not out_id or not in_id:
        return html.P("Choose both players to see the projected gain, week by week.", className='tp-hint')
    if out_id == in_id:
        return html.P("That's the same player twice.", className='tp-hint')

    data = get_data()
    dfa = data.get('df_active', pd.DataFrame())
    out_rows, in_rows = dfa[dfa['id'] == out_id], dfa[dfa['id'] == in_id]
    if out_rows.empty or in_rows.empty:
        return html.P("Player data not found. Try reloading the page.", className='tp-hint')
    p_out, p_in = out_rows.iloc[0], in_rows.iloc[0]
    hit = int(hit or 0)

    # Week by week, the same figures as the Projections page
    nxt = int(data.get('next_gw_num') or 1)
    gws = [g for g in range(nxt, nxt + (5 if horizon == 'five' else 1)) if g <= 38]
    try:
        proj, _ = planner_projections(data, gws, extra_ids=[out_id, in_id])
        wk_out = [float(proj.at[out_id, g]) if out_id in proj.index else 0.0 for g in gws]
        wk_in = [float(proj.at[in_id, g]) if in_id in proj.index else 0.0 for g in gws]
    except Exception as e:
        print(f"  Transfer compare: weekly projections unavailable ({e})")
        col = 'proj_pts_next' if horizon != 'five' else 'proj_pts_5'
        v = lambda r: 0.0 if pd.isna(r.get(col)) else float(r.get(col))
        wk_out, wk_in, gws = [v(p_out)], [v(p_in)], gws[:1]
    out_proj, in_proj = sum(wk_out), sum(wk_in)
    net = in_proj - out_proj - hit
    span = (f"GW{gws[0]}" if len(gws) == 1 else f"GW{gws[0]} to GW{gws[-1]}") if gws else "the next gameweek"

    if net >= 2:
        cls, title = 'good', f"Worth it: {net:+.1f} pts over {span}"
    elif net > 0:
        cls, title = 'meh', f"Marginal: {net:+.1f} pts over {span}"
    else:
        cls, title = 'bad', f"Don't: {net:+.1f} pts over {span}"
    price_delta = float(p_in['price']) - float(p_out['price'])
    bits = [f"{p_in['web_name']} {in_proj:.1f} v {p_out['web_name']} {out_proj:.1f}"]
    if hit:
        bits.append(f"minus the {hit}-point hit")
    bits.append(f"price {'+' if price_delta >= 0 else '-'}£{abs(price_delta):.1f}m")
    if abs(net) < 2:
        bits.append("under 2 points is within the model's margin of error")
    verdict = html.Div([html.Div(title, className='tp-verdict-title'),
                        html.Div(" | ".join(bits), className='tp-verdict-sub')], className=f'tp-verdict {cls}')

    def side(row, tag, cls_, total):
        avail = row.get('avail_pct')
        flag = None
        if pd.notna(avail) and avail < 100:
            news = row.get('news') if isinstance(row.get('news'), str) and row.get('news') else f"{avail:.0f}% chance of playing"
            flag = html.Div(news, className='tp-flag')
        form = f"form {row['form']:.1f}" if pd.notna(row.get('form')) else ''
        return html.Div([
            html.Div(tag, className='tag'),
            html.Div(row['web_name'], className='nm'),
            html.Div(" | ".join(x for x in (row['team_name'], row['position'], f"£{row['price']:.1f}m", form) if x),
                     className='meta'),
            html.Div([f"{total:.1f}", html.Span(" pts")], className='big'),
            flag,
        ], className=f'tp-side {cls_}')

    pair = html.Div([side(p_out, 'Out', 'out', out_proj), side(p_in, 'In', 'in', in_proj)], className='tp-pair')

    fx = _pj_fixtures(data.get('fixtures_data'), data.get('teams_df'), set(gws))
    rows = []
    for g, a_, b_ in zip(gws, wk_out, wk_in):
        diff = b_ - a_
        rows.append(html.Tr([
            html.Td(f"GW{g}", className='num'),
            html.Td([f"{a_:.1f}", html.Span(fx.get(p_out['team'], {}).get(g, 'No fixture'), className='fx')],
                    className='num' + (' win' if a_ > b_ + 0.05 else '')),
            html.Td([f"{b_:.1f}", html.Span(fx.get(p_in['team'], {}).get(g, 'No fixture'), className='fx')],
                    className='num' + (' win' if b_ > a_ + 0.05 else '')),
            html.Td(f"{diff:+.1f}", className='num', style={'color': COLORS['success_text'] if diff > 0.05 else
                                                            COLORS['danger_text'] if diff < -0.05 else COLORS['text_light']}),
        ]))
    weeks = html.Table([
        html.Thead(html.Tr([html.Th("GW"), html.Th(f"Out: {p_out['web_name']}"), html.Th(f"In: {p_in['web_name']}"),
                            html.Th("Gain")])),
        html.Tbody(rows),
    ], className='tp-weeks')

    warn = None
    if p_out['position'] != p_in['position']:
        warn = html.P(f"{p_out['web_name']} is a {p_out['position']} and {p_in['web_name']} is a {p_in['position']}, "
                      "so this can't be a straight swap.", className='tp-hint',
                      style={'color': COLORS['danger_text'], 'fontWeight': '600'})
    return html.Div([verdict, pair, weeks, warn])


def planner_projections(data, gws, extra_ids=()):
    """(proj, info): projected points per player (rows, by id) per gameweek
    (columns), and position/team/price/names. The gameweek being planned
    uses the main projection (bookmaker odds included); later ones scale
    each player's neutral base by that week's fixtures and availability."""
    dfa = data.get('df_active', pd.DataFrame()).copy()
    df_all = data.get('df', pd.DataFrame())
    next_gw = data.get('next_gw_num') or gws[0]
    if not (all(c in dfa.columns for c in NB_PARTS) and dfa['nb_other'].notna().any()):
        _parts = {}
        cur = data.get('current_gw') or {}
        compute_expected_points(dfa, gw_elapsed=max(cur.get('id', 1), 1),
                                priors=data.get('last_season_priors', {}), components_out=_parts)
        for c in NB_PARTS:
            dfa[c] = _parts[c].values
    lookup = build_gw_fixture_lookup(data.get('fixtures_data', []), data.get('teams_df', pd.DataFrame()),
                                     gws, xg_ledger=data.get('xg_ledger'),
                                     odds_lambdas=data.get('odds_lambdas'),
                                     ratings=data.get('team_ratings'))
    cols = {}
    for g in gws:
        if g == next_gw and 'proj_pts_next' in dfa.columns:
            col = dfa['proj_pts_next']
        else:
            col = project_pool_for_gw(dfa, lookup.get(g, {}), avail_col_for_week(g - next_gw + 1))
        cols[g] = pd.to_numeric(col, errors='coerce').fillna(0.0).clip(lower=0).values
    proj = pd.DataFrame(cols, index=dfa['id'].astype(int).values)
    # Squad players who haven't played this season yet project nothing
    missing = [int(i) for i in extra_ids if int(i) not in proj.index]
    if missing:
        proj = pd.concat([proj, pd.DataFrame(0.0, index=missing, columns=gws)])
    info = df_all.drop_duplicates('id').set_index('id')
    info.index = info.index.astype(int)
    proj = proj[proj.index.isin(info.index)]
    info = info.loc[proj.index, ['position', 'team', 'price', 'web_name', 'team_name']]
    return proj, info




_PLAN_CACHE = {}                 # {key: (time, plan)}
_PLAN_LOCK = threading.Lock()


def solve_plan(data, team_id, ft_choice='auto', n_gws=5, max_hits=1, mode='auto', league_id=None, keep_ids=(),
               avoid_ids=()):
    """The transfer plan for these settings, worked out once and shared by
    every page that shows it (Home, This week, Transfer planner, My squad)
    until the data, the settings or your transfers change. A second page
    asking while it's being worked out waits for that answer."""
    settings = [ft_choice_for(ft_choice, data.get('next_gw_num')), int(n_gws or 5), int(max_hits or 0), mode or 'auto', int(league_id) if league_id else None,
                sorted(int(i) for i in keep_ids or ()), sorted(int(i) for i in avoid_ids or ())]
    key = _week_key(team_id, settings)
    with _PLAN_LOCK:
        hit = _PLAN_CACHE.get(key)
        if hit and time.time() - hit[0] < WEEK_CACHE_SECS:
            return hit[1]
        got = _solve_plan(data, team_id, *settings)
        if not isinstance(got, str):              # an error is tried again
            _PLAN_CACHE[key] = (time.time(), got)
            for k in sorted(_PLAN_CACHE, key=lambda k: _PLAN_CACHE[k][0])[:-3]:
                del _PLAN_CACHE[k]
        return got


def _solve_plan(data, team_id, ft_choice, n_gws, max_hits, mode, league_id, keep_ids, avoid_ids):
    """solve_plan without the memory. mode: 'auto'
    goes by your position in the league (most points without one). Returns an
    error string or a dict with the squad, projections, plan and rivals."""
    loaded = _load_entry_squad(team_id, data)
    if isinstance(loaded, str):
        return loaded
    squad_ids, sell, bank, _cur = loaded
    ft = resolve_free_transfers(team_id, ft_choice, data.get('next_gw_num'))
    first = int(data.get('next_gw_num') or (_cur + 1))
    gws = [g for g in range(first, first + int(n_gws or 5)) if g <= 38]
    if not gws:
        return "No gameweeks left to plan this season."
    keep_ids, avoid_ids = [int(i) for i in keep_ids or ()], [int(i) for i in avoid_ids or ()]
    mode = mode or 'auto'
    rivals, share, src = None, {}, ''
    if mode != 'points' and league_id:
        rivals = league_rivals(data, league_id, team_id, mode)
        if rivals:
            n = len(rivals['targets'])
            mode, share = rivals['posture'], rivals['share']
            src = (f"the {n} managers above you" if mode == 'chase' else f"your {n} closest chasers") if n > 1 else \
                rivals['targets'][0]['name']
    if not rivals and mode in ('chase', 'protect'):
        share, src = top_manager_ownership(data)
    proj, info = planner_projections(data, gws, extra_ids=squad_ids)
    pool = [i for i in planner_pool(info, proj, squad_ids) if i not in set(avoid_ids) or i in squad_ids]
    weights = rival_weights(share, mode, squad_ids, pool) if src else None
    plan = plan_transfers(proj.loc[pool], info.loc[pool], squad_ids, sell, bank, ft['left'],
                          max_hits=int(max_hits or 0), keep_ids=keep_ids, avoid_ids=avoid_ids, weights=weights)
    if not plan:
        return "No legal plan found for this squad (check the team ID)."
    now, pts = plan['weeks'][0], proj[gws[0]].to_dict()
    now['captain'], now['vice'] = choose_captain(now['xi'], pts, rivals)
    now['points'] = float(sum(pts.get(i, 0) for i in now['xi']) + pts.get(now['captain'], 0))
    return {'squad': squad_ids, 'sell': sell, 'bank': bank, 'ft': ft, 'gws': gws, 'proj': proj, 'info': info,
            'plan': plan, 'mode': mode if src else 'points', 'rivals': rivals, 'share': share, 'src': src,
            'keep': keep_ids, 'avoid': avoid_ids, 'max_hits': int(max_hits or 0),
            'pairs': lambda w: list(zip(sorted(w['out'], key=lambda q: info.at[q, 'position']),
                                        sorted(w['in'], key=lambda q: info.at[q, 'position'])))}


def top_manager_ownership(data):
    """({player id: 0-1}, description) when there's no league to go by."""
    dfa = data.get('df_active', pd.DataFrame())
    top = pd.to_numeric(dfa.get('top_eo', pd.Series(0.0, index=dfa.index)), errors='coerce').fillna(0)
    col, src = (top, "the top managers") if top.sum() > 0 else (
        pd.to_numeric(dfa.get('ownership'), errors='coerce').fillna(0), "all managers")
    return dict(zip(dfa['id'].astype(int), col.clip(0, 100) / 100)), src


def _load_squad_full(team_id, data):
    """The squad you'll have for the coming gameweek, or an error string:
    {'ids', 'sell' {id: £m}, 'bank' £m, 'gw' (the published gameweek it comes
    from), 'moves' (your added transfers that were applied), 'skipped' (ones
    that don't fit the squad)}."""
    cur = data.get('current_gw')
    if not cur:
        return (f"The season hasn't started yet — squads become available after the "
                f"GW{data.get('next_gw_num', 1)} deadline.")
    picks_data = fetch_team_picks(int(team_id), cur['id'], planning=True)
    if not picks_data or not picks_data.get('picks'):
        return "Could not load that squad — check the team ID."
    ids = [int(pk['element']) for pk in picks_data['picks']]
    df_all = data.get('df', pd.DataFrame())
    squad_df = df_all[df_all['id'].isin(ids)].copy()
    try:
        prices = estimate_selling_prices(squad_df, fetch_entry_transfers(int(team_id)),
                                         fetch_entry_chips(int(team_id)))
    except Exception as e:
        print(f"  Selling prices unavailable (non-fatal): {e}")
        prices = {}
    now = dict(zip(squad_df['id'].astype(int), squad_df['price'].astype(float)))
    sell = {i: float((prices.get(i) or (None,))[0] or now.get(i, 0.0)) for i in ids}
    eh = picks_data.get('entry_history') or {}
    pend = picks_data.get('_pending') or {}
    return {'ids': ids, 'sell': sell, 'bank': float(eh.get('bank', 0) or 0) / 10.0, 'gw': cur['id'],
            'moves': int(pend.get('moves') or 0),
            'skipped': int(pend.get('entered') or 0) - int(pend.get('moves') or 0)}


def _load_entry_squad(team_id, data):
    """(squad ids, {id: selling price}, bank £m, gw) for a team, or an error
    message string."""
    q = _load_squad_full(team_id, data)
    return q if isinstance(q, str) else (q['ids'], q['sell'], q['bank'], q['gw'])


@callback(
    [Output('tp-team', 'children'), Output('tp-pt-out', 'options'), Output('tp-pt-squad', 'data')],
    [Input('visit-transfer-planner', 'data'), Input('tp-team-id', 'value'),
     Input('pending-transfers', 'modified_timestamp'), Input('ft-set', 'data')],
    State('pending-transfers', 'data'),
    prevent_initial_call=True
)
@with_pending
def tp_team_panel(visit, team_id, _ts, ft_choice):
    """The squad, bank and free transfers the plan is built on."""
    _need_visit(visit)
    if not team_id:
        return html.P("Enter your team ID to load your squad.", className='tp-hint'), [], None
    data = get_data()
    q = _load_squad_full(team_id, data)
    if isinstance(q, str):
        return html.P(q, className='tp-hint', style={'color': COLORS['danger_text'], 'fontWeight': '600'}), [], None
    gw = data.get('next_gw_num')
    ft = resolve_free_transfers(team_id, ft_choice, gw)
    dfa = data.get('df', pd.DataFrame())
    sq = dfa[dfa['id'].isin(q['ids'])].sort_values('price', ascending=False)
    new = {int(i) for _, i in (_pending_for(team_id) or {}).get('moves') or []}
    lines = []
    for ps in ('GKP', 'DEF', 'MID', 'FWD'):
        names = []
        for r in sq[sq['position'] == ps].itertuples():
            if names:
                names.append(', ')
            names.append(html.Span(f"{r.web_name} (new)" if int(r.id) in new else r.web_name,
                                   className='p new' if int(r.id) in new else 'p'))
        lines.append(html.Div([html.Span(ps, className='pos'), html.Div(names)], className='tpn-line'))
    entry = fetch_team_entry(int(team_id)) or {}
    source = f"Team as of the GW{q['gw']} deadline"
    if q['moves']:
        source += f", plus {q['moves']} transfer{'s' if q['moves'] != 1 else ''} you've added"
    notes = []
    if q['skipped'] > 0:
        notes.append(f"{q['skipped']} transfer{'s' if q['skipped'] != 1 else ''} you added couldn't be applied: the "
                     "player sold isn't in this team, or the player bought already is. Remove "
                     f"{'them' if q['skipped'] != 1 else 'it'} below.")
    if not ft['known']:
        notes.append("Your free transfers couldn't be worked out, so 1 is assumed. Set them under More options.")
    if _deadline_passed(data.get('next_gw')):
        notes.append(f"The GW{gw} deadline has passed. FPL is still publishing teams; this page updates itself when "
                     "it has.")
    opts = [{'label': lb, 'value': int(r.id), 'search': _player_search_text(data, r.id, lb)}
            for r in sq.sort_values(['position', 'web_name']).itertuples() for lb in [_tp_label(r)]]
    return html.Div([
        html.Div([
            html.Div([html.Span("Free transfers left"), html.B(str(ft['left']))]),
            html.Div([html.Span("Bank"), html.B(f"£{q['bank']:.1f}m")]),
            html.Div([html.Span("Planning for"), html.B(f"GW{gw}")]),
        ], className='tpn-facts'),
        *lines,
        html.P(f"{entry.get('name') + ': ' if entry.get('name') else ''}{source[0].lower() + source[1:] if entry.get('name') else source}.",
               className='tpn-sub', style={'marginTop': '10px'}),
        *[html.P(n, className='pending-note', style={'margin': '10px 0 0'}) for n in notes],
    ]), opts, {'team_id': int(team_id), 'ids': q['ids']}


@callback(
    [Output('tp-pt-in', 'options'), Output('tp-pt-in', 'placeholder')],
    Input('tp-pt-out', 'value'),
    State('tp-pt-squad', 'data'),
    prevent_initial_call=True
)
def tp_pt_in_options(out_id, squad):
    opts, ph = pt_in_options(out_id, squad)
    return opts, ph if out_id else 'Who you bought'


def no_transfer_reason(week, max_hits):
    """(title, why) for a week the plan makes no transfer in."""
    nxt = min(week['ft_before'] + 1, MAX_FREE_TRANSFERS)
    if week['ft_before'] == 0:
        title = "No transfer"
        why = ("You have no free transfer left, and nothing gains enough to be worth a "
               f"{HIT_COST}-point hit." if int(max_hits or 0) else "You have no free transfer left.")
    else:
        title = "Save your transfer" if week['ft_before'] == 1 else "Save your transfers"
        why = "Nothing gains enough to be worth using it now."
    return title, why + f" You'll have {nxt} free next week."


def run_transfer_plan(n_clicks, team_id, free_transfers, n_gws, max_hits, mode='auto', league_id=None,
                      keep_ids=(), avoid_ids=()):
    def note(msg, colour=None):
        return html.P(msg, className='tp-hint', style={'color': colour or COLORS['text_light'], 'fontWeight': '600'})
    if not team_id:
        return note("Enter your FPL team ID to plan your transfers.")
    data = get_data()
    try:
        q = solve_plan(data, team_id, free_transfers, n_gws, max_hits, mode, league_id, keep_ids, avoid_ids)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return note(f"The planner hit an error: {e}", COLORS['danger_text'])
    if isinstance(q, str):
        return note(q, COLORS['danger_text'])
    squad_ids, sell, gws, proj, info, plan = q['squad'], q['sell'], q['gws'], q['proj'], q['info'], q['plan']
    keep_ids, avoid_ids, pairs, own_share, own_src = q['keep'], q['avoid'], q['pairs'], q['share'], q['src']
    weights = q['mode'] != 'points'

    positions = info['position'].to_dict()
    name = info['web_name'].to_dict()
    club = dict(zip(info.index, info['team_name']))
    owned = [i for i in squad_ids if i in proj.index]

    base_weeks = [best_xi_points({i: proj.at[i, g] for i in owned}, positions) for g in gws]
    base_total = sum(b[0] for b in base_weeks)
    plan_total = sum(w['points'] for w in plan['weeks'])
    total_hits = sum(w['hits'] for w in plan['weeks'])
    gain = plan_total - HIT_COST * total_hits - base_total
    n_moves = sum(len(w['in']) for w in plan['weeks'])

    price = lambda i: float(info.at[i, 'price'])
    span = f"GW{gws[0]}–{gws[-1]}" if len(gws) > 1 else f"GW{gws[0]}"
    fx = _pj_fixtures(data.get('fixtures_data'), data.get('teams_df'), set(gws))
    team_of = info['team'].to_dict()
    btn = lambda label, kind, o, i, cls='tp-cmp', **at: html.Button(
        label, id={'type': kind, 'out': int(o), 'in': int(i), **at}, n_clicks=0, className=cls)

    # --- This week: the only part that needs acting on
    now, later = plan['weeks'][0], plan['weeks'][1:]
    if now['in']:
        cost = (f"Costs {HIT_COST * now['hits']} points." if now['hits'] else
                f"Uses {len(now['in'])} of your {now['ft_before']} free transfer{'s' if now['ft_before'] != 1 else ''}.")
        body = []
        for o, i in pairs(now):
            runs = ", ".join(fx.get(team_of.get(i), {}).get(g, 'no match') for g in gws)
            body.append(html.Div([
                html.Div(f"Sell {name.get(o, o)}, buy {name.get(i, i)}", className='t'),
                html.P(f"{name.get(i, i)} projects {proj.loc[i, gws].sum():.1f} points over {span}, against "
                       f"{proj.loc[o, gws].sum() if o in proj.index else 0:.1f} for {name.get(o, o)}."),
                html.P(f"{club.get(i, '')}: {runs}. You get £{sell.get(o, price(o)):.1f}m and pay £{price(i):.1f}m."
                       + (f" Owned by {own_share.get(int(i), 0) * 100:.0f}% of {own_src}." if weights else ""),
                       style={'color': COLORS['text_light']}),
                html.Div([btn("Compare them", 'tp-compare', o, i), btn("I've made this transfer", 'tp-apply', o, i, at='tp')],
                         className='btns'),
            ], className='tpn-mv'))
        body.append(html.P(f"{cost} £{now['bank']:.1f}m left in the bank.", style={'marginTop': '12px',
                                                                                    'fontWeight': '600'}))
    else:
        title, why = no_transfer_reason(now, max_hits)
        body = [html.Div(title, className='t'), html.P(why)]
    cap = name.get(now['captain'], '-')
    this_week = html.Div([
        html.Div(f"This week, GW{now['gw']}", className='k'), *body,
        html.P([html.B(f"Captain {cap}"), f". Your best XI projects {now['points']:.1f} points."]),
    ], className='tpn-now' + (' act' if now['in'] else ''))

    # --- Later weeks, one line each
    rows = []
    for w in later:
        if w['in']:
            what = []
            for o, i in pairs(w):
                what.append(html.Div([html.Span(name.get(o, o)), " → ", html.B(name.get(i, i)),
                                      f" (£{price(i):.1f}m)"]))
            free = len(w['in']) - w['hits']
            sub = (f"{free} free transfer{'s' if free != 1 else ''}" if free else '')
            sub += (' and ' if free and w['hits'] else '') + (f"a {HIT_COST * w['hits']}-point hit" if w['hits'] else '')
        else:
            what = ["No transfer"]
            sub = f"{min(w['ft_before'] + 1, MAX_FREE_TRANSFERS)} free the week after"
        if w['captain'] != now['captain']:
            sub += f", captain {name.get(w['captain'], '-')}"
        rows.append(html.Div([
            html.Span(f"GW{w['gw']}", className='gw'),
            html.Div([*what, html.Small(sub)], className='w'),
            html.Span(f"{w['points']:.1f} pts", className='pt'),
        ], className='tpn-row'))

    if n_moves:
        total = html.P([html.B(f"{gain:+.1f} points"), f" over {span} if you follow the whole plan, compared with "
                        "making no transfers" + (f" (hits included: {HIT_COST * total_hits} points)." if total_hits
                                                 else ".")], className='tpn-total')
    else:
        total = html.P(f"No transfer in {span} beats the team you have.", className='tpn-total')
    limits, ft = [], q['ft']
    if not ft['auto']:
        limits.append(f"Uses the {ft['start']} free transfer{'s' if ft['start'] != 1 else ''} you set for "
                      f"GW{gws[0]} under More options, not FPL's record.")
    if ft['made']:
        limits.append(f"Counts the {ft['made']} transfer{'s' if ft['made'] != 1 else ''} you've added for GW{gws[0]}.")
    if weights:
        limits.append((f"Between close buys, prefers players {own_src} " +
                       ("don't own." if q['mode'] == 'chase' else "own.")))
    if keep_ids:
        limits.append("Never selling " + ", ".join(name.get(i, '?') for i in keep_ids) + ".")
    if avoid_ids:
        limits.append("Never buying " + ", ".join(name.get(i, '?') for i in avoid_ids) + ".")
    caveat = html.Details([
        html.Summary("How the plan works"),
        html.P("It searches for the set of transfers that gives your best XI and captain the most projected points "
               "over these weeks. Later weeks count a little less because they're less certain, and a free transfer "
               f"still in hand at the end is worth {PLANNER_FT_VALUE:g} points. Projections aren't exact, so a transfer "
               f"also has to gain {PLANNER_MOVE_MIN:g} points more than that, and a hit has to pay back its "
               f"{HIT_COST} points plus {PLANNER_HIT_MARGIN:g}. It uses your selling prices and today's prices, "
               "and doesn't plan chips."),
    ], className='lab-how')
    return html.Div([
        this_week, total,
        html.P(" ".join(limits), className='tpn-sub') if limits else None,
        html.Div([html.H4("After that"),
                  html.P("Likely to change as news comes in, so plan again each week.", className='tpn-sub'),
                  html.Div(rows, style={'marginTop': '10px'})], className='tpn-later') if rows else None,
        caveat])


# Compare button on a planned move: load it into "Compare two players"
clientside_callback(
    """
    function(clicks) {
        var noUp = window.dash_clientside.no_update;
        var trig = (window.dash_clientside.callback_context.triggered || [])[0];
        if (!trig || !trig.value) { return [noUp, noUp, noUp]; }
        var id;
        try { id = JSON.parse(trig.prop_id.substring(0, trig.prop_id.lastIndexOf('.'))); }
        catch (e) { return [noUp, noUp, noUp]; }
        setTimeout(function() {
            var area = document.getElementById('content-area'), card = document.getElementById('tp-compare-card');
            if (card) { card.open = true; }
            if (area && card) { area.scrollTop += card.getBoundingClientRect().top - area.getBoundingClientRect().top - 8; }
        }, 50);
        return [id.out, id['in'], 'five'];
    }
    """,
    [Output('tp-player-out', 'value'), Output('tp-player-in', 'value'), Output('tp-horizon', 'value')],
    Input({'type': 'tp-compare', 'out': ALL, 'in': ALL}, 'n_clicks'),
    prevent_initial_call=True
)


# --- This week's transfers (My Squad) ----------------------------------------
def _pt_team(team_id):
    try:
        return int(team_id)
    except (TypeError, ValueError):
        return None


@callback(
    [Output('pt-out', 'options'), Output('pt-out', 'placeholder'), Output('pt-squad', 'data'),
     Output('pt-captain', 'options'), Output('pt-captain', 'value')],
    [Input('squad-load-btn', 'n_clicks'), Input('pending-transfers', 'modified_timestamp')],
    [State('squad-team-id-input', 'value'), State('pending-transfers', 'data')],
    prevent_initial_call=True
)
@with_pending
def pt_squad_options(n_clicks, _ts, team_id):
    """Your squad as it stands with the transfers entered so far."""
    tid = _pt_team(team_id)
    if not n_clicks or not tid:
        raise PreventUpdate
    data = get_data()
    cur = data.get('current_gw')
    pk = fetch_team_picks(tid, cur['id'], planning=True) if cur else None
    if not pk or not pk.get('picks'):
        return [], "Couldn't load that squad", None, [], None
    dfa = data.get('df', pd.DataFrame())
    ids = [int(q['element']) for q in pk['picks']]
    sq = dfa[dfa['id'].isin(ids)]
    opts = [{'label': lb, 'value': int(r.id), 'search': _player_search_text(data, r.id, lb)}
            for r in sq.sort_values(['position', 'web_name']).itertuples() for lb in [_tp_label(r)]]
    p = _pending_for(tid)
    return (opts, "Search your squad", {'team_id': tid, 'ids': ids},
            [{'label': o['label'], 'value': o['value'], 'search': o['search']} for o in opts],
            (p or {}).get('captain'))


@callback(
    [Output('pt-in', 'options'), Output('pt-in', 'placeholder')],
    Input('pt-out', 'value'),
    State('pt-squad', 'data'),
    prevent_initial_call=True
)
def pt_in_options(out_id, squad):
    if not out_id:
        return [], 'Pick the player going out first'
    data = get_data()
    dfa = data.get('df_active', pd.DataFrame())
    owned = set((squad or {}).get('ids') or [])
    hit = dfa[dfa['id'] == out_id]
    if hit.empty:
        return [], 'Pick the player going out first'
    pos = hit.iloc[0]['position']
    d = dfa[(dfa['position'] == pos) & ~dfa['id'].isin(owned)]
    d = d.assign(tp_p5=pd.to_numeric(d.get('proj_pts_5'), errors='coerce').fillna(0.0)).sort_values('tp_p5', ascending=False)
    return ([{'label': lb, 'value': int(r.id), 'search': _player_search_text(data, r.id, lb)}
             for r in d.itertuples() for lb in [_tp_label(r, r.tp_p5)]], f"Search {pos}s to buy")


@callback(
    [Output('pending-transfers', 'data'), Output('pt-msg', 'children'),
     Output('pt-out', 'value'), Output('pt-in', 'value'),
     Output('tp-apply-msg', 'children'), Output('tp-pt-out', 'value'), Output('tp-pt-in', 'value')],
    [Input('pt-add', 'n_clicks'), Input({'type': 'pt-del', 'i': ALL, 'at': ALL}, 'n_clicks'),
     Input('pt-clear', 'n_clicks'), Input('pt-captain', 'value'),
     Input({'type': 'tp-apply', 'out': ALL, 'in': ALL, 'at': ALL}, 'n_clicks'), Input('tp-pt-add', 'n_clicks')],
    [State('pt-out', 'value'), State('pt-in', 'value'), State('pending-transfers', 'data'),
     State('pt-squad', 'data'), State('squad-team-id-input', 'value'), State('tp-team-id', 'value'),
     State('tp-pt-out', 'value'), State('tp-pt-in', 'value'), State('tp-pt-squad', 'data')],
    prevent_initial_call=True
)
def pt_update(_add, _dels, _clear, captain, _applies, _tp_add, out_id, in_id, pending, squad, squad_tid, tp_tid,
              tp_out, tp_in, tp_squad):
    """One change to this week's transfers, from My squad or the Transfer
    Planner; the message and cleared boxes go back to the page it came from."""
    trig = ctx.triggered_id
    if not trig or (isinstance(trig, dict) and not (ctx.triggered[0].get('value'))):
        raise PreventUpdate                      # a button that just appeared, not a click
    at_planner = trig == 'tp-pt-add' or (isinstance(trig, dict) and
                                         (trig.get('type') == 'tp-apply' or trig.get('at') == 'tp'))
    if at_planner:
        store, msg, o, i = _pt_change(trig, None, tp_out, tp_in, pending, tp_squad, _pt_team(tp_tid))
        return store, no_update, no_update, no_update, msg, o, i
    store, msg, o, i = _pt_change(trig, captain, out_id, in_id, pending, squad, _pt_team(squad_tid) or _pt_team(tp_tid))
    return store, msg, o, i, no_update, no_update, no_update


def _pt_change(trig, captain, out_id, in_id, pending, squad, tid):
    """(pending store, message, player-out box, player-in box)."""
    data = get_data()
    gw = data.get('next_gw_num')
    from_planner = isinstance(trig, dict) and trig.get('type') == 'tp-apply'
    if not tid or not gw:
        return no_update, html.P("Enter your team ID first.", className='pt-msg'), no_update, no_update
    base = (pending if (pending and pending.get('gw') == gw and _pt_team(pending.get('team_id')) == tid)
            else {'team_id': tid, 'gw': gw, 'moves': [], 'captain': None})
    base = {**base, 'moves': [list(m) for m in base.get('moves') or []]}
    dfa = data.get('df', pd.DataFrame())
    info = dfa.set_index('id') if not dfa.empty else pd.DataFrame()
    nm = lambda i: info.at[i, 'web_name'] if i in info.index else str(i)
    msg = None

    if trig == 'pt-captain':
        if (captain or None) == (base.get('captain') or None):
            raise PreventUpdate
        base['captain'] = captain or None
        msg = f"Captain set to {nm(captain)}." if captain else "Captain change removed."
        return base, html.P(msg, className='pt-msg'), no_update, no_update
    if trig == 'pt-clear':
        return ({'team_id': tid, 'gw': gw, 'moves': [], 'captain': None},
                html.P("Cleared. Pages use your team as FPL shows it.", className='pt-msg'), None, None)
    if isinstance(trig, dict) and trig.get('type') == 'pt-del':
        k = int(trig['i'])
        if 0 <= k < len(base['moves']):
            o, i = base['moves'].pop(k)
            # Later moves that relied on this one (selling the player it brought
            # in, or buying back the one it sold) no longer make sense
            later = base['moves'][k:]
            keep = [m for m in later if m[0] != i and m[1] != o]
            dropped = len(later) - len(keep)
            base['moves'] = base['moves'][:k] + keep
            ins = {m[1] for m in base['moves']}
            if base.get('captain') and base['captain'] in (i,) and base['captain'] not in ins:
                base['captain'] = None
            msg = f"Removed {nm(o)} → {nm(i)}." + (f" Also removed {dropped} later transfer"
                                                   f"{'s' if dropped != 1 else ''} that depended on it."
                                                   if dropped else "")
        return base, html.P(msg, className='pt-msg'), no_update, no_update

    if from_planner:
        out_id, in_id = int(trig['out']), int(trig['in'])
    if not out_id or not in_id:
        return no_update, html.P("Pick a player out and a player in.", className='pt-msg'), no_update, no_update
    owned = list((squad or {}).get('ids') or []) if (squad or {}).get('team_id') == tid else []
    if from_planner and not owned:
        owned = None                              # planner works from its own loaded squad
    if owned is not None:
        if out_id not in owned:
            return no_update, html.P(f"{nm(out_id)} isn't in your squad.", className='pt-msg'), no_update, no_update
        if in_id in owned:
            return no_update, html.P(f"{nm(in_id)} is already in your squad.", className='pt-msg'), no_update, no_update
        clubs = Counter(info.at[i, 'team'] for i in owned if i in info.index and i != out_id)
        club = info.at[in_id, 'team'] if in_id in info.index else None
        if club is not None and clubs.get(club, 0) >= 3:
            return (no_update, html.P(f"That would be four players from {info.at[in_id, 'team_name']}; FPL allows "
                                      f"three.", className='pt-msg'), no_update, no_update)
    if [out_id, in_id] in base['moves']:
        raise PreventUpdate
    base['moves'].append([int(out_id), int(in_id)])
    return (base, html.P(f"Added {nm(out_id)} → {nm(in_id)}. Every page now uses your updated team.",
                         className='pt-msg'), None, None)


@callback(
    [Output('pt-list', 'children'), Output('tp-pt-list', 'children')],
    [Input('pending-transfers', 'data'), Input('saved-team-id', 'data')],
)
def pt_lists(pending, team_id):
    return _pt_list(pending, team_id, 'sq'), _pt_list(pending, team_id, 'tp')


def _pt_list(pending, team_id, at):
    data = get_data()
    if not pending or pending.get('gw') != data.get('next_gw_num') or not pending.get('moves'):
        return None
    dfa = data.get('df', pd.DataFrame())
    info = dfa.set_index('id') if not dfa.empty else pd.DataFrame()
    get = lambda i, c, d=None: info.at[i, c] if i in info.index else d
    rows = []
    for k, (o, i) in enumerate(pending['moves']):
        po, pi = float(get(o, 'price', 0) or 0), float(get(i, 'price', 0) or 0)
        rows.append(html.Div([
            html.Div([html.Span(get(o, 'web_name', o), className='o'), " → ",
                      html.Span(get(i, 'web_name', i), className='i'),
                      html.Span(f"  £{po:.1f}m → £{pi:.1f}m", style={'color': COLORS['text_light']})]),
            html.Button("×", id={'type': 'pt-del', 'i': k, 'at': at}, n_clicks=0, className='pt-del',
                        **{'aria-label': f"Remove {get(o, 'web_name', o)} to {get(i, 'web_name', i)}"}),
        ], className='pt-row'))
    other = _pt_team(pending.get('team_id')) != _pt_team(team_id) and _pt_team(team_id)
    return html.Div([
        *rows,
        html.P("These are for a different team ID from the one above, so they aren't being used.",
               className='tp-hint', style={'marginTop': '10px'}) if other else None,
    ], style={'marginTop': '12px'})




@callback(
    [Output('dd-content', 'children'), Output('advice-log', 'data')],
    [Input('dd-load-btn', 'n_clicks'), Input('pending-transfers', 'modified_timestamp')],
    [State('dd-team-id', 'value'), *PLAN_SETTINGS, State('advice-log', 'data'), State('pending-transfers', 'data')],
    prevent_initial_call=True
)
@with_pending
def week_sheet_view(n_clicks, _ts, team_id, *rest):
    *settings, store = rest
    if not n_clicks:
        raise PreventUpdate                 # no instructions on screen yet
    out, entry = week_sheet(team_id, settings, store)
    if not entry:
        return out, no_update
    tid = str(int(team_id))
    return out, {**(store or {}), tid: {**((store or {}).get(tid) or {}), str(entry['gw']): entry}}


@callback(
    Output('dd-record', 'children'),
    [Input('visit-deadline', 'data'), Input('advice-log', 'data'), Input('saved-team-id', 'data')],
    prevent_initial_call=True
)
def week_record_view(visit, store, team_id):
    _need_visit(visit)
    return advice_record(team_id, store) if team_id else None


@callback(
    Output('pa-result', 'children'),
    Input('pa-load-btn', 'n_clicks'),
    [State('pa-team-id', 'value'), State('pending-transfers', 'data')],
    prevent_initial_call=True
)
@with_pending
def check_price_alerts_view(n_clicks, team_id):
    return check_price_alerts(n_clicks, team_id)


@callback(
    Output('my-squad-content', 'children'),
    [Input('squad-load-btn', 'n_clicks'), Input('pending-transfers', 'modified_timestamp')],
    [State('squad-team-id-input', 'value'), *PLAN_SETTINGS, State('pending-transfers', 'data')],
    prevent_initial_call=True
)
@with_pending
def load_my_squad_view(n_clicks, _ts, team_id, *settings):
    if ctx.triggered_id == 'pending-transfers' and not n_clicks:
        raise PreventUpdate          # squad not loaded yet: nothing to refresh
    plan = None
    if team_id:
        try:
            plan = solve_plan(get_data(), team_id, *settings)
        except Exception as e:
            print(f"  My squad: plan unavailable (non-fatal): {e}")
    out = load_my_squad(n_clicks, team_id, plan)
    note = pending_note_for(team_id)
    return html.Div([note, out]) if note else out


@callback(
    Output('cp-content', 'children'),
    Input('cp-load-btn', 'n_clicks'),
    [State('cp-team-id', 'value'), State('cp-horizon', 'value'),
     State('cp-league-id', 'value'), State('pending-transfers', 'data')],
    prevent_initial_call=True
)
@with_pending
def analyse_chip_windows_view(n_clicks, team_id, horizon, league_id):
    out = analyse_chip_windows(n_clicks, team_id, horizon, league_id)
    note = pending_note_for(team_id)
    return html.Div([note, out]) if note else out


@callback(
    Output('tp-plan-result', 'children'),
    [Input('tp-plan-btn', 'n_clicks'), Input('pending-transfers', 'modified_timestamp')],
    [State('tp-team-id', 'value'), *PLAN_SETTINGS, State('pending-transfers', 'data')],
    prevent_initial_call=True
)
@with_pending
def run_transfer_plan_view(n_clicks, _ts, team_id, free_transfers, n_gws, max_hits, mode, league_id, keep_ids,
                           avoid_ids):
    if not n_clicks:
        raise PreventUpdate                 # nothing planned yet: no need to redo it for a changed team
    return run_transfer_plan(n_clicks, team_id, free_transfers, n_gws, max_hits, mode or 'auto', league_id,
                             keep_ids or [], avoid_ids or [])


# Team ID: typed once, remembered on this device, filled in everywhere.
# Every box only feeds its page when a button is pressed (by you, or by
# AUTO_LOAD below when a page opens), so filling them in never sets anything off.
TEAM_ID_INPUTS = ['squad-team-id-input', 'tp-team-id', 'cp-team-id', 'dd-team-id', 'pa-team-id', 'rv-my-id',
                  'mr-team-id', 'home-team-id']
LEAGUE_ID_INPUTS = ['dd-league-id', 'tp-league', 'home-league-id']      # (Rivals and Chip planner can look at any league)
_ID_SYNC_JS = """
    function() {
        var args = Array.prototype.slice.call(arguments);
        var ids = %s, allowBlank = %s, saved = args[args.length - 1];
        var noUp = window.dash_clientside.no_update;
        var trig = (window.dash_clientside.callback_context.triggered || []);
        var one = trig.length === 1 ? trig[0].prop_id.split('.')[0] : null;
        var ok = function(v) { return v !== null && v !== undefined && v !== '' && Number(v) > 0; };
        var out = ids.map(function() { return noUp; });
        var k = ids.indexOf(one);
        if (k !== -1) {
            // Typed in one box: copy to the others and remember it
            var v = args[k];
            if (!ok(v)) {
                if (!allowBlank) { out.push(noUp); return out; }
                v = null;
            }
            out = ids.map(function(_, j) { return j === k || args[j] === v ? noUp : v; });
            out.push(v === saved ? noUp : v);
            return out;
        }
        // Page load (or the saved value arriving): fill any empty box
        if (ok(saved)) {
            out = ids.map(function(_, j) { return ok(args[j]) ? noUp : saved; });
        }
        out.push(noUp);
        return out;
    }
    """
for _ids, _store, _blank in ((TEAM_ID_INPUTS, 'saved-team-id', False), (LEAGUE_ID_INPUTS, 'saved-league-id', True)):
    clientside_callback(
        _ID_SYNC_JS % (json.dumps(_ids), json.dumps(_blank)),
        [Output(i, 'value') for i in _ids] + [Output(_store, 'data')],
        [Input(i, 'value') for i in _ids] + [Input(_store, 'data')],
    )


# --- Pages that load themselves ---
# Once the app knows your team (and league), opening one of these presses its
# button for you: once per visit to fresh data, or after your team or league
# changes. Typing an ID never sets it off; the button does.
# {page: (button, needs a league)}
AUTO_LOAD = {'my-squad': ('squad-load-btn', False), 'deadline': ('dd-load-btn', False),
             'transfer-planner': ('tp-plan-btn', False), 'rivals': ('rv-load-btn', True)}
clientside_callback(
    """
    function(active, version, team, league, rivals) {
        var pages = %s, noUp = window.dash_clientside.no_update;
        var ok = function(v) { return v !== null && v !== undefined && v !== '' && Number(v) > 0; };
        var wants = !ok(rivals) && ok(league);          // Rivals starts on the league you're trying to win
        var known = function(p) { return ok(team) && (!pages[p][1] || ok(league) || ok(rivals)); };
        var typing = document.activeElement && document.activeElement.type === 'number'
                     && document.activeElement.id !== 'tp-team-id';
        if (!typing) {
            Object.keys(pages).forEach(function(p) {
                var bar = document.getElementById('idbar-' + p);
                if (bar) { bar.open = !known(p); }
            });
        }
        if (pages[active] && version && known(active) && !typing) {
            setTimeout(function() {
                var box = document.getElementById('rv-league-id'), btn = document.getElementById(pages[active][0]);
                var lg = pages[active][1] ? (box ? box.value : '') : league;
                var sign = [team, lg, String(version).split('-').slice(0, 2).join('-')].join('|');
                window.__fplLoaded = window.__fplLoaded || {};
                if (!btn || (pages[active][1] && !ok(lg)) || window.__fplLoaded[active] === sign) { return; }
                window.__fplLoaded[active] = sign;
                window.__fplAuto = true;
                btn.click();
                window.__fplAuto = false;
            }, 80);
        }
        return [wants ? league : noUp, noUp];
    }
    """ % json.dumps(AUTO_LOAD),
    [Output('rv-league-id', 'value', allow_duplicate=True), Output('auto-loaded', 'data')],
    [Input('active-page', 'data'), Input('data-version', 'data'), Input('saved-team-id', 'data'),
     Input('saved-league-id', 'data')],
    State('rv-league-id', 'value'), prevent_initial_call='initial_duplicate',
)

# Pressing a button yourself folds its ID boxes away and, on the Transfer
# planner, goes back up to the answer
clientside_callback(
    """
    function() {
        var pages = %s, trig = (window.dash_clientside.callback_context.triggered || [])[0];
        if (trig && trig.value && !window.__fplAuto) {
            var btn = trig.prop_id.split('.')[0];
            Object.keys(pages).forEach(function(p) {
                var bar = document.getElementById('idbar-' + p);
                if (pages[p][0] === btn && bar) {
                    var boxes = Array.prototype.slice.call(bar.querySelectorAll('input'));
                    if (boxes.length && boxes[0].value) { bar.open = false; }
                }
            });
            var area = document.getElementById('content-area');
            if (btn === 'tp-plan-btn' && area) { area.scrollTo({top: 0, behavior: 'smooth'}); }
        }
        return window.dash_clientside.no_update;
    }
    """ % json.dumps(AUTO_LOAD),
    Output('auto-loaded', 'data', allow_duplicate=True),
    [Input(b, 'n_clicks') for b, _ in AUTO_LOAD.values()], prevent_initial_call=True,
)

clientside_callback(
    """
    function(n) {
        var area = document.getElementById('content-area'), to = document.getElementById('tp-made');
        if (n && area && to) {
            area.scrollTo({top: area.scrollTop + to.getBoundingClientRect().top - area.getBoundingClientRect().top - 16, behavior: 'smooth'});
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output('auto-loaded', 'data', allow_duplicate=True), Input('tp-made-jump', 'n_clicks'), prevent_initial_call=True,
)


@callback(
    [Output(f'who-{p}', 'children') for p in ('my-squad', 'deadline', 'transfer-planner', 'rivals')],
    [Input('active-page', 'data'), Input('saved-team-id', 'data'), Input('saved-league-id', 'data'),
     Input('rv-load-btn', 'n_clicks')],
    State('rv-league-id', 'value'),
)
def who_for(active, team_id, league_id, _n, rival_league):
    """Whose team, and which league, each of those pages is for."""
    if active not in AUTO_LOAD:
        raise PreventUpdate
    if not team_id:
        return ["Your team"] * 3 + ["Your league"]
    team = (my_entry(team_id) or {}).get('name') or f"Team {team_id}"
    names = {g['id']: g['name'] for g in my_leagues(team_id)}
    league = lambda i: names.get(int(i), f"League {i}")
    aim = [html.B(team), f", aiming to win {league(league_id)}"] if league_id else [html.B(team)]
    looking = rival_league or league_id
    return [html.B(team)], aim, aim, [html.B(league(looking)), f", for {team}"] if looking else [html.B(team)]


# Captain picks and Projections mark your players. This changes only when your
# team, league or transfers have, so opening either page draws it once.
clientside_callback(
    """
    function(active, team, league, ts, now) {
        if (active !== 'captain' && active !== 'projections') { return window.dash_clientside.no_update; }
        var key = [team || '', league || '', ts || ''].join('|');
        return key === now ? window.dash_clientside.no_update : key;
    }
    """,
    Output('mine-key', 'data'),
    [Input('active-page', 'data'), Input('saved-team-id', 'data'), Input('saved-league-id', 'data'),
     Input('pending-transfers', 'modified_timestamp')],
    State('mine-key', 'data'),
)


# =============================================================================
# CHIP PLANNER CALLBACK
# =============================================================================

def double_blank_weeks(fixtures_data, teams_df, from_gw):
    """Doubles (a team plays twice) and blanks (a team doesn't play) from
    GW from_gw to the end, straight from FPL's fixture list, so they show as
    soon as FPL schedules them. Returns ({gw: {'double': [team ids],
    'blank': [team ids]}}, number of matches not yet given a gameweek)."""
    teams = [int(t) for t in teams_df['id']] if teams_df is not None and not teams_df.empty else []
    counts, unscheduled = {}, 0
    for f in fixtures_data or []:
        ev = f.get('event')
        if ev is None:
            if not f.get('finished'):
                unscheduled += 1
            continue
        if int(ev) < from_gw:
            continue
        c = counts.setdefault(int(ev), {})
        for t in (f.get('team_h'), f.get('team_a')):
            if t is not None:
                c[int(t)] = c.get(int(t), 0) + 1
    out = {}
    for gw in sorted(counts):
        c = counts[gw]
        dbl = [t for t in teams if c.get(t, 0) >= 2]
        blk = [t for t in teams if c.get(t, 0) == 0]
        if dbl or blk:
            out[gw] = {'double': dbl, 'blank': blk}
    return out, unscheduled


def analyse_chip_windows(n_clicks, team_id, horizon, league_id, plans_only=False):
    if not team_id:
        return html.Div([html.P("Enter your FPL team ID above.", className='tp-hint',
                                style={'textAlign': 'center'})], style=CARD_STYLE)

    data = get_data()
    current_gw_info = data.get('current_gw')
    if not current_gw_info:
        target = data.get('next_gw_num', 1)
        return html.Div([html.Div([
            html.P(f"The season hasn't started \u2014 squads (and therefore chip planning) "
                   f"become available after the GW{target} deadline.",
                   style={'color': COLORS['text_light'], 'fontWeight': '600',
                          'textAlign': 'center', 'padding': '40px 0'})
        ], style=CARD_STYLE)])

    gw_num = current_gw_info['id']
    picks_data = fetch_team_picks(int(team_id), gw_num, planning=True)
    if not picks_data or 'picks' not in picks_data:
        return html.Div([html.Div([
            html.P("Could not load your squad \u2014 check the team ID.",
                   style={'color': COLORS['danger_text'], 'fontWeight': '600'})
        ], style=CARD_STYLE)])

    squad_ids = [pk['element'] for pk in picks_data['picks']]
    dfa = data.get('df_active', pd.DataFrame())
    squad = dfa[dfa['id'].isin(squad_ids)].copy()
    missing = len(squad_ids) - len(squad)

    if squad.empty:
        return html.Div([html.P("No projection data found for this squad.",
                                style={'color': COLORS['danger_text']})], style=CARD_STYLE)

    # Neutral per-match base in parts: precomputed in the refresh (falls
    # back to a fresh engine run if the columns predate this feature)
    if not (all(c in squad.columns for c in NB_PARTS) and squad['nb_other'].notna().any()):
        # (parts are priced as fully available; weekly availability is
        # applied per gameweek below)
        _parts = {}
        compute_expected_points(squad, gw_elapsed=max(gw_num, 1),
                                priors=data.get('last_season_priors', {}), components_out=_parts)
        for c in NB_PARTS:
            squad[c] = _parts[c].values

    fixtures_data = data.get('fixtures_data', [])
    teams_df = data.get('teams_df', pd.DataFrame())
    horizon = int(horizon or 8)
    future_gws = [g for g in range(gw_num + 1, gw_num + 1 + horizon) if g <= 38]
    if not future_gws:
        return html.Div([html.P("No future gameweeks left this season.",
                                style={'color': COLORS['text_light']})], style=CARD_STYLE)

    gw_lookup = build_gw_fixture_lookup(fixtures_data, teams_df, future_gws,
                                        xg_ledger=data.get('xg_ledger'),
                                        odds_lambdas=data.get('odds_lambdas'),
                                        ratings=data.get('team_ratings'))

    # --- Free Hit needs a priced pool and a budget -----------------------
    # Budget is squad selling value + bank, NOT £100m — the Free Hit team is
    # built with the money you actually have.
    _eh = (picks_data or {}).get('entry_history') or {}
    fh_budget = (float(_eh.get('value', 1000)) + float(_eh.get('bank', 0))) / 10.0
    fh_pool = dfa[dfa['position'].notna() & dfa['price'].notna()].copy()
    if not (all(c in fh_pool.columns for c in NB_PARTS) and fh_pool['nb_other'].notna().any()):
        fh_pool = fh_pool.iloc[0:0]

    _team_short = (dict(zip(teams_df['id'], teams_df['short_name']))
                   if not teams_df.empty and 'short_name' in teams_df.columns else {})
    squad_id_set = set(int(i) for i in squad_ids)

    has_lam = 'xgi_lam_neutral' in squad.columns
    rows = []
    for g in future_gws:
        players = []
        blanks = 0
        for r in squad.itertuples():
            info = gw_lookup.get(g, {}).get(r.team, {})
            _wc = avail_col_for_week(g - gw_num)
            proj = project_player_gw({c: getattr(r, c) for c in NB_PARTS},
                                     r.position, r.team, gw_lookup.get(g, {}),
                                     avail=(getattr(r, _wc, 1.0) if _wc else 1.0))
            if proj == 0:
                blanks += 1
            # Ceiling in THIS gameweek: Poisson P(2+ involvements) with the
            # neutral xGI rate scaled by this fixture's player multiplier and
            # fixture count. Triple Captain multiplies a hoped-for haul, not
            # an average — so the TC pick is scored on EV x ceiling, which
            # is how an explosive striker at home to a promoted side beats a
            # steady accumulator whose mean is marginally higher.
            lam_n = float(getattr(r, 'xgi_lam_neutral', 0) or 0) if has_lam else 0.0
            env = float(np.clip(info.get('fix_mult', 1.0) or 1.0, *ATT_ENV_CLIP))
            lam_g = max(lam_n * env * max(info.get('count', 0), 0), 0.0)
            p_haul = float(1 - np.exp(-lam_g) * (1 + lam_g)) if lam_g > 0 else 0.0
            tc_score = proj * (0.6 + 0.8 * p_haul)
            players.append({'id': int(r.id), 'price': float(getattr(r, 'price', 0) or 0),
                            'name': r.web_name, 'position': r.position, 'proj': proj,
                            'team_id': r.team, 'haul': round(p_haul * 100, 1),
                            'tc_score': round(tc_score, 2)})
        xi, bench = pick_best_xi(players)
        xi_total = sum(p['proj'] for p in xi)
        bench_total = sum(p['proj'] for p in bench)

        # Bench Boost: the four bench players' projected points
        bb_value = round(bench_total, 1)

        # Free Hit's TRUE value: best XI money can buy this GW, minus the XI
        # you'd have fielded. Positive on blanks (your side is broken) AND on
        # doubles (the pool is better than what you own) — the old blank
        # count could only ever see the first case.
        fh_best, fh_xi, fh_meta = 0.0, [], {}
        if not fh_pool.empty:
            fh_pool['proj_gw'] = project_pool_for_gw(fh_pool, gw_lookup.get(g, {}),
                                                     avail_col_for_week(g - gw_num))
            fh_best, fh_xi, fh_meta = optimise_free_hit_xi(fh_pool, fh_budget)
        fh_delta = round(max(fh_best - xi_total, 0.0), 1)
        # Keep the actual XI, not just the total — the whole point of a Free
        # Hit recommendation is knowing WHO you'd be fielding, and which of
        # them you already own (if most of them, transfers may do the job
        # without spending the chip).
        _pos_rank = {'GKP': 0, 'DEF': 1, 'MID': 2, 'FWD': 3}
        fh_detail = [{
            'id': int(pk['id']), 'name': pk['web_name'], 'position': pk['position'],
            'team': _team_short.get(pk['team'], ''),
            'price': round(float(pk['price']), 1),
            'proj': round(float(pk['proj_gw']), 1),
            'owned': 'yes' if int(pk['id']) in squad_id_set else '',
        } for pk in sorted(fh_xi, key=lambda q: (_pos_rank.get(q['position'], 9),
                                                 -q['proj_gw']))]

        with_fixture = len(players) - blanks
        by_tc = sorted(players, key=lambda p: -p['tc_score'])
        best = by_tc[0]
        runner = by_tc[1] if len(by_tc) > 1 else None
        _binfo = gw_lookup.get(g, {}).get(best.get('team_id'), {})
        rows.append({
            'gw': g, 'xi': round(xi_total, 1), 'bench': round(bench_total, 1),
            'squad_total': round(xi_total + bench_total, 1),
            'bb_value': bb_value,
            'bench_players': [(q['name'], q['proj']) for q in sorted(bench, key=lambda q: -q['proj'])],
            'fh_best': fh_best, 'fh_delta': fh_delta, 'fh_detail': fh_detail,
            'fh_spend': fh_meta.get('xi_spend', round(sum(d['price'] for d in fh_detail), 1)),
            'fh_reserve': fh_meta.get('bench_reserve', 0.0),
            'fh_formation': fh_meta.get('formation', ''),
            'fh_formation_table': fh_meta.get('formation_table', []),
            'fh_margin': fh_meta.get('margin', 0.0),
            'fh_owned': sum(1 for d in fh_detail if d['owned']),
            'tc_name': best['name'], 'tc_pts': round(best['proj'], 1),
            'tc_haul': best['haul'], 'tc_score': best['tc_score'],
            'tc_alt': (f"{runner['name']} ({runner['haul']:.0f}%)" if runner else ''),
            'tc_opp': _binfo.get('opp', ''),
            'tc_env': _binfo.get('fix_mult', 1.0),
            'blanks': blanks, 'with_fixture': with_fixture, 'players': players,
        })

    import statistics as _stats
    first_gw = future_gws[0]

    # --- Your chips. FPL gives two sets a season (e.g. GW1-19 and GW20-38),
    # each chip once per set; the windows come from FPL's own data.
    chip_names = {'wildcard': 'Wildcard', 'freehit': 'Free Hit', 'bboost': 'Bench Boost', '3xc': 'Triple Captain'}
    order = ('bboost', '3xc', 'freehit', 'wildcard')
    all_win = {}
    for c in (data.get('bootstrap_data') or {}).get('chips') or []:
        nm, se, ee = c.get('name'), c.get('start_event'), c.get('stop_event')
        if nm in chip_names and se and ee:
            all_win.setdefault(nm, set()).add((int(se), int(ee)))
    for k in chip_names:
        all_win[k] = sorted(all_win.get(k) or {(1, 19), (20, 38)})
    try:
        my_used = fetch_entry_chips(int(team_id)) or []
    except Exception:
        my_used = []
    sets = []          # the current set first, then the next one (if any)
    for n in range(2):
        st = {}
        for k in chip_names:
            wins = [w for w in all_win[k] if w[1] >= first_gw]
            if len(wins) <= n:
                continue
            lo, hi = wins[n]
            played = [u for u in my_used if u.get('name') == k and lo <= (u.get('event') or 0) <= hi]
            st[k] = {'lo': lo, 'hi': hi, 'used': played[-1]['event'] if played else None,
                     'gws': [g for g in future_gws if lo <= g <= hi]}
        if st:
            sets.append(st)

    # Free Hit is judged on its EXCESS over the typical week: the best XI in
    # the game beats yours by a similar margin every week just for being the
    # best XI, so only the excess is something the chip buys.
    _fh_baseline = _stats.median(r['fh_delta'] for r in rows)
    for _r in rows:
        _r['fh_excess'] = round(_r['fh_delta'] - _fh_baseline, 1)

    def pick(st, key, score):
        """Best and next-best gameweek for a chip, within this set's window."""
        if key not in st or st[key]['used']:
            return None, None
        cand = sorted((r for r in rows if r['gw'] in st[key]['gws']), key=lambda r: -score(r))
        return (cand[0] if cand else None), (cand[1] if len(cand) > 1 else None)

    plans = []
    for st in sets:
        bb, tc, fh = (pick(st, 'bboost', lambda r: r['bb_value']), pick(st, '3xc', lambda r: r['tc_score']),
                      pick(st, 'freehit', lambda r: r['fh_excess']))
        plans.append({'st': st, 'bb': bb, 'tc': tc, 'fh': fh,
                      'fh_worth': bool(fh[0] and fh[0]['fh_excess'] >= 4.0)})

    league_chips, league_name_note, n_rivals_chips = None, '', 0
    chip_matrix_rows, my_league_rank, managers_above = [], None, []
    if league_id and team_id:
        try:
            _lname, _entries = fetch_league_standings(int(league_id))
            _me = next((e for e in _entries if e['entry'] == int(team_id)), None)
            my_league_rank = _me['rank'] if _me else None
            _rivals = [e for e in _entries if e['entry'] != int(team_id)]
            if _rivals:
                _snaps = {}
                with ThreadPoolExecutor(max_workers=8) as _ex:
                    _futs = {_ex.submit(fetch_entry_chips, e['entry']): e['entry']
                             for e in _entries}
                    for _f in as_completed(_futs):
                        _snaps[_futs[_f]] = {'chips_used': _f.result()}
                _summ, _matrix = summarise_league_chips(
                    _snaps, _rivals, get_data().get('bootstrap_data'),
                    gw_num, my_id=None)
                league_chips = {r['chip']: r for r in _summ}
                n_rivals_chips = len(_rivals)
                league_name_note = _lname

                # Full matrix INCLUDING you, so the table reads as a league
                _, chip_matrix_rows = summarise_league_chips(
                    _snaps, _entries, get_data().get('bootstrap_data'),
                    gw_num, my_id=int(team_id))
                chip_matrix_rows.sort(key=lambda r: r['rank'])
                # The managers you are CHASING — the only ones whose chips can
                # cost you a place. Rivals below you are a protect problem, not
                # a chase one, and averaging them together hides both.
                if my_league_rank:
                    managers_above = [r for r in chip_matrix_rows
                                      if r['rank'] < my_league_rank]
        except Exception as _e:
            print(f"  league chip check failed: {_e}")


    def rivals_line(key):
        label = chip_names[key]
        if not league_chips or label not in league_chips or not n_rivals_chips:
            return None
        text = f"{league_chips[label]['spent']} of {n_rivals_chips} league rivals have used theirs"
        if managers_above:
            gone = sum(1 for r in managers_above if r.get(key) != 'held')
            text += f"; {gone} of the {len(managers_above)} above you"
        return html.Div(text + ".", className='cp-meta')

    def when(g):
        return "this week" if g == first_gw else f"GW{g}"

    # --- Double and blank gameweeks for the rest of the season
    dbw, unscheduled = double_blank_weeks(fixtures_data, teams_df, first_gw)
    squad_team = {int(r.id): int(r.team) for r in squad.itertuples()}
    my_teams = list(squad_team.values())
    tname = lambda ids: ', '.join(_team_short.get(t, str(t)) for t in ids)

    # Doubles in each set's window. In a later set with none in view, the
    # Bench Boost and Wildcard are held for the big double rather than
    # placed on a single week months away.
    for i, p in enumerate(plans):
        lo = min(v['lo'] for v in p['st'].values())
        hi = max(v['hi'] for v in p['st'].values())
        dbl = [g for g in sorted(dbw) if lo <= g <= hi and dbw[g]['double']]
        p['lo'], p['hi'] = lo, hi
        p['doubles'] = [g for g in dbl if g in future_gws]
        p['doubles_later'] = [g for g in dbl if g not in future_gws]
        # (only for a set running to the end of the season with weeks to spare:
        # chips that expire mid-season, or late in the season, go on the best week)
        p['big_doubles'] = [g for g in p['doubles'] if len(dbw[g]['double']) >= BIG_DOUBLE_TEAMS]
        p['await_double'] = hi >= 38 and not p['big_doubles'] and 38 - first_gw >= 8
        p['bb_single'] = p['bb'][0]

    # --- Wildcard: best squad for a 6-week window, built for a Bench Boost the
    # week after where that's possible. This set: the next few weeks. A later
    # set: the week before each double, so the new squad is built for it.
    loaded = None
    for i, p in enumerate(plans):
        p['wc'] = []
        wcs, bbs = p['st'].get('wildcard'), p['st'].get('bboost')
        if not wcs or wcs['used'] or not wcs['gws']:
            continue
        if p['await_double']:
            continue
        bb_ok = set(bbs['gws']) if bbs and not bbs['used'] else set()
        biggest = sorted(p['doubles'], key=lambda g: -len(dbw[g]['double']))
        before_double = [g - 1 for g in biggest if g - 1 in wcs['gws']][:3]
        cands = sorted(set((wcs['gws'][:4] if i == 0 else []) + before_double))
        if not cands:
            continue
        if loaded is None:
            loaded = _load_entry_squad(team_id, data)
        if isinstance(loaded, str):
            continue
        sq_ids, sell_p, bank_p, _cur = loaded
        try:
            p['wc'] = analyse_wildcard(data, sq_ids, sell_p, bank_p, cands, bb_ok, max_candidates=len(cands))
        except Exception as e:
            print(f"  Chip planner: wildcard analysis failed: {e}")

    # --- One chip a gameweek. Each chip's best week on its own can collide
    # (FPL allows only one chip a week), so a set's chips are placed together,
    # in different weeks, for the most points overall.
    for p in plans:
        st = p['st']
        avail = lambda k: k in st and not st[k]['used'] and st[k]['gws']
        in_set = lambda k: [r for r in rows if r['gw'] in st[k]['gws']]
        opts, optional = {}, set()
        if avail('bboost') and not p['await_double']:
            opts['bboost'] = {r['gw']: r['bb_value'] for r in in_set('bboost')}
        if avail('3xc'):
            opts['3xc'] = {r['gw']: r['tc_score'] for r in in_set('3xc')}
        if avail('freehit') and p['fh_worth']:
            opts['freehit'] = {r['gw']: r['fh_excess'] for r in in_set('freehit') if r['fh_excess'] >= 4.0}
            optional.add('freehit')
        # A Wildcard is only played when it's worth it: its value counts above
        # that bar, plus what its squad adds to a Bench Boost straight after.
        wc_by_gw = {r['gw']: r for r in p['wc']} if not p['await_double'] else {}
        if wc_by_gw:
            opts['wildcard'] = {g: r['gain'] - WILDCARD_WORTH for g, r in wc_by_gw.items()}
            optional.add('wildcard')

        def pair_bonus(ch, wc_by_gw=wc_by_gw, opts=opts):
            r = wc_by_gw.get(ch.get('wildcard'))
            if r and r.get('bb_week') and ch.get('bboost') == r['bb_week']:
                return max(r['bb_bench'] - opts['bboost'].get(r['bb_week'], 0.0), 0.0)
            return 0.0
        ch = assign_chip_weeks(opts, optional, pair_bonus) if opts else {}
        p['taken'] = {k: g for k, g in ch.items() if g}

        def placed(k, score):
            g = ch.get(k)
            best = next((r for r in rows if r['gw'] == g), None) if g else None
            others = set(p['taken'].values()) - {g}
            nxt = sorted((r for r in in_set(k) if r['gw'] != g and r['gw'] not in others), key=lambda r: -score(r))
            return best, (nxt[0] if nxt else None)
        if 'bboost' in opts:
            p['bb'] = placed('bboost', lambda r: r['bb_value'])
        elif p['await_double']:
            p['bb'] = (None, None)
        if '3xc' in opts:
            p['tc'] = placed('3xc', lambda r: r['tc_score'])
        if 'freehit' in opts:
            if ch.get('freehit'):
                p['fh'] = placed('freehit', lambda r: r['fh_excess'])
            else:
                p['fh_worth'] = False
        p['wc_pick'] = wc_by_gw.get(ch.get('wildcard'))
        r = p['wc_pick']
        p['wc_bb'] = r if (r and r.get('bb_week') and p['bb'][0] and p['bb'][0]['gw'] == r['bb_week']) else None

    if plans_only:          # the This week page wants the picks, not the page
        return {'first': first_gw, 'plans': plans}

    def dgw_hint(p, key, best):
        st = p['st']
        if key not in st:
            return None
        lo, hi = st[key]['lo'], st[key]['hi']
        # (not a week another chip is already placed in)
        others = {g for k, g in (p.get('taken') or {}).items() if k != key}
        d = [g for g in sorted(dbw) if lo <= g <= hi and dbw[g]['double'] and (not best or g != best['gw'])
             and g not in others]
        if key == 'bboost':   # doubles in range are already in the bench's points
            d = [g for g in d if g not in future_gws]
        if not d:
            return None
        g = d[0]
        return (f"GW{g} is a double gameweek ({tname(dbw[g]['double'])} play twice). With players from those "
                f"teams it may beat {('GW' + str(best['gw'])) if best else 'any week here'}." +
                ("" if g in future_gws else " Choose \"Rest of season\" above to include it."))

    alert_items = []
    for g in sorted(dbw):
        v = dbw[g]
        far = "" if g in future_gws else " (beyond your look-ahead)"
        if v['double']:
            n = sum(1 for t in my_teams if t in v['double'])
            alert_items.append(html.Li([html.B(f"GW{g} double: "), f"{tname(v['double'])} play twice. "
                                        f"{n} of your players {'is' if n == 1 else 'are'} in those teams.{far}"]))
        if v['blank'] and len(v['blank']) < len(_team_short or v['blank']):
            n = sum(1 for t in my_teams if t in v['blank'])
            alert_items.append(html.Li([html.B(f"GW{g} blank: "), f"{tname(v['blank'])} don't play. "
                                        f"{n} of your players {'is' if n == 1 else 'are'} affected.{far}"],
                                       className='blank'))
    if unscheduled:
        alert_items.append(html.Li(f"{unscheduled} postponed match{'es' if unscheduled != 1 else ''} not yet "
                                   "given a gameweek. Rescheduled matches usually create double gameweeks "
                                   "later on.", className='note'))
    alerts = html.Div([
        html.Div("Double and blank gameweeks", className='cp-alert-head'),
        html.Ul(alert_items) if alert_items else
        html.P("None scheduled yet. FPL adds them when matches are moved, usually from around January; "
               "this list updates on its own when they appear.", className='cp-meta'),
    ], className='cp-alerts' + (' has' if any(dbw[g]['double'] or dbw[g]['blank'] for g in dbw) else ''))

    def card(st, key, call, call_cls, value, lines, nxt=None, rivals=False, back_later=False, extra=None):
        c = st[key]
        badge, bcls = (f"Used in GW{c['used']}", 'used') if c['used'] else ("Available", 'ok')
        body = [html.Div([html.Span(chip_names[key], className='cp-name'),
                          html.Span(badge, className=f'cp-badge {bcls}')], className='cp-top')]
        if c['used']:
            body.append(html.Div("Already played in this set." +
                                 (" You get it back for the second set." if back_later else ""), className='cp-meta'))
        else:
            body.append(html.Div(call, className=f'cp-call {call_cls}'))
            if value:
                body.append(html.Div(value, className='cp-value'))
            body += [html.Div(t, className='cp-why') for t in lines if t]
            if nxt:
                body.append(html.Div(nxt, className='cp-meta'))
            body += [x for x in (extra or []) if x]
            if c['hi'] < 38 and c['hi'] >= first_gw:
                left = c['hi'] - first_gw + 1
                body.append(html.Div(f"Use by GW{c['hi']} ({left} gameweek{'s' if left != 1 else ''} left) "
                                     "or it's lost.", className='cp-meta cp-warn' if left <= 4 else 'cp-meta'))
            if rivals:
                body.append(rivals_line(key))
        return html.Div(body, className='cp-card' + (' done' if c['used'] else ''))

    def double_wait_text(p):
        """Why a set's Bench Boost and Wildcard wait for a big double."""
        later = [g for g in p['doubles_later'] if len(dbw[g]['double']) >= BIG_DOUBLE_TEAMS]
        if (p['doubles'] or p['doubles_later']) and not later:
            small = "; ".join(f"GW{g}: {tname(dbw[g]['double'])}" for g in p['doubles'] + p['doubles_later'])
            return (f"The doubles scheduled so far are small ({small} play twice), too few teams to fill a "
                    "bench. Bigger ones usually come as more matches are moved for cup ties; this updates on "
                    "its own.")
        if later:
            g = later[0]
            return (f"GW{g} is a double gameweek ({tname(dbw[g]['double'])} play twice). Choose \"Rest of "
                    "season\" above to plan around it.")
        return (f"No double gameweeks are scheduled in GW{p['lo']}–GW{p['hi']} yet. FPL adds them when "
                "matches are moved for cup ties, usually from around January, and this updates on its own.")

    def wildcard_card(st, p, first, back):
        res, chosen = p['wc'], p.get('wc_pick')
        best = chosen or max(res, key=lambda r: r['gain'])
        span = f"GW{best['gws'][0]}–GW{best['gws'][-1]}"
        combo = p.get('wc_bb')
        if chosen:
            lines = [f"Changes {best['changes']} of your 15; the squad costs £{best['spend']:.1f}m of your "
                     f"£{best['budget']:.1f}m. Compared with making no transfers, so your free transfers would "
                     f"win some of this back."]
        else:
            lines = [f"The best week ({when(best['gw'])}) gains only {best['gain']:+.1f} over {span}. A Wildcard "
                     f"pays off when your squad needs many changes, or straight before a double gameweek with "
                     f"the Bench Boost."]
        others = [r for r in res if r is not best]
        busy = {g: chip_names[k] for k, g in (p.get('taken') or {}).items() if k != 'wildcard'}
        nxt = ("Other weeks: " + ", ".join(f"GW{r['gw']} {r['gain']:+.1f}" +
                                           (f" (your {busy[r['gw']]} week)" if r['gw'] in busy else "")
                                           for r in others)) if others else None
        extra = []
        if combo:
            extra.append(html.Div([
                html.Div(f"Wildcard GW{combo['gw']} → Bench Boost GW{combo['bb_week']}", className='cp-boost-head'),
                html.Div(f"The Wildcard squad is built so its bench plays too: the bench projects "
                         f"{combo['bb_bench']:.1f} in GW{combo['bb_week']}, against {combo['bb_current']:.1f} for your "
                         f"current bench.", className='cp-why'),
            ], className='cp-boost'))
        if chosen:
            order_pos = {'GKP': 0, 'DEF': 1, 'MID': 2, 'FWD': 3}
            xi1 = set(best['weeks'][0]['xi'])
            rows_ = sorted(best['squad'], key=lambda i: (order_pos.get(best['positions'].get(i), 9),
                                                         -best['prices'].get(i, 0)))
            extra.append(html.Details([
                html.Summary(f"Wildcard squad for GW{best['gw']}"),
                html.Div([html.Div([
                    html.Span(best['positions'].get(i, ''), style={'display': 'inline-block', 'width': '40px',
                                                                    'color': COLORS['text_light'], 'fontSize': '12px'}),
                    html.Span(best['names'].get(i, i), style={'fontWeight': '600' if i in xi1 else '400'}),
                    html.Span(f"  {best['clubs'].get(i, '')} £{best['prices'].get(i, 0):.1f}m",
                              style={'color': COLORS['text_light'], 'fontSize': '13px'}),
                ], style={'padding': '3px 0'}) for i in rows_] +
                    [html.Div("Bold: starts in the first week.", className='cp-meta')]),
            ], className='lab-how', style={'marginTop': '10px'}))
        return card(st, 'wildcard', f"Best: {when(best['gw'])}" if chosen else "Hold", 'go' if chosen else 'hold',
                    f"{best['gain']:+.1f} pts over {span}" if chosen else None, lines, nxt,
                    rivals=first, back_later=back, extra=extra)

    def set_cards(p, first):
        st, out = p['st'], []
        back = first and len(plans) > 1
        if not any(st[k]['gws'] for k in st if not st[k]['used']) and not first:
            return None
        pair = ("Save it for the biggest double and play the Wildcard the week before, so the new squad is "
                "built for it and all 15 have two games.")
        if 'bboost' in st and p['await_double']:
            single = p['bb_single']
            out.append(card(st, 'bboost', "Hold for a double", 'hold', None, [double_wait_text(p), pair],
                            f"Best single week so far: GW{single['gw']} (+{single['bb_value']:.1f})" if single else None,
                            rivals=first, back_later=back))
        elif 'bboost' in st:
            best, nxt = p['bb']
            combo = p.get('wc_bb')
            if combo:
                value = f"+{combo['bb_bench']:.1f} pts"
                lines = [f"Straight after your Wildcard in GW{combo['gw']}, with a squad built for it. Your "
                         f"current bench would add {best['bb_value']:.1f}."]
            else:
                value = f"+{best['bb_value']:.1f} pts" if best else None
                lines = []
            # Every week left when there are only a few, otherwise the runner-up
            left = [r for r in rows if r['gw'] in st['bboost']['gws']]
            if best and not combo and 1 < len(left) <= 6:
                lines = ["By week: " + ", ".join(f"GW{r['gw']} {r['bb_value']:.1f}" for r in left) + "."]
                nxt = None
            if best and not combo:
                lines.insert(0, f"Your bench in GW{best['gw']}: " +
                             ", ".join(f"{n} {v:.1f}" for n, v in best['bench_players']) + ".")
            out.append(card(st, 'bboost', f"Best: {when(best['gw'])}" if best else "No week in range",
                            'go' if best else 'hold', value, lines,
                            f"Next best: GW{nxt['gw']} (+{nxt['bb_value']:.1f})" if nxt else None,
                            back_later=back,
                            extra=[html.Div(dgw_hint(p, 'bboost', best), className='cp-why cp-dgw')
                                   if dgw_hint(p, 'bboost', best) else None]))
        if '3xc' in st:
            best, nxt = p['tc']
            opp = f" v {best['tc_opp']}" if best and best.get('tc_opp') else ""
            tc_lines = [f"Projects {best['tc_pts']:.1f}, with a {best.get('tc_haul', 0):.0f}% chance of a "
                        "big haul. Picked for ceiling as well as average, because the chip multiplies a "
                        "haul."] if best else []
            if best and p['await_double']:
                tc_lines.append("A premium who plays twice in a double gameweek usually beats any single week, "
                                "so this may move once doubles are announced.")
            out.append(card(st, '3xc', f"Best: {when(best['gw'])}" if best else "No week in range",
                            'go' if best else 'hold', f"{best['tc_name']}{opp}" if best else None, tc_lines,
                            (f"Next best: {nxt['tc_name']} in GW{nxt['gw']} ({nxt['tc_pts']:.1f})" if nxt else None),
                            rivals=first, back_later=back,
                            extra=[html.Div(dgw_hint(p, '3xc', best), className='cp-why cp-dgw')
                                   if dgw_hint(p, '3xc', best) and not p['await_double'] else None]))
        if 'freehit' in st:
            best, _ = p['fh']
            if best and p['fh_worth']:
                why = ("your squad is short of fixtures" if best['with_fixture'] < 11
                       else "that week's fixtures suit other players far better than yours")
                out.append(card(st, 'freehit', f"Best: {when(best['gw'])}", 'go',
                                f"+{best['fh_excess']:.1f} pts vs a typical week",
                                [f"Because {why}. You'd already own {best['fh_owned']} of the 11."],
                                rivals=first, back_later=back))
            else:
                out.append(card(st, 'freehit', "Hold", 'hold', None,
                                ["No week in range stands out. Free Hits pay off in blank and double "
                                 "gameweeks, which usually appear later in the season."],
                                rivals=first, back_later=back))
        if 'wildcard' in st and p['await_double'] and not st['wildcard']['used']:
            out.append(card(st, 'wildcard', "Hold for a double", 'hold', None,
                            [double_wait_text(p),
                             "Play it the week before the biggest double, then Bench Boost in the double: the "
                             "new squad's bench is picked to play too."],
                            rivals=first, back_later=back))
        elif 'wildcard' in st and p.get('wc'):
            out.append(wildcard_card(st, p, first, back))
        elif 'wildcard' in st:
            wc = st['wildcard']
            out.append(html.Div([
                html.Div([html.Span('Wildcard', className='cp-name'),
                          html.Span(f"Used in GW{wc['used']}" if wc['used'] else "Available",
                                    className='cp-badge ' + ('used' if wc['used'] else 'ok'))], className='cp-top'),
                html.Div(("Already played in this set." + (" You get it back for the second set." if back else ""))
                         if wc['used'] else
                         "Not modelled here. Worth it when your squad needs four or more transfers; the "
                         "Transfer planner shows how many moves are worth making.", className='cp-why'),
                html.Div(f"Use by GW{wc['hi']} or it's lost." if (not wc['used'] and first_gw <= wc['hi'] < 38)
                         else None, className='cp-meta'),
            ], className='cp-card' + (' done' if wc['used'] else '')))
        status = html.Div([html.Span([chip_names[k], html.B(" used" if st[k]['used'] else " held")],
                                     className='cp-pill ' + ('used' if st[k]['used'] else 'ok'))
                           for k in order if k in st], className='cp-status')
        return status, html.Div(out, className='cp-grid')

    sections = []
    for i, p in enumerate(plans):
        st = p['st']
        lo, hi = min(v['lo'] for v in st.values()), max(v['hi'] for v in st.values())
        built = set_cards(p, i == 0)
        if i == 0:
            head = (f"This set: GW{lo} to GW{hi}", f"Use these by GW{hi}; any left after that are lost."
                    if hi < 38 else "Your chips for the rest of the season.")
        else:
            head = (f"Second set: GW{lo} to GW{hi}", "A fresh set of chips from GW" + str(lo) + ". These "
                    "weeks are a long way off, so the advice rests mostly on fixtures: re-check nearer the time.")
        if built is None:
            sections.append(html.Div([html.H4(head[0], className='cp-set' + (' first' if i == 0 else '')),
                                      html.P(f"Choose \"Rest of season\" above to plan the set that starts in GW{lo}.",
                                             className='tp-hint')]))
            continue
        sections.append(html.Div([html.H4(head[0], className='cp-set' + (' first' if i == 0 else '')), html.P(head[1], className='cp-meta'),
                                  built[0], built[1]]))

    clash = {}
    for p in plans:
        for label, key, r in (('Bench Boost', 'bboost', p['bb'][0]), ('Triple Captain', '3xc', p['tc'][0]),
                              ('Free Hit', 'freehit', p['fh'][0] if p['fh_worth'] else None)):
            if r:
                clash.setdefault(r['gw'], []).append(label)
        if p.get('wc_pick'):
            clash.setdefault(p['wc_pick']['gw'], []).append('Wildcard')
    clash_notes = [html.P(f"{' and '.join(v)} both point at GW{g}. Only one chip can be played a week, so play "
                          "the bigger one there and the other in its next-best week.", className='tp-hint',
                          style={'color': COLORS['warning_text'], 'fontWeight': '600'})
                   for g, v in clash.items() if len(v) > 1]

    # One timeline across both sets: each chip's value in each gameweek
    split_gw = min(v['lo'] for v in plans[1]['st'].values()) if len(plans) > 1 else None
    def sp(g):
        return ' cp-split' if g == split_gw else ''

    def cell(key, r, txt, which):
        for p in plans:
            c = p['st'].get(key)
            if c and c['lo'] <= r['gw'] <= c['hi']:
                if c['used'] or r['gw'] not in c['gws']:
                    break
                best = p[which][0] if which != 'fh' or p['fh_worth'] else None
                return html.Td(txt, className='num' + (' win' if best and r['gw'] == best['gw'] else '') + sp(r['gw']))
        return html.Td('-', className='num' + sp(r['gw']), style={'color': '#b9adc0'})
    tl = html.Div(html.Table([
        html.Thead(html.Tr([html.Th('')] + [html.Th(f"GW{r['gw']}", className=sp(r['gw']).strip() or None)
                                            for r in rows])),
        html.Tbody([
            html.Tr([html.Td('Bench Boost', className='num')] +
                    [cell('bboost', r, f"{r['bb_value']:.1f}", 'bb') for r in rows]),
            html.Tr([html.Td('Triple Captain', className='num')] +
                    [cell('3xc', r, [f"{r['tc_pts']:.1f}", html.Span(r['tc_name'], className='fx')], 'tc')
                     for r in rows]),
            html.Tr([html.Td('Free Hit', className='num')] +
                    [cell('freehit', r, '0.0' if abs(r['fh_excess']) < 0.05 else f"{r['fh_excess']:+.1f}", 'fh')
                     for r in rows]),
        ]),
    ], className='tp-weeks cp-timeline'), className='chart-scroll')

    best_fh = next((p['fh'][0] for p in plans if p['fh_worth']), None) or (plans[0]['fh'][0] if plans else None)
    folds = []
    if best_fh and best_fh.get('fh_detail'):
        folds.append(html.Details([
            html.Summary(f"Free Hit team for GW{best_fh['gw']}"),
            html.P(f"Formation {best_fh['fh_formation']}. The XI costs £{best_fh['fh_spend']:.1f}m of your "
                   f"£{fh_budget:.1f}m (squad value plus bank). Shaded players are ones you already own.",
                   className='tp-hint'),
            _table(
                data=best_fh['fh_detail'],
                columns=[{'name': 'Player', 'id': 'name'}, {'name': 'Pos', 'id': 'position'},
                         {'name': 'Team', 'id': 'team'},
                         {'name': '£m', 'id': 'price', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                         {'name': 'Proj', 'id': 'proj', 'type': 'numeric', 'format': {'specifier': '.1f'}}],
                style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
                style_data_conditional=[{'if': {'filter_query': '{owned} = yes'}, 'backgroundColor': '#e6fff2'}]),
        ], className='lab-how'))
    if chip_matrix_rows:
        folds.append(html.Details([
            html.Summary("Rivals' chips" + (f" ({league_name_note})" if league_name_note else "")),
            html.P("Held means that manager can still answer your chip in the same week. Managers above you "
                   "are the ones that matter for catching up.", className='tp-hint'),
            _table(
                data=chip_matrix_rows,
                columns=[{'name': 'Rank', 'id': 'rank'}, {'name': 'Manager', 'id': 'manager'},
                         {'name': 'Wildcard', 'id': 'wildcard'}, {'name': 'Free Hit', 'id': 'freehit'},
                         {'name': 'Bench Boost', 'id': 'bboost'}, {'name': 'Triple Captain', 'id': '3xc'}],
                sort_action='native', page_size=25,
                style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
                style_data_conditional=[{'if': {'filter_query': '{manager} contains "(you)"'},
                                         'backgroundColor': '#fff8e1', 'fontWeight': '700'}] + [
                    {'if': {'filter_query': '{%s} = held' % c, 'column_id': c}, 'backgroundColor': '#e6fff2'}
                    for c in ('wildcard', 'freehit', 'bboost', '3xc')]),
        ], className='lab-how'))
    folds.append(html.Details([
        html.Summary("Your squad week by week"),
        _table(
            data=[{'gw': f"GW{r['gw']}", 'xi': r['xi'], 'bench': r['bench'], 'blanks': r['blanks']} for r in rows],
            columns=[{'name': 'GW', 'id': 'gw'},
                     {'name': 'Best XI', 'id': 'xi', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                     {'name': 'Bench', 'id': 'bench', 'type': 'numeric', 'format': {'specifier': '.1f'}},
                     {'name': 'Players without a fixture', 'id': 'blanks', 'type': 'numeric'}],
            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
            style_data_conditional=[{'if': {'filter_query': '{blanks} > 0', 'column_id': 'blanks'},
                                     'backgroundColor': '#fde8ef', 'fontWeight': '600'}]),
    ], className='lab-how'))
    folds.append(html.Details([
        html.Summary("How it's worked out"),
        html.P("Everything assumes you keep your current fifteen. Doubles count both matches and blanks count "
               "nothing. Bench Boost is the projected points of the four players left out of your best XI that week. "
               "Triple Captain picks the player with the best mix of projected points and chance of a big haul. "
               "Free Hit compares the best team your budget can buy that week with the XI you'd field, and only "
               f"counts what's above the usual gap (about {_fh_baseline:.0f} points, which the best possible "
               "team has over yours in any week). Re-run after transfers or when doubles and blanks are announced."
               + (f" {missing} squad player(s) have no projection yet and count as 0." if missing else "")),
    ], className='lab-how'))

    span = f"GW{rows[0]['gw']} to GW{rows[-1]['gw']}"
    return html.Div([
        html.Div([html.Div([html.Div([html.H3("Your chips"),
                                      html.P(f"Recommendations for {span}, only for chips you still hold." +
                                             (" FPL gives a fresh set partway through the season, so each set is "
                                              "planned on its own." if len(plans) > 1 else ""))])],
                           className='lab-card-head'),
                  alerts, *sections, *clash_notes], style=CARD_STYLE),
        html.Div([html.Div([html.Div([html.H3("Chip value by gameweek"),
                                      html.P("What each chip is worth each week, best week shaded. The line marks where your second set starts.")])], className='lab-card-head'),
                  tl, *folds], style=CARD_STYLE),
    ])


# =============================================================================
# MINI-LEAGUE RIVALS CALLBACK
# =============================================================================

# Spread of the points gap between two managers in one gameweek (roughly:
# they share much of their team, so it's less than a single manager's
# spread). Used to judge whether a gap needs risk to close.
LEAGUE_GAP_SD_PER_GW = float(os.environ.get('FPL_LEAGUE_GAP_SD', '12'))
LEAGUE_TARGETS = 4


def _likely_captain(snap, proj):
    """A rival's probable captain next gameweek: last week's captain if he's
    still within 1.5 points of the best in their XI, otherwise that best."""
    xi = [pk['element'] for pk in snap['picks'] if pk.get('multiplier', 1) > 0] or \
         [pk['element'] for pk in snap['picks']]
    if not xi:
        return None
    best = max(xi, key=lambda pid: proj.get(pid, 0.0))
    last = next((pk['element'] for pk in snap['picks'] if pk.get('is_captain')), None)
    if last in xi and proj.get(last, 0.0) >= proj.get(best, 0.0) - 1.5:
        return last
    return best


def league_game_plan(entries, snapshots, my_id, my_snapshot, dfa, name_map, next_gw, gws_left):
    """Captain and transfer advice aimed at the rivals that matter: the
    managers just above you (or, when you lead, just below).

    In expectation the best captain and transfers are the same whoever owns
    them — rivals' points don't depend on your picks. What league ownership
    changes is RISK: matching your rivals keeps the gap steady (good when
    ahead), picking what they don't own makes it swing (what you need when
    behind). So ownership only decides between picks that project close
    together, and how close depends on the gap and the weeks left."""
    proj = dict(zip(dfa['id'], pd.to_numeric(dfa['proj_pts_next'], errors='coerce').fillna(0.0)))
    proj5 = dict(zip(dfa['id'], pd.to_numeric(dfa.get('proj_pts_5'), errors='coerce').fillna(0.0)))
    names = {e['entry']: e['player_name'] for e in entries}
    totals = {e['entry']: float(e.get('total') or 0) for e in entries}
    if my_id not in totals:
        totals[my_id] = float((my_snapshot.get('entry_history') or {}).get('total_points') or 0)
    my_total = totals[my_id]
    others = [(eid, t) for eid, t in totals.items() if eid != my_id and eid in snapshots]
    above = sorted([o for o in others if o[1] > my_total], key=lambda o: o[1] - my_total)
    below = sorted([o for o in others if o[1] <= my_total], key=lambda o: my_total - o[1])
    if not others:
        return None
    leading = not above
    targets = [eid for eid, _ in (below if leading else above)[:LEAGUE_TARGETS]]
    if not targets:
        return None
    spread = LEAGUE_GAP_SD_PER_GW * np.sqrt(max(gws_left, 1))
    if leading:
        gap = my_total - below[0][1]
        z = gap / spread
        posture = 'protect'
        situation = (f"You lead by {gap:.0f} over {names.get(below[0][0], 'second')} with {gws_left} "
                     f"gameweeks left. Protect: match what your chasers own and captain, so their big "
                     f"weeks are your big weeks.")
    else:
        gap = above[0][1] - my_total
        lead_gap = max(t for _, t in above) - my_total
        z = lead_gap / spread
        posture = 'chase'
        close = z < 0.5
        situation = (f"You're {gap:.0f} behind {names.get(above[0][0], 'the next manager')}"
                     + (f" and {lead_gap:.0f} behind the leader" if lead_gap > gap else "")
                     + f", with {gws_left} gameweeks left. "
                     + ("That's close: back the best expected picks and let differentials settle "
                        "near-ties." if close else
                        "That needs some risk: when picks are close, take the one the managers above "
                        "you don't have — if it comes off, you gain on all of them at once."))
    strength = league_strength(gap if leading else lead_gap, gws_left)

    # Rivals' likely multipliers for each player next gameweek
    mult = {}
    for eid in targets:
        snap = snapshots[eid]
        cap = _likely_captain(snap, proj)
        for pk in snap['picks']:
            mult.setdefault(pk['element'], []).append(2.0 if pk['element'] == cap else 1.0)
    n_t = len(targets)
    avg_mult = {pid: sum(v) / n_t for pid, v in mult.items()}
    owners = {pid: len(v) for pid, v in mult.items()}
    capped = {pid: sum(1 for x in v if x > 1) for pid, v in mult.items()}
    who = "chasers" if leading else "managers above you"

    # --- Captain ---
    mine = [pk['element'] for pk in my_snapshot['picks']]
    sign = 1.0 if posture == 'protect' else -1.0
    rows = []
    for pid in mine:
        x = proj.get(pid, 0.0)
        rows.append({'pid': pid, 'proj': x, 'order': x + sign * strength * capped.get(pid, 0) / n_t,
                     'swing': 10.0 * (2.0 - avg_mult.get(pid, 0.0))})
    rows.sort(key=lambda r: -r['order'])
    best_ev = max(rows, key=lambda r: r['proj'])
    pick = rows[0]
    nm = lambda pid: name_map.get(pid, f"#{pid}")
    if pick['pid'] == best_ev['pid']:
        k = capped.get(pick['pid'], 0)
        if posture == 'protect':
            tail = ("none of your chasers look likely to captain him, so a haul stretches your lead."
                    if k == 0 else
                    f"all {n_t} of your chasers are likely to captain him too, so his score can't cost you."
                    if k == n_t else
                    f"{k} of your {n_t} chasers are likely to captain him too.")
        else:
            tail = (f"none of the {who} look likely to captain him, so every 10 he scores gains you "
                    f"{pick['swing']:.0f} on them." if k == 0 else
                    f"all {n_t} of the {who} are likely to captain him too, so he keeps you level at best."
                    if k == n_t else
                    f"{k} of the {n_t} {who} are likely to captain him, so every 10 he scores gains you "
                    f"{pick['swing']:.0f} on them on average.")
        cap_line = (f"Captain {nm(pick['pid'])}: the best projection in your squad "
                    f"({pick['proj']:.1f}), and " + tail)
    else:
        diff = best_ev['proj'] - pick['proj']
        if posture == 'protect':
            cap_line = (f"Captain {nm(pick['pid'])} over {nm(best_ev['pid'])}: only {diff:.1f} lower on "
                        f"projection, but {capped.get(pick['pid'], 0)} of your {n_t} chasers are likely to "
                        f"captain him — if he hauls and you don't have the armband on him, your lead goes.")
        else:
            cap_line = (f"Captain {nm(pick['pid'])} over {nm(best_ev['pid'])}: only {diff:.1f} lower on "
                        f"projection, but {capped.get(best_ev['pid'], 0)} of the {n_t} managers above you "
                        f"are likely to captain {nm(best_ev['pid'])} — a haul from him keeps you level, "
                        f"while one from {nm(pick['pid'])} gains you {pick['swing']:.0f} points on them "
                        f"per 10 he scores.")
    cap_table = _table(
        data=[{'player': nm(r['pid']), 'proj': round(r['proj'], 2),
               'owners': f"{owners.get(r['pid'], 0)}/{n_t}",
               'capped': f"{capped.get(r['pid'], 0)}/{n_t}",
               'swing': round(r['swing'], 1),
               'pick': '\u2605' if r['pid'] == pick['pid'] else ''} for r in rows[:6]],
        columns=[{'name': '', 'id': 'pick'}, {'name': 'Captain', 'id': 'player'},
                 {'name': 'Proj', 'id': 'proj', 'type': 'numeric'},
                 {'name': 'Own', 'id': 'owners'},
                 {'name': 'Likely captain', 'id': 'capped'},
                 {'name': 'Gain per 10', 'id': 'swing', 'type': 'numeric'}],
        style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
        style_table={'overflowX': 'auto'})

    # --- Transfers (next 5 gameweeks) ---
    pool = dfa[~dfa['id'].isin(mine)].copy()
    pool['p5'] = pool['id'].map(proj5).fillna(0.0)
    pool = pool[pool['p5'] > 0].nlargest(80, 'p5')
    pool['own_t'] = pool['id'].map(lambda pid: owners.get(pid, 0))
    cover = pool[pool['own_t'] >= max(1, int(np.ceil(n_t / 2)))].copy()
    cover['risk'] = cover['p5'] * cover['own_t'] / n_t
    cover = cover.nlargest(6, 'risk')
    diffs = pool[pool['own_t'] == 0].nlargest(6, 'p5')
    cover_items = [f"{r.web_name} ({r.team_name}, \u00a3{r.price:.1f}m) \u2014 {r.own_t}/{n_t} {who} "
                   f"own him, proj {r.p5:.1f} over 5 GWs" for r in cover.itertuples()]
    diff_items = [f"{r.web_name} ({r.team_name}, \u00a3{r.price:.1f}m) \u2014 none of the {who} own "
                  f"him, proj {r.p5:.1f} over 5 GWs" for r in diffs.itertuples()]
    if leading:
        lists = [
            _rv_list_card("Cover", "Your chasers own these and you don't \u2014 every point they score "
                          "cuts your lead", cover_items, COLORS['danger']),
            _rv_list_card("Nobody below you has", "Only worth it if they out-project what you'd sell "
                          "\u2014 when you lead, matching beats gambling", diff_items, COLORS['info']),
        ]
    else:
        lists = [
            _rv_list_card("Close the gap", "Strong picks none of the managers above you own \u2014 "
                          "points from these gain on all of them at once", diff_items, COLORS['success']),
            _rv_list_card("They own, you don't", "Every point these score widens the gap \u2014 cover "
                          "the biggest if the projection justifies it", cover_items, COLORS['danger']),
        ]
    target_names = ', '.join(names.get(t, str(t)) for t in targets)
    return html.Div([
        html.H3(f"Your plan for GW{next_gw}", style={'color': COLORS['primary'],
                                                                 'marginBottom': '8px'}),
        html.P(situation, style={'color': COLORS['text_dark'], 'fontSize': '15px', 'marginBottom': '6px'}),
        html.P(f"Measured against: {target_names}.", style={'color': COLORS['text_light'],
                                                            'fontSize': '13px', 'marginBottom': '14px'}),
        html.H4("Captain", style={'color': COLORS['primary'], 'marginBottom': '6px'}),
        html.P(cap_line, style={'color': COLORS['text_dark'], 'fontWeight': '600', 'marginBottom': '10px'}),
        cap_table,
        html.P(f"Own and likely captain: how many of the {n_t} {who} own him / are likely to captain him. "
               "Rivals' captains are a guess (last week's captain if still close to their best option, "
               "otherwise their best-projected player); their picks for next week stay hidden until "
               "the deadline. 'Gain per 10' is how far you'd move on them, on average, for every 10 "
               "points he scores as your captain.",
               style={'color': COLORS['text_light'], 'fontSize': '13px', 'marginTop': '10px'}),
        html.H4("Transfers", style={'color': COLORS['primary'], 'margin': '18px 0 6px 0'}),
        html.P("Rival ownership never changes a player's expected points \u2014 it changes the risk. "
               "Use these to break ties between transfers that project close together (the "
               "Transfer planner finds those).",
               style={'color': COLORS['text_light'], 'fontSize': '13px', 'marginBottom': '10px'}),
        html.Div(lists, style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '20px'}),
    ], style=CARD_STYLE)


def _rv_list_card(title, subtitle, items, accent):
    return html.Div([
        html.H4(title, style={'color': COLORS['primary'], 'marginBottom': '4px',
                              'borderTop': f'3px solid {accent}', 'paddingTop': '10px'}),
        html.P(subtitle, style={'color': COLORS['text_light'], 'fontSize': '13px', 'marginBottom': '12px'}),
        html.Ul([
            html.Li(item, style={'marginBottom': '6px', 'fontSize': '14px', 'color': COLORS['text_dark']})
            for item in items
        ], style={'paddingLeft': '18px', 'margin': 0}) if items else
        html.P("\u2014 none \u2014", style={'color': COLORS['text_light']})
    ], style={**CARD_STYLE, 'flex': '1', 'minWidth': '260px'})


@callback(
    Output('rv-content', 'children'),
    Input('rv-load-btn', 'n_clicks'),
    [State('rv-league-id', 'value'), State('rv-my-id', 'value'), State('pending-transfers', 'data')],
    prevent_initial_call=True
)
@with_pending
def load_rivals(n_clicks, league_id, my_id):
    if not league_id:
        return html.Div([html.P("Enter a league ID above.",
                                style={'color': COLORS['text_light'], 'textAlign': 'center',
                                       'padding': '30px 0'})], style=CARD_STYLE)

    league_name, entries = fetch_league_standings(int(league_id))
    if not entries:
        return html.Div([html.Div([
            html.P(f"Could not load league {league_id}. Check the ID \u2014 it must be a classic "
                   f"(not head-to-head) league.",
                   style={'color': COLORS['danger_text'], 'fontWeight': '600'})
        ], style=CARD_STYLE)])

    data = get_data()
    dfa = data.get('df_active', pd.DataFrame())
    df_all = data.get('df', pd.DataFrame())
    name_map = dict(zip(df_all['id'], df_all['web_name'])) if not df_all.empty else {}
    current_gw_info = data.get('current_gw')

    # Pre-season: no picks exist yet — show the table we do have, cleanly.
    if not current_gw_info:
        target = data.get('next_gw_num', 1)
        table = _table(
            data=[{'rank': e['rank'] if e['rank'] is not None else '\u2014',
                   'player_name': e['player_name'],
                   'entry_name': e['entry_name'],
                   'total': e['total'] if e['rank'] is not None else '\u2014'} for e in entries],
            columns=[{'name': 'Rank', 'id': 'rank'}, {'name': 'Manager', 'id': 'player_name'},
                     {'name': 'Team', 'id': 'entry_name'}, {'name': 'Total', 'id': 'total'}],
            style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
        )
        return html.Div([
            html.Div([
                html.H3(league_name, style={'color': COLORS['primary'], 'marginBottom': '8px'}),
                html.P(f"Squads, captains and chips appear after the GW{target} deadline \u2014 "
                       f"for now, here's who you're up against.",
                       style={'color': COLORS['text_light'], 'marginBottom': '16px'}),
                table
            ], style=CARD_STYLE)
        ])

    gw_num = current_gw_info['id']
    snapshots = fetch_rival_snapshots(entries, gw_num)

    my_id = int(my_id) if my_id else None
    entry_ids = {e['entry'] for e in entries}
    my_snapshot = snapshots.get(my_id)
    if my_id and my_id not in entry_ids:
        # User's team isn't in the sampled slice — fetch it separately
        pk = fetch_team_picks(my_id, gw_num)
        if pk and 'picks' in pk:
            my_snapshot = {'picks': pk['picks'],
                           'entry_history': pk.get('entry_history', {}) or {},
                           'active_chip': pk.get('active_chip'),
                           'chips_used': fetch_entry_chips(my_id)}

    _pend = _pending_for(my_id) if my_id else None
    if _pend and my_snapshot and int(gw_num) == int((data.get('current_gw') or {}).get('id') or -1):
        _applied = apply_pending_picks({'picks': my_snapshot['picks'],
                                        'entry_history': dict(my_snapshot.get('entry_history') or {})}, _pend)
        my_snapshot = {**my_snapshot, 'picks': _applied['picks'], 'active_chip': None,
                       'entry_history': _applied.get('entry_history', my_snapshot.get('entry_history'))}
    rival_snapshots = {eid: s for eid, s in snapshots.items() if eid != my_id}
    eo_pct, owner_count = build_league_ownership(rival_snapshots if my_snapshot else snapshots)
    n_rivals = len(rival_snapshots if my_snapshot else snapshots)

    def _proj(pid):
        row = dfa[dfa['id'] == pid]
        if row.empty:
            return 0.0
        v = row.iloc[0].get('proj_pts_next')
        return 0.0 if pd.isna(v) else float(v)

    # --- League table with captain / chips / value ---
    captain_counter = Counter()
    table_rows = []
    for e in entries:
        snap = snapshots.get(e['entry'])
        cap_name, chips_str, value_str, bank_str, active = '\u2014', '\u2014', '\u2014', '\u2014', ''
        if snap:
            cap_pick = next((pk for pk in snap['picks'] if pk.get('is_captain')), None)
            if cap_pick:
                cap_name = name_map.get(cap_pick['element'], f"#{cap_pick['element']}")
                captain_counter[cap_name] += 1
            used = snap['chips_used']
            chips_str = ', '.join(
                f"{chip_name_map.get(c['name'], c['name'])} (GW{c['event']})" for c in used
            ) if used else 'None yet'
            eh = snap['entry_history']
            if eh.get('value') is not None:
                value_str = f"\u00a3{eh['value'] / 10:.1f}m"
            if eh.get('bank') is not None:
                bank_str = f"\u00a3{eh['bank'] / 10:.1f}m"
            active = chip_name_map.get(snap['active_chip'], snap['active_chip']) if snap['active_chip'] else ''
        is_me = (my_id is not None and e['entry'] == my_id)
        table_rows.append({
            'rank': e['rank'],
            'player_name': e['player_name'] + (' (you)' if is_me else ''),
            'entry_name': e['entry_name'],
            'event_total': e['event_total'], 'total': e['total'],
            'captain': cap_name + (f" \u2605 {active}" if active else ''),
            'chips': chips_str, 'value': value_str, 'bank': bank_str,
        })

    league_table = _table(
        data=table_rows,
        columns=[
            {'name': 'Rank', 'id': 'rank'},
            {'name': 'Manager', 'id': 'player_name'},
            {'name': 'Team', 'id': 'entry_name'},
            {'name': 'GW pts', 'id': 'event_total', 'type': 'numeric'},
            {'name': 'Total', 'id': 'total', 'type': 'numeric'},
            {'name': f'GW{gw_num} captain', 'id': 'captain'},
            {'name': 'Chips used', 'id': 'chips'},
            {'name': 'Team value', 'id': 'value'},
            {'name': 'Bank', 'id': 'bank'},
        ],
        style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
        style_data_conditional=[
            {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
            {'if': {'filter_query': '{player_name} contains "(you)"'},
             'backgroundColor': '#e6fff2', 'fontWeight': '600'},
        ],
    )

    # --- Captain tracker ---
    cap_items = [f"{name}: {cnt} manager{'s' if cnt != 1 else ''}"
                 for name, cnt in captain_counter.most_common()]

    # --- Threats / leverage / shared (needs your squad) ---
    if my_snapshot:
        my_ids = {pk['element'] for pk in my_snapshot['picks']}
        rival_owned = set(owner_count.keys())

        def _fmt(pid, with_owners=True):
            nm = name_map.get(pid, f"#{pid}")
            pj = _proj(pid)
            if with_owners:
                cnt = owner_count.get(pid, 0)
                return f"{nm} \u2014 {cnt}/{n_rivals} rivals, proj {pj:.1f}"
            return f"{nm} \u2014 proj {pj:.1f}"

        threats = sorted([pid for pid in rival_owned if pid not in my_ids],
                         key=lambda pid: (-owner_count.get(pid, 0), -_proj(pid)))[:12]
        leverage = sorted([pid for pid in my_ids if pid not in rival_owned],
                          key=lambda pid: -_proj(pid))[:12]
        shared = sorted([pid for pid in my_ids if pid in rival_owned],
                        key=lambda pid: -owner_count.get(pid, 0))[:12]

        versus_section = html.Div([
            _rv_list_card("Threats", "They own, you don't \u2014 every point scores against you",
                          [_fmt(pid) for pid in threats], COLORS['danger']),
            _rv_list_card("Your leverage", "You own, no rival does \u2014 your rank-movers",
                          [_fmt(pid, with_owners=False) for pid in leverage], COLORS['success']),
            _rv_list_card("Shared (cancels out)", "Owned by you and rivals \u2014 moves nothing between you",
                          [_fmt(pid) for pid in shared], COLORS['info']),
        ], style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '20px', 'marginBottom': '20px'})
    else:
        versus_section = html.Div([
            html.P("Add your Team ID and reload to unlock Threats / Leverage / Shared analysis.",
                   style={'color': COLORS['text_light'], 'textAlign': 'center', 'padding': '20px 0'})
        ], style=CARD_STYLE)

    # --- League game plan: captain and transfers aimed at the rivals that matter ---
    plan_section = html.Div()
    if my_snapshot and my_id:
        try:
            plan_section = league_game_plan(
                entries, snapshots, my_id, my_snapshot, dfa, name_map,
                data.get('next_gw_num') or gw_num + 1, max(38 - gw_num, 1)) or html.Div()
        except Exception as _e:
            import traceback
            traceback.print_exc()
            print(f"  League game plan failed (non-fatal): {_e}")

    # --- League EO table ---
    eo_rows = []
    for pid, eo_val in sorted(eo_pct.items(), key=lambda kv: -kv[1])[:25]:
        row = dfa[dfa['id'] == pid]
        glob = row.iloc[0]['ownership'] if not row.empty and pd.notna(row.iloc[0]['ownership']) else None
        eo_rows.append({
            'player': name_map.get(pid, f"#{pid}"),
            'owners': f"{owner_count.get(pid, 0)}/{n_rivals}",
            'league_eo': eo_val,
            'global_own': round(glob, 1) if glob is not None else None,
            'proj': round(_proj(pid), 2),
            'mine': '\u2713' if (my_snapshot and pid in {pk['element'] for pk in my_snapshot['picks']}) else '',
        })

    eo_table = _table(
        data=eo_rows,
        columns=[
            {'name': 'Player', 'id': 'player'},
            {'name': 'Rival owners', 'id': 'owners'},
            {'name': 'League EO%', 'id': 'league_eo', 'type': 'numeric'},
            {'name': 'Overall own%', 'id': 'global_own', 'type': 'numeric'},
            {'name': 'Projected', 'id': 'proj', 'type': 'numeric'},
            {'name': 'You own', 'id': 'mine'},
        ],
        sort_action='native', page_size=25,
        style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER, style_data=TABLE_STYLE_DATA,
        style_data_conditional=[
            {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
            {'if': {'filter_query': '{league_eo} >= 100', 'column_id': 'league_eo'},
             'backgroundColor': '#fde8ef', 'fontWeight': '600'},
        ],
    )

    # Chip availability across the league — the version that moves your rank
    chip_summary, chip_matrix = summarise_league_chips(
        snapshots, entries, get_data().get('bootstrap_data'), gw_num, my_id)

    loaded_note = (f"Loaded {len(snapshots)}/{len(entries)} squads for GW{gw_num}. "
                   f"League EO counts captains double and triple captains treble \u2014 "
                   f"100%+ means effectively more than one copy per rival squad.")

    return html.Div([
        html.Div([
            html.H3(league_name, style={'color': COLORS['primary'], 'marginBottom': '8px'}),
            html.P(loaded_note, style={'color': COLORS['text_light'], 'marginBottom': '16px'}),
            league_table
        ], style=CARD_STYLE),

        plan_section,

        versus_section,

        html.Div([
            html.H4("Chips left in this league",
                    style={'color': COLORS['primary'], 'marginBottom': '8px'}),
            html.P("If you hold a chip your rival has already used, playing it gains you ground they can't win back "
                   "the same way.",
                   style={'color': COLORS['text_light'], 'marginBottom': '12px'}),
            html.Div([
                build_stat_card(
                        r['chip'], f"{r['held']}/{len(entries)}",
                        f"still hold it \u00b7 {r['window']}",
                        color=COLORS['success'] if r['held_pct'] < 50 else COLORS['primary'])
                for r in chip_summary
            ], className='sq-facts sq-sum'),
            _table(
                data=chip_matrix,
                columns=[
                    {'name': 'Rank', 'id': 'rank'},
                    {'name': 'Manager', 'id': 'manager'},
                    {'name': 'Wildcard', 'id': 'wildcard'},
                    {'name': 'Free Hit', 'id': 'freehit'},
                    {'name': 'Bench Boost', 'id': 'bboost'},
                    {'name': 'Triple Captain', 'id': '3xc'},
                ],
                sort_action='native', page_size=20,
                style_cell=TABLE_STYLE_CELL, style_header=TABLE_STYLE_HEADER,
                style_data=TABLE_STYLE_DATA,
                style_data_conditional=[
                    {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafafa'},
                ] + [
                    {'if': {'filter_query': '{%s} = held' % c, 'column_id': c},
                     'backgroundColor': '#e6fff2', 'fontWeight': '600'}
                    for c in ('wildcard', 'freehit', 'bboost', '3xc')
                ] + [
                    {'if': {'filter_query': '{%s} != held' % c, 'column_id': c},
                     'color': COLORS['text_light']}
                    for c in ('wildcard', 'freehit', 'bboost', '3xc')
                ]),
        ], style=CARD_STYLE),

        html.Div([
            html.H4(f"Who captained whom in GW{gw_num}", style={'color': COLORS['primary'], 'marginBottom': '12px'}),
            html.P("Behind the leader and sharing his captain? You can't catch him this week. "
                   "Ahead? Covering the chasers' captain removes their biggest weapon.",
                   style={'color': COLORS['text_light'], 'fontSize': '13px', 'marginBottom': '12px'}),
            html.Ul([html.Li(item, style={'marginBottom': '6px', 'fontSize': '14px'})
                     for item in cap_items]) if cap_items else
            html.P("No captain data loaded.", style={'color': COLORS['text_light']}),
        ], style=CARD_STYLE),

        html.Div([
            html.H4("Effective ownership in this league", className='card-h'),
            eo_table
        ], style=CARD_STYLE),
    ])


# =============================================================================
# EXPECTED CLEAN SHEETS CALLBACK
# =============================================================================

@callback(
    [Output('xcs-bar', 'figure'), Output('xcs-team-table', 'data'),
     Output('xcs-player-table', 'data'), Output('xcs-chart-title', 'children'),
     Output('xcs-form-note', 'children')],
    [Input('xcs-horizon', 'value'), Input('visit-xcs', 'data')],
    prevent_initial_call=True
)
def update_expected_clean_sheets(horizon, n):
    _need_visit(n)
    data = get_data()
    fixtures_data = data.get('fixtures_data', [])
    teams_df = data.get('teams_df', pd.DataFrame())
    dfa = data.get('df_active', pd.DataFrame())

    anchor = data.get('fixture_anchor_gw')
    if anchor is None:
        cur = data.get('current_gw')
        anchor = cur['id'] if cur else 0

    horizon = int(horizon or 5)

    def _empty(msg):
        fig = go.Figure()
        fig.add_annotation(text=msg, xref='paper', yref='paper', x=0.5, y=0.5,
                           showarrow=False, font=dict(size=16, color=COLORS['text_light']))
        fig.update_layout(template='plotly_white', height=420)
        return [fig, [], [], "Expected clean sheets", None]

    if teams_df.empty or not fixtures_data:
        return _empty("Data loading \u2014 please wait...")

    xcs = calculate_expected_clean_sheets(fixtures_data, teams_df, anchor, num_gws=horizon,
                                          odds_lambdas=data.get('odds_lambdas'),
                                          xg_ledger=data.get('xg_ledger'),
                                          ratings=data.get('team_ratings'))
    if not xcs:
        return _empty("Team strength data unavailable.")

    name_map = dict(zip(teams_df['id'], teams_df['name']))
    rows = []
    for tid, v in xcs.items():
        rows.append({
            'team': name_map.get(tid, str(tid)),
            'xcs': v['xcs'], 'avg_cs_prob': v['avg_cs_prob'], 'count': v['count'],
            'recent_conceded': v['recent_conceded_pm'],
            'recent_goals_conceded': v['recent_goals_conceded_pm'],
            'recent_cs': (f"{v['recent_cs']}/{v['recent_played']}"
                          if v['recent_cs'] is not None else '\u2014'),
            'fixture_string': v['fixture_string'],
        })
    rows.sort(key=lambda r: -r['xcs'])

    bar_fig = go.Figure()
    bar_fig.add_trace(go.Bar(
        x=[r['team'] for r in rows],
        y=[r['xcs'] for r in rows],
        marker_color=COLORS['primary'],
        text=[f"{r['xcs']:.2f}" for r in rows], textposition='outside',
        customdata=[r['fixture_string'] for r in rows],
        hovertemplate='<b>%{x}</b><br>xCS: %{y:.2f}<br>%{customdata}<extra></extra>',
    ))
    bar_fig.update_layout(template='plotly_white', height=420, xaxis_tickangle=-45,
                          yaxis_title=f'Expected clean sheets (next {horizon} GW{"s" if horizon > 1 else ""})',
                          showlegend=False, font=dict(family=FONT_FAMILY),
                          margin=dict(t=30, b=80, l=50, r=20))

    # Defender/keeper picks joined to team xCS
    player_rows = []
    if not dfa.empty:
        team_xcs_map = {tid: v['xcs'] for tid, v in xcs.items()}
        picks = dfa[dfa['position'].isin(['GKP', 'DEF'])].copy()
        picks['team_xcs'] = picks['team'].map(team_xcs_map).round(2)
        picks = picks.sort_values(['team_xcs', 'proj_pts_5'], ascending=[False, False]).head(60)
        cols = ['web_name', 'team_name', 'position', 'price', 'team_xcs',
                'proj_pts_5', 'cs_per_90', 'minutes', 'ownership']
        player_rows = prepare_table_data(picks, cols)

    # Status note: what the clean-sheet numbers are built from right now
    played = [v['recent_played'] for v in xcs.values()]
    max_played = max(played) if played else 0
    ratings = data.get('team_ratings')
    if ratings:
        last = " and last season" if ratings.get('n_last') else ""
        n_mkt = (ratings.get('n_market_upcoming') or 0) + (ratings.get('n_market_past') or 0)
        msg = (f"Team ratings from xG: {ratings.get('n_cur', 0)} matches this season{last}, "
               f"recent matches counting most"
               + (f", plus bookmaker prices for {n_mkt} matches" if n_mkt else "")
               + (" and live odds where priced" if data.get('odds_lambdas') else "") + ".")
    elif max_played == 0:
        msg = ("Pre-season: no results yet, so projections are 100% team-strength "
               "based. Form blends in automatically from the first finished fixture.")
    else:
        msg = (f"Blending last-{min(max_played, 6)}-game results with team strengths "
               f"(up to 50% form weight).")
    note = html.P(msg, className='tp-hint', style={'margin': '8px 0 0'})

    title = f"Expected clean sheets, next {horizon} gameweek{'s' if horizon > 1 else ''}"
    return [ranked_bars(bar_fig), rows, player_rows, title, note]


# =============================================================================
# SHOT INTELLIGENCE — callbacks
# =============================================================================

_SHOT_COMP_COLOURS = {'set_piece': COLORS['accent'], 'cross': COLORS['info'],
                      'op_centre': COLORS['primary'], 'op_left': COLORS['primary'],
                      'op_right': COLORS['primary']}
_SIDE_LABEL = {'left': 'Left', 'right': 'Right', 'centre': 'Central'}


def _shot_note(text, tone='info'):
    colours = {'info': ('#e3f2fd', '#90caf9'), 'warn': ('#fff8e1', '#ffe082')}
    bg, border = colours.get(tone, colours['info'])
    return html.Div(text, style={'backgroundColor': bg, 'border': f'1px solid {border}',
                                 'borderRadius': '8px', 'padding': '12px 16px',
                                 'marginBottom': '20px', 'fontSize': '14px',
                                 'color': COLORS['text_dark']})


def _shot_intel_status(data):
    """(intel or None, status banner). Kicks a sync if one is due."""
    check_shots_sync()
    intel = data.get('shot_intel')
    st = data.get('shots_status') or {}
    if intel is None:
        if data.get('shots_syncing') or not st:
            msg = ("Syncing shot data from Understat. The first sync downloads every match played "
                   "so far (a minute or two); this page fills in automatically within a couple of "
                   "minutes of it finishing.")
        else:
            msg = (f"Shot data isn't available right now ({st.get('error') or 'no matches yet'}). "
                   f"It retries automatically every 10 minutes.")
        return None, _shot_note(msg, 'warn')
    bits = [f"Shot data: {intel['n_matches']} matches"]
    if intel.get('last_match_date'):
        bits.append(f"latest {intel['last_match_date']}")
    if st.get('pending'):
        bits.append(f"{st['pending']} more still downloading")
    bits.append(f"profiles shrunk towards league average over {SHOT_PROFILE_K:.0f} matches")
    tone = 'info'
    extra = []
    if intel.get('unmatched_teams'):
        extra.append(f" Couldn't match Understat team(s) {', '.join(intel['unmatched_teams'])} to FPL.")
        tone = 'warn'
    if str(intel.get('orientation_note', '')).startswith('default'):
        extra.append(" Left/right orientation not yet verified from the data (needs a few more matches).")
    bk = DATA.get('shots_backup')
    if bk:
        extra.append(f" GitHub backup: {bk}.")
    elif model_log_enabled():
        extra.append(" GitHub backup: on (saves after new matches download).")
    else:
        extra.append(" Not backed up: set FPL_LOG_GITHUB_TOKEN and FPL_LOG_REPO to keep downloaded "
                     "matches through restarts.")
    if st.get('error'):
        extra.append(f" Last sync issue: {st['error']}.")
        tone = 'warn'
    return intel, _shot_note(' | '.join(bits) + '.' + ''.join(extra), tone)


def _blank_fig(msg='', height=300):
    fig = go.Figure()
    if msg:
        fig.add_annotation(text=msg, xref='paper', yref='paper', x=0.5, y=0.5, showarrow=False,
                           font=dict(size=14, color=COLORS['text_light']))
    fig.update_layout(template='plotly_white', height=height, xaxis=dict(visible=False),
                      yaxis=dict(visible=False), margin=dict(l=10, r=10, t=10, b=10))
    return fig


def _pitch_base(left_label, right_label):
    """Empty vertical half pitch, attacked goal at the top."""
    line = dict(color='#bdbdbd', width=1.5)
    fig = go.Figure()
    shapes = [
        dict(type='rect', x0=0, y0=0.5, x1=1, y1=1, line=line),
        dict(type='rect', x0=SHOT_BOX_Y[0], y0=SHOT_BOX_X, x1=SHOT_BOX_Y[1], y1=1, line=line),
        dict(type='rect', x0=SHOT_CENTRE_Y[0], y0=SHOT_SIX_X, x1=SHOT_CENTRE_Y[1], y1=1, line=line),
        dict(type='rect', x0=0.446, y0=1, x1=0.554, y1=1.015,
             line=dict(color='#9e9e9e', width=2)),
    ]
    fig.add_annotation(x=0.02, y=0.505, xanchor='left', yanchor='bottom', showarrow=False,
                       text=left_label, font=dict(size=11, color=COLORS['text_light']))
    fig.add_annotation(x=0.98, y=0.505, xanchor='right', yanchor='bottom', showarrow=False,
                       text=right_label, font=dict(size=11, color=COLORS['text_light']))
    fig.update_layout(
        template='plotly_white', height=420, shapes=shapes,
        xaxis=dict(range=[-0.02, 1.02], visible=False, fixedrange=True),
        yaxis=dict(range=[0.49, 1.03], visible=False, fixedrange=True,
                   scaleanchor='x', scaleratio=105 / 68),
        legend=dict(orientation='h', y=-0.02, x=0.5, xanchor='center'),
        margin=dict(l=4, r=4, t=4, b=4), plot_bgcolor='#fbfdf9')
    return fig


def _pitch_arcs(fig):
    """Penalty arc (outside the box only) and centre-circle arc, 9.15m radius.
    Added after any heatmap so the markings sit on top of it."""
    line = dict(color='#bdbdbd', width=1.5)
    t = np.linspace(0, np.pi, 60)
    rx, ry = 9.15 / 68, 9.15 / 105
    arc_x, arc_y = 0.5 + rx * np.cos(t), 0.885 - ry * np.sin(t)
    keep = arc_y < SHOT_BOX_X
    fig.add_trace(go.Scatter(x=arc_x[keep], y=arc_y[keep], mode='lines', line=line,
                             hoverinfo='skip', showlegend=False))
    fig.add_trace(go.Scatter(x=0.5 + rx * np.cos(t), y=0.5 + ry * np.sin(t), mode='lines',
                             line=line, hoverinfo='skip', showlegend=False))
    fig.add_trace(go.Scatter(x=[0.5], y=[0.885], mode='markers', marker=dict(size=4, color='#bdbdbd'),
                             hoverinfo='skip', showlegend=False))


def _half_pitch_fig(shots, left_label, right_label):
    """Vertical half pitch with every shot, sized by xG; goals are stars."""
    fig = _pitch_base(left_label, right_label)
    _pitch_arcs(fig)
    groups = [('Open play', shots['component'].isin(['op_centre', 'op_left', 'op_right']), COLORS['primary']),
              ('Crosses', shots['component'] == 'cross', COLORS['info']),
              ('Set pieces', shots['component'] == 'set_piece', COLORS['accent'])]
    for name, mask, colour in groups:
        d = shots[mask & (shots['x'] >= 0.5)]
        if d.empty:
            continue
        # Misses first, goals last: goals draw on top of the pile, and the
        # legend (which copies the first point's symbol) shows a circle.
        d = d.sort_values('is_goal', kind='stable')
        fig.add_trace(go.Scatter(
            x=d['hx'], y=d['x'], mode='markers', name=name,
            marker=dict(size=5 + 28 * np.sqrt(d['xg'].clip(lower=0)), color=colour,
                        symbol=np.where(d['is_goal'], 'star', 'circle'),
                        opacity=0.72, line=dict(width=0.5, color='white')),
            customdata=np.stack([d['player'].fillna(''), d['xg'], d['result'].fillna(''),
                                 d['last_action'].fillna('')], axis=-1),
            hovertemplate='%{customdata[0]}<br>xG %{customdata[1]:.2f} | %{customdata[2]}'
                          '<br>Set up by: %{customdata[3]}<extra></extra>'))
    return fig


_HEAT_XEDGES = np.linspace(0, 1, 11)        # ~6.8m wide cells
_HEAT_YEDGES = np.linspace(0.5, 1, 9)       # ~6.6m deep cells


def _heat_grid(shots, n_matches):
    d = shots[shots['x'] >= 0.5]
    grid, _, _ = np.histogram2d(d['hx'], d['x'], bins=[_HEAT_XEDGES, _HEAT_YEDGES],
                                weights=d['xg'])
    return grid.T / max(n_matches, 1)        # rows = depth, cols = width


def _half_pitch_heat(grid, zmax, left_label, right_label):
    """Where the xG comes from, per match, on a coarse grid. Stays readable
    however many shots pile up."""
    fig = _pitch_base(left_label, right_label)
    xc = (_HEAT_XEDGES[:-1] + _HEAT_XEDGES[1:]) / 2
    yc = (_HEAT_YEDGES[:-1] + _HEAT_YEDGES[1:]) / 2
    z = np.where(grid > 0, grid, np.nan)
    fig.add_trace(go.Heatmap(
        x=xc, y=yc, z=z, zmin=0, zmax=max(zmax, 0.05),
        colorscale=[[0, 'rgba(55,0,60,0.08)'], [1, 'rgba(55,0,60,0.95)']],
        colorbar=dict(title=dict(text='xG/match', side='right'), thickness=10, len=0.6),
        hovertemplate='%{z:.2f} xG per match<extra></extra>', xgap=1, ygap=1))
    _pitch_arcs(fig)
    fig.update_layout(showlegend=False)
    return fig


def _profile_bars(profile, league, which, labels, high_is_good):
    comps = SHOT_COMPONENTS
    idx = [100 * profile[which][c] / league[c] if league[c] > 0 else 100 for c in comps]
    good = [(v >= 100) == high_is_good for v in idx]
    fig = go.Figure(go.Bar(
        y=[labels[c] for c in comps], x=idx, orientation='h',
        marker_color=[COLORS['success'] if g else COLORS['danger'] for g in good],
        text=[f"{v:.0f}" for v in idx], textposition='outside',
        customdata=[profile[which][c] for c in comps],
        hovertemplate='%{y}: %{x:.0f} (%{customdata:.2f} xG per match)<extra></extra>'))
    fig.add_vline(x=100, line_dash='dash', line_color='#999')
    fig.update_layout(template='plotly_white', height=280, showlegend=False,
                      xaxis=dict(range=[0, max(160, max(idx) * 1.15)], title='Index (100 = league average)',
                                 fixedrange=True),
                      yaxis=dict(autorange='reversed', fixedrange=True),
                      margin=dict(l=10, r=20, t=10, b=40))
    return fig


_SHOW_LABEL = {'all': 'shots', 'on_target': 'shots on target', 'goals': 'goals',
               'big': 'big chances'}


def _filter_map_shots(s, show, routes):
    comp_ok = []
    if 'open' in routes:
        comp_ok += ['op_centre', 'op_left', 'op_right']
    if 'cross' in routes:
        comp_ok.append('cross')
    if 'sp' in routes:
        comp_ok.append('set_piece')
    s = s[s['component'].isin(comp_ok)]
    if show == 'goals':
        s = s[s['is_goal']]
    elif show == 'on_target':
        s = s[s['result'].isin(['Goal', 'SavedShot'])]
    elif show == 'big':
        s = s[s['xg'] >= SHOT_BIG_CHANCE_XG]
    return s


@callback(
    [Output('sp-status', 'children'), Output('sp-map-created', 'figure'),
     Output('sp-map-conceded', 'figure'), Output('sp-bars-att', 'figure'),
     Output('sp-bars-def', 'figure'), Output('sp-team-table', 'data'),
     Output('sp-map-count', 'children')],
    [Input('visit-shot-profiles', 'data'), Input('sp-team', 'value'),
     Input('sp-show', 'value'), Input('sp-routes', 'value'),
     Input('sp-recent', 'value'), Input('sp-display', 'value')],
    prevent_initial_call=True
)
def update_shot_profiles(visit, team_name, show, routes, recent, display):
    _need_visit(visit)
    data = get_data()
    intel, note = _shot_intel_status(data)
    if intel is None:
        b = _blank_fig('Waiting for shot data')
        return note, b, b, b, b, [], ''
    teams_df = data.get('teams_df')
    tid = None
    if teams_df is not None and team_name:
        m = teams_df.loc[teams_df['name'] == team_name, 'id']
        tid = int(m.iloc[0]) if len(m) else None
    prof = intel['profiles'].get(tid) if tid is not None else None
    table = prepare_table_data(intel['team_table'], list(intel['team_table'].columns))
    if prof is None:
        b = _blank_fig('No shot data for this team yet')
        return note, b, b, b, b, table, ''

    s = intel['shots']
    s = s[s['component'] != 'penalty']
    team_s = s[(s['team_id'] == tid) | (s['opp_id'] == tid)]
    # Recency: this team's last N matches (maps only; the profile bars stay
    # season-long and shrunk, so a hot or cold patch can't swing them)
    order = (team_s[['match_id', 'kickoff']].drop_duplicates()
             .sort_values(['kickoff', 'match_id']))
    try:
        recent = int(recent or 0)
    except (TypeError, ValueError):
        recent = 0
    match_ids = order['match_id'].tolist()
    if recent > 0:
        match_ids = match_ids[-recent:]
    # Matches with zero shots on one side still count as matches played
    n_matches = len(match_ids) if recent > 0 else max(prof['n'], len(match_ids))
    team_s = team_s[team_s['match_id'].isin(match_ids)]
    team_s = _filter_map_shots(team_s, show or 'all', routes or [])
    made = team_s[team_s['team_id'] == tid]
    conc = team_s[team_s['opp_id'] == tid]

    # Opponents attack the top goal; the attacker's right (picture right) is
    # the defending team's left.
    if display == 'heat':
        g_made, g_conc = _heat_grid(made, n_matches), _heat_grid(conc, n_matches)
        zmax = float(max(g_made.max(initial=0), g_conc.max(initial=0)))
        created = _half_pitch_heat(g_made, zmax, 'Their left', 'Their right')
        conceded = _half_pitch_heat(g_conc, zmax, 'Their right', 'Their left')
    else:
        created = _half_pitch_fig(made, 'Their left', 'Their right')
        conceded = _half_pitch_fig(conc, 'Their right', 'Their left')

    def _summ(d):
        return (f"{len(d)} {_SHOW_LABEL.get(show, 'shots')}, "
                f"{int(d['is_goal'].sum())} goals, {d['xg'].sum():.1f} xG")
    scope = f"last {n_matches} matches" if recent > 0 else f"{n_matches} matches this season"
    count = (f"Showing {scope}. Created: {_summ(made)}. Conceded: {_summ(conc)}. "
             "Filters change the pitch maps only; the profile bars below always use the "
             "whole season.")
    att = _profile_bars(prof, intel['league'], 'created', COMP_LABEL_ATT, high_is_good=True)
    dfn = _profile_bars(prof, intel['league'], 'conceded', COMP_LABEL_DEF, high_is_good=False)
    return note, created, conceded, att, dfn, table, count


def _upcoming_by_team(data, n_gws):
    """{team_id: [(gw, opp_id, venue), ...]} over the next n gameweeks."""
    anchor = data.get('fixture_anchor_gw')
    if anchor is None:
        anchor = (data.get('next_gw_num') or 1) - 1
    scheduled = {f.get('event') for f in data.get('fixtures_data') or []}
    gws = [g for g in range(anchor + 1, anchor + 1 + n_gws) if g <= 38 and g in scheduled]
    out = {}
    for f in data.get('fixtures_data') or []:
        g = f.get('event')
        if g in gws:
            out.setdefault(f['team_h'], []).append((g, f['team_a'], 'H'))
            out.setdefault(f['team_a'], []).append((g, f['team_h'], 'A'))
    return gws, out


def _matchup_heatmap(intel, data, gws, fixtures_by_team):
    teams_df = data.get('teams_df')
    names = dict(zip(teams_df['id'], teams_df['name']))
    shorts = dict(zip(teams_df['id'], teams_df['short_name']))
    prof, league = intel['profiles'], intel['league']
    rows = []
    for tid in names:
        cells, fits = [], []
        for g in gws:
            fx = [f for f in fixtures_by_team.get(tid, []) if f[0] == g]
            if not fx:
                cells.append((None, 'BLANK', 'No fixture'))
                continue
            vals, texts, hovers = [], [], []
            for _, opp, venue in fx:
                res = shot_matchup(prof.get(tid), prof.get(opp), league)
                opp_s = shorts.get(opp, '?') + ('' if venue == 'H' else ' (A)')
                if res is None:
                    texts.append(opp_s)
                    hovers.append(f"vs {names.get(opp, '?')}: no shot data")
                    continue
                base, style, comps, edges = res
                fit = 100 * (style / base - 1) if base > 0 else 0.0
                vals.append(fit)
                best = max(edges, key=edges.get)
                worst = min(edges, key=edges.get)
                tag = f" {COMP_TAG[best]}" if edges[best] >= 0.03 else ''
                texts.append(f"{opp_s}<br>{fit:+.0f}%{tag}")
                hovers.append(
                    f"vs {names.get(opp, '?')} ({venue}): style fit {fit:+.0f}%<br>"
                    f"Expected npxG {style:.2f} vs {base:.2f} on strength alone<br>"
                    f"Biggest edge: {COMP_LABEL_ATT[best]} ({edges[best]:+.2f} xG)<br>"
                    f"Biggest drag: {COMP_LABEL_ATT[worst]} ({edges[worst]:+.2f} xG)")
            z = float(np.mean(vals)) if vals else None
            if z is not None:
                fits.append(z)
            if len(texts) == 1:
                text = texts[0]
            else:   # double gameweek: both opponents, averaged fit
                text = ' + '.join(t.split('<br>')[0] for t in texts)
                if z is not None:
                    text += f"<br>{z:+.0f}%"
            cells.append((z, text, '<br>—<br>'.join(hovers)))
        rows.append((names[tid], cells, float(np.mean(fits)) if fits else -999))
    rows.sort(key=lambda r: r[2], reverse=True)
    z = [[c[0] for c in r[1]] for r in rows]
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"GW{g}" for g in gws], y=[r[0] for r in rows],
        text=[[c[1] for c in r[1]] for r in rows],
        customdata=[[c[2] for c in r[1]] for r in rows],
        texttemplate='%{text}', textfont=dict(size=11, color='#333333'),
        colorscale=[[0, '#f2a9c1'], [0.5, '#f7f3f8'], [1, '#96d9b8']],
        zmin=-25, zmax=25, zmid=0, showscale=False, xgap=2, ygap=2,
        hovertemplate='<b>%{y}</b> %{x}<br>%{customdata}<extra></extra>'))
    cell_w = 84 if len(gws) > 3 else 104
    fig.update_layout(
        template='plotly_white', height=40 * len(rows) + 70,
        width=118 + cell_w * max(len(gws), 1) + 28,
        xaxis=dict(side='top', fixedrange=True), yaxis=dict(autorange='reversed', fixedrange=True),
        font=dict(family=FONT_FAMILY, size=12), margin=dict(l=110, r=18, t=40, b=10))
    return fig


def _fixture_index_text(fx, shorts, idx_fn):
    parts = []
    for g, opp, venue in fx:
        parts.append(f"{shorts.get(opp, '?')}{'' if venue == 'H' else '(A)'} {idx_fn(opp):.2f}")
    return ', '.join(parts)


@callback(
    [Output('mu-status', 'children'), Output('mu-validation', 'children'),
     Output('mu-heatmap', 'figure'), Output('mu-sp-table', 'data'),
     Output('mu-flank-table', 'data')],
    [Input('visit-matchups', 'data'), Input('mu-gws', 'value'),
     Input('mu-position', 'value'), Input('mu-minutes', 'value')],
    prevent_initial_call=True
)
def update_matchups(visit, n_gws, position, min_minutes):
    _need_visit(visit)
    data = get_data()
    intel, note = _shot_intel_status(data)
    if intel is None:
        return note, None, _blank_fig('Waiting for shot data'), [], []
    try:
        n_gws = max(1, min(6, int(n_gws or 4)))
    except (TypeError, ValueError):
        n_gws = 4
    min_minutes = 0 if min_minutes is None else min_minutes
    position = position or 'All'

    v = intel.get('validation')
    if v:
        better = v['mae_style'] < v['mae_base']
        val = html.P([
            html.Strong("Does it work? "),
            f"Tested out-of-sample on {v['n']} team-matches (each gameweek predicted only from earlier "
            f"ones): style-aware error {v['mae_style']:.3f} xG vs {v['mae_base']:.3f} for strength alone; "
            f"closer in {v['closer_pct']:.0f}% of cases. ",
            ("The style model is currently adding accuracy." if better else
             "The style model isn't beating strength alone yet, so treat these as tie-breakers, "
             "not headline calls."),
        ], style={'fontSize': '14px', 'color': COLORS['text_dark'], 'margin': '0'})
    else:
        val = html.P("Accuracy check: appears once most teams have 3+ matches of data, so each gameweek "
                     "can be predicted from earlier ones and scored. Until then, treat style fit as a "
                     "tie-breaker.", style={'fontSize': '14px', 'color': COLORS['text_light'], 'margin': '0'})

    gws, fx_by_team = _upcoming_by_team(data, n_gws)
    if not gws:
        return note, val, _blank_fig('No upcoming fixtures'), [], []
    heat = _matchup_heatmap(intel, data, gws, fx_by_team)

    teams_df = data.get('teams_df')
    shorts = dict(zip(teams_df['id'], teams_df['short_name']))
    prof, league = intel['profiles'], intel['league']
    dfa = data.get('df_active', pd.DataFrame())
    pl = intel['players']
    if pl is None or pl.empty or dfa.empty:
        return note, val, heat, [], []
    fpl_cols = ['id', 'web_name', 'team', 'team_name', 'position', 'price', 'ownership']
    j = pl.dropna(subset=['fpl_id']).merge(dfa[fpl_cols], left_on='fpl_id', right_on='id', how='inner')
    j = j[j['minutes'] >= min_minutes]
    j = j[j['position'].isin(['DEF', 'MID', 'FWD'])]
    if position != 'All':
        j = j[j['position'] == position]

    def sp_idx(opp):
        p = prof.get(opp)
        return p['conceded']['set_piece'] / league['set_piece'] if p and league['set_piece'] > 0 else 1.0

    sp_rows = []
    for r in j.itertuples(index=False):
        fx = fx_by_team.get(r.team, [])
        if not fx or not (r.sp_threat_90 > 0):
            continue
        sp_rows.append({
            'web_name': r.web_name, 'team_name': r.team_name, 'position': r.position,
            'price': r.price, 'sp_threat_90': r.sp_threat_90, 'head_pct': r.head_pct,
            'sp_created': int(r.sp_created), 'ownership': r.ownership,
            'fixtures': _fixture_index_text(fx, shorts, sp_idx),
            'horizon': r.sp_threat_90 * sum(sp_idx(o) for _, o, _ in fx),
        })
    sp_rows = sorted(sp_rows, key=lambda d: d['horizon'], reverse=True)[:40]

    s = intel['shots']
    np_s = s[s['component'] != 'penalty']
    ch_counts = np_s.groupby(['player_id', 'channel']).size().unstack(fill_value=0)
    flank_rows = []
    for r in j[j['side'].isin(['left', 'right'])].itertuples(index=False):
        fx = fx_by_team.get(r.team, [])
        if not fx:
            continue
        comp = 'op_' + r.side

        def fl_idx(opp, comp=comp):
            p = prof.get(opp)
            return p['conceded'][comp] / league[comp] if p and league[comp] > 0 else 1.0

        n_sh = int(ch_counts.loc[r.player_id].sum()) if r.player_id in ch_counts.index else 0
        n_side = int(ch_counts.loc[r.player_id].get(r.side, 0)) if n_sh else 0
        share = n_side / n_sh if n_sh >= 5 else 0.5   # too few shots: assume half
        xgi90 = (r.npxg_90 if pd.notna(r.npxg_90) else 0) + (r.xa_90 if pd.notna(r.xa_90) else 0)
        mults = [1 + share * (fl_idx(o) - 1) for _, o, _ in fx]
        flank_rows.append({
            'web_name': r.web_name, 'team_name': r.team_name, 'position': r.position,
            'side_label': _SIDE_LABEL.get(r.side, ''), 'price': r.price, 'xgi_90': xgi90,
            'channel_pct': 100 * share, 'ownership': r.ownership,
            'fixtures': _fixture_index_text(fx, shorts, fl_idx),
            'edge_pct': 100 * (float(np.mean(mults)) - 1), 'horizon': xgi90 * sum(mults),
        })
    flank_rows = sorted(flank_rows, key=lambda d: d['horizon'], reverse=True)[:40]
    sp_df = pd.DataFrame(sp_rows)
    fl_df = pd.DataFrame(flank_rows)
    return (note, val, heat,
            prepare_table_data(sp_df, list(sp_df.columns)) if not sp_df.empty else [],
            prepare_table_data(fl_df, list(fl_df.columns)) if not fl_df.empty else [])


@callback(
    [Output('cq-status', 'children'), Output('cq-scatter', 'figure'), Output('cq-table', 'data')],
    [Input('visit-chance-quality', 'data'), Input('cq-position', 'value'),
     Input('cq-team', 'value'), Input('cq-minutes', 'value')],
    prevent_initial_call=True
)
def update_chance_quality(visit, position, team, min_minutes):
    _need_visit(visit)
    data = get_data()
    intel, note = _shot_intel_status(data)
    if intel is None:
        return note, _blank_fig('Waiting for shot data'), []
    dfa = data.get('df_active', pd.DataFrame())
    pl = intel['players']
    if pl is None or pl.empty or dfa.empty:
        return note, _blank_fig('No player data yet'), []
    min_minutes = 0 if min_minutes is None else min_minutes
    fpl_cols = ['id', 'web_name', 'team_name', 'position', 'price', 'ownership']
    j = pl.dropna(subset=['fpl_id']).merge(dfa[fpl_cols], left_on='fpl_id', right_on='id', how='inner')
    j = j[(j['minutes'] >= min_minutes) & j['position'].isin(['DEF', 'MID', 'FWD'])]
    if position and position != 'All':
        j = j[j['position'] == position]
    if team and team != 'All':
        j = j[j['team_name'] == team]
    j = j.copy()
    j['side_label'] = j['side'].map(_SIDE_LABEL)
    sc = j[(j['shots'] >= 3) & j['xg_per_shot'].notna()]
    if sc.empty:
        fig = _blank_fig('Not enough shots for these filters')
    else:
        fig = px.scatter(sc, x='shots_90', y='xg_per_shot', color='position', size='npxg_90',
                         size_max=26, hover_name='web_name',
                         hover_data={'team_name': True, 'npxg_90': ':.2f', 'box_pct': ':.0f',
                                     'big_90': ':.2f', 'shots_90': ':.2f', 'xg_per_shot': ':.3f',
                                     'position': False},
                         labels={'shots_90': 'Shots per 90', 'xg_per_shot': 'xG per shot',
                                 'npxg_90': 'npxG/90', 'box_pct': 'Box %', 'big_90': 'Big chances/90',
                                 'team_name': 'Team'},
                         color_discrete_map={'DEF': COLORS['primary'], 'MID': COLORS['accent'],
                                             'FWD': COLORS['info']})
        fig.add_hline(y=float(sc['xg_per_shot'].median()), line_dash='dash', line_color='#999')
        fig.add_vline(x=float(sc['shots_90'].median()), line_dash='dash', line_color='#999')
        fig.update_layout(template='plotly_white', height=420, font=dict(family=FONT_FAMILY),
                          legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0.5, xanchor='center'))
    cols = ['web_name', 'team_name', 'position', 'price', 'minutes', 'shots_90', 'npxg_90',
            'xg_per_shot', 'box_pct', 'big_90', 'head_pct', 'chances_90', 'xa_90', 'cross_pct',
            'sp_threat_90', 'side_label', 'ownership']
    table = prepare_table_data(j.sort_values('npxg_90', ascending=False).head(150), cols)
    return note, (tidy_scatter(fig, 'Shots per 90', 'xG per shot', score=lambda x, y: y * 12 + x)
                  if fig.data else fig), table


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  Fantasy Premier League Analytics Hub")
    print("=" * 60)
    print(f"  Current Gameweek: {current_gw['name'] if current_gw else 'N/A'}")
    print(f"  Players loaded: {len(df)}")
    print(f"  Active players: {len(df_active)}")
    print("  Player histories loading in background...")
    print("  Features: Home, DefCon Bonus, Consistency, Defensive,")
    print("  xG/xA, Value, Form, Clean Sheets, Fixtures,")
    print("  Differentials, Captain Optimiser, Transfer Trends,")
    print("  Squad builder")
    print("=" * 60)
    print("\n  Starting server...")
    print("  Open http://127.0.0.1:8053 in your browser")
    print("=" * 60 + "\n")
    app.run(debug=True, port=8053)
