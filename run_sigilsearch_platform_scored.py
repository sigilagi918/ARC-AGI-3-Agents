#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from agents import Swarm

load_dotenv(dotenv_path='.env.example')
load_dotenv(dotenv_path='.env', override=True)

SCHEME = os.environ.get('SCHEME', 'http')
HOST = os.environ.get('HOST', 'localhost')
PORT = os.environ.get('PORT', '8001')
ROOT_URL = f'{SCHEME}://{HOST}' if (SCHEME, str(PORT)) in {('http', '80'), ('https', '443')} else f'{SCHEME}://{HOST}:{PORT}'
HEADERS = {'X-API-Key': os.getenv('ARC_API_KEY', ''), 'Accept': 'application/json'}


def configure(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_dir / 'sigilsearch_platform_scored.log', mode='a')],
    )


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(row, sort_keys=True, default=str) + '\n')


def scorecard_dict(scorecard: Any) -> dict[str, Any]:
    if scorecard is None:
        return {}
    if hasattr(scorecard, 'model_dump'):
        return scorecard.model_dump()
    if isinstance(scorecard, dict):
        return scorecard
    return json.loads(json.dumps(scorecard, default=str))


def game_card(scorecard: dict[str, Any], game_id: str) -> dict[str, Any]:
    cards = scorecard.get('cards') or {}
    if isinstance(cards, dict):
        card = cards.get(game_id) or cards.get(game_id.split('-')[0])
        if isinstance(card, dict):
            return card
    envs = scorecard.get('environments') or []
    if isinstance(envs, list):
        for env in envs:
            if isinstance(env, dict) and (env.get('id') == game_id or str(env.get('id', '')).startswith(game_id.split('-')[0])):
                return env
    return {}


def best_levels(card: dict[str, Any]) -> int:
    for key in ('levels_completed', 'level'):
        value = card.get(key)
        if isinstance(value, int):
            return value
    runs = card.get('runs') or []
    if isinstance(runs, list):
        vals = [run.get('levels_completed') for run in runs if isinstance(run, dict)]
        nums = [int(v) for v in vals if isinstance(v, int)]
        if nums:
            return max(nums)
    return 0


def is_solved(card: dict[str, Any]) -> bool:
    if bool(card.get('completed')):
        return True
    states = [str(s).upper() for s in card.get('states', [])]
    return any(s == 'WIN' or s.endswith('.WIN') or s.endswith('WIN') for s in states)


def fetch_games(prefixes: list[str]) -> list[str]:
    with requests.Session() as session:
        session.headers.update(HEADERS)
        response = session.get(f'{ROOT_URL}/api/games', timeout=30)
    response.raise_for_status()
    games = [str(game['game_id']) for game in response.json()]
    if prefixes:
        games = [game for game in games if any(game.startswith(prefix) for prefix in prefixes)]
    return games


def run_game(game_id: str, tags: list[str], close_retry_sleep: float) -> dict[str, Any]:
    last_error = None
    for attempt in range(1, 4):
        try:
            swarm = Swarm('sigilsearch', ROOT_URL, [game_id], tags=tags + [f'attempt-{attempt}'])
            scorecard = swarm.main()
            data = scorecard_dict(scorecard)
            card = game_card(data, game_id)
            return {
                'game_id': game_id,
                'ok': True,
                'card_id': data.get('card_id') or data.get('id'),
                'scorecard': data,
                'card': card,
                'solved': is_solved(card),
                'best_levels': best_levels(card),
                'attempt': attempt,
            }
        except Exception as exc:
            last_error = f'{type(exc).__name__}: {exc}'
            logging.exception('Run failed game=%s attempt=%s', game_id, attempt)
            time.sleep(close_retry_sleep * attempt)
    return {'game_id': game_id, 'ok': False, 'error': last_error, 'solved': False, 'best_levels': 0}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', default='', help='Comma-separated game prefixes; empty means all available games.')
    parser.add_argument('--sleep', type=float, default=8.0, help='Seconds between games.')
    parser.add_argument('--max-actions', type=int, default=120, help='SIGILSEARCH_MAX_ACTIONS for this scored run.')
    parser.add_argument('--tag', action='append', default=[])
    args = parser.parse_args()

    log_dir = Path(os.path.expanduser(os.environ.get('SIGIL_LOG_DIR', '~/arc3_logs')))
    configure(log_dir)
    if not HEADERS['X-API-Key']:
        logging.error('ARC_API_KEY is not set')
        return 2

    os.environ['SIGILSEARCH_MAX_ACTIONS'] = str(args.max_actions)
    prefixes = [part.strip() for part in args.games.split(',') if part.strip()]
    games = fetch_games(prefixes)
    events_path = log_dir / 'sigilsearch_platform_scored_events.jsonl'
    summary_path = log_dir / 'sigilsearch_platform_scored_summary.json'
    tags = ['sigilsearch-platform-scored', f'max-actions-{args.max_actions}'] + list(args.tag)

    logging.info('Starting scored SigilSearch platform run root=%s games=%d max_actions=%d', ROOT_URL, len(games), args.max_actions)
    results = []
    for index, game_id in enumerate(games, start=1):
        start = time.time()
        logging.info('[%d/%d] running %s', index, len(games), game_id)
        append_jsonl(events_path, {'type': 'start', 'index': index, 'total': len(games), 'game_id': game_id, 't': round(start, 3)})
        result = run_game(game_id, tags, close_retry_sleep=max(args.sleep, 8.0))
        result['seconds'] = round(time.time() - start, 3)
        results.append(result)
        append_jsonl(events_path, {'type': 'done', **{k: v for k, v in result.items() if k != 'scorecard'}})
        summary = {
            'root_url': ROOT_URL,
            'agent': 'sigilsearch',
            'max_actions': args.max_actions,
            'games_total': len(games),
            'games_done': len(results),
            'ok': sum(1 for item in results if item.get('ok')),
            'solved': sum(1 for item in results if item.get('solved')),
            'results': [{k: v for k, v in item.items() if k != 'scorecard'} for item in results],
            'updated': round(time.time(), 3),
        }
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding='utf-8')
        logging.info('[%d/%d] done %s ok=%s solved=%s levels=%s seconds=%.1f', index, len(games), game_id, result.get('ok'), result.get('solved'), result.get('best_levels'), result['seconds'])
        if index < len(games) and args.sleep > 0:
            time.sleep(args.sleep)
    return 0 if all(item.get('ok') for item in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
