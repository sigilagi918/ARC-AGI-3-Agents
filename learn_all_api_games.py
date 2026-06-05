#!/usr/bin/env python3
"""Run MyAgent across all available ARC-AGI-3 API games until solved.

This is intentionally a thin orchestration layer around the existing agent.
It keeps one game per scorecard so a slow or stuck game does not hide progress
on the rest of the set, and it writes resumable JSONL/JSON reports under
SIGIL_LOG_DIR.
"""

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


load_dotenv(dotenv_path=".env.example")
load_dotenv(dotenv_path=".env", override=True)

SCHEME = os.environ.get("SCHEME", "http")
HOST = os.environ.get("HOST", "localhost")
PORT = os.environ.get("PORT", "8001")

if (SCHEME == "http" and str(PORT) == "80") or (
    SCHEME == "https" and str(PORT) == "443"
):
    ROOT_URL = f"{SCHEME}://{HOST}"
else:
    ROOT_URL = f"{SCHEME}://{HOST}:{PORT}"

HEADERS = {
    "X-API-Key": os.getenv("ARC_API_KEY", ""),
    "Accept": "application/json",
}


def configure_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_dir / "learn_all_api_games.log", mode="a"),
        ],
    )


def fetch_games(prefixes: list[str] | None = None) -> list[str]:
    with requests.Session() as session:
        session.headers.update(HEADERS)
        response = session.get(f"{ROOT_URL}/api/games", timeout=30)
    response.raise_for_status()
    games = [str(game["game_id"]) for game in response.json()]
    if prefixes:
        games = [
            game
            for game in games
            if any(game.startswith(prefix) for prefix in prefixes)
        ]
    return sorted(set(games))


def scorecard_dict(scorecard: Any) -> dict[str, Any]:
    if scorecard is None:
        return {}
    if hasattr(scorecard, "model_dump"):
        return scorecard.model_dump()
    if isinstance(scorecard, dict):
        return scorecard
    return json.loads(json.dumps(scorecard, default=str))


def game_card(scorecard: dict[str, Any], game_id: str) -> dict[str, Any]:
    cards = scorecard.get("cards") or {}
    if isinstance(cards, dict):
        card = cards.get(game_id) or cards.get(game_id.split("-")[0])
        if card:
            return card

    environments = scorecard.get("environments") or []
    if isinstance(environments, list):
        for env in environments:
            if not isinstance(env, dict):
                continue
            if env.get("id") == game_id or str(env.get("id", "")).startswith(game_id.split("-")[0]):
                return env
    return {}


def is_win(card: dict[str, Any]) -> bool:
    if bool(card.get("completed")):
        return True
    states = [str(state).upper() for state in card.get("states", [])]
    if any(state.endswith("WIN") or state == "WIN" for state in states):
        return True
    runs = card.get("runs") or []
    if isinstance(runs, list) and any(isinstance(run, dict) and run.get("completed") for run in runs):
        return True
    level_count = card.get("level_count") or card.get("win_levels") or card.get("win_score")
    levels = card.get("levels_completed")
    if isinstance(level_count, int) and isinstance(levels, int):
        return levels >= level_count
    return False


def best_levels(card: dict[str, Any]) -> int:
    levels = card.get("levels_completed")
    if isinstance(levels, int):
        return levels
    runs = card.get("runs") or []
    run_levels = [run.get("levels_completed") for run in runs if isinstance(run, dict)]
    numeric_runs = [int(level) for level in run_levels if isinstance(level, int)]
    scores = card.get("scores", [])
    numeric_scores = [int(score) for score in scores if isinstance(score, int)]
    return max(numeric_runs + numeric_scores) if (numeric_runs or numeric_scores) else 0


def load_progress(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if isinstance(raw, dict):
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
    return {}


def save_progress(path: Path, progress: dict[str, dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(progress, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, event: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, sort_keys=True, default=str) + "\n")


def recording_dir() -> Path:
    return Path(os.environ.get("RECORDINGS_DIR", "recordings"))


def latest_recording_path(game_id: str) -> Path | None:
    rec_dir = recording_dir()
    if not rec_dir.exists():
        return None
    matches = list(rec_dir.glob(f"{game_id}.myagent.*.recording.jsonl"))
    if not matches:
        return None
    return max(matches, key=lambda path: path.stat().st_mtime)


def load_recording_frames(path: Path, max_frames: int = 20000) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(frames) >= max_frames:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                data = event.get("data") if isinstance(event, dict) else None
                if isinstance(data, dict):
                    frames.append(data)
    except OSError:
        return []
    return frames


def step_from_action_input(action_input: Any) -> dict[str, Any] | None:
    if not isinstance(action_input, dict):
        return None
    raw_id = action_input.get("id")
    try:
        action_id = int(raw_id)
    except (TypeError, ValueError):
        return None
    if action_id <= 0:
        return None
    step: dict[str, Any] = {"id": action_id}
    data = action_input.get("data")
    if isinstance(data, dict) and data:
        clean = {
            str(key): value
            for key, value in data.items()
            if key not in {"reasoning", "thought", "comment", "game_id"}
        }
        if clean:
            step["data"] = clean
    return step


def _levels_completed(frame: dict[str, Any]) -> int:
    value = frame.get("levels_completed", 0)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def extract_level_routes(frames: list[dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], int]:
    solved: dict[str, list[dict[str, Any]]] = {}
    partial: dict[str, list[dict[str, Any]]] = {}
    level = 0
    route: list[dict[str, Any]] = []
    max_level = 0

    for frame in frames:
        after = _levels_completed(frame)
        step = step_from_action_input(frame.get("action_input"))
        if step is not None:
            route.append(step)
            partial[str(level)] = list(route)
        if after > level:
            solved[str(level)] = list(route)
            max_level = max(max_level, after)
            level = after
            route = []
            partial.setdefault(str(level), [])
        else:
            max_level = max(max_level, after)

    if route:
        partial[str(level)] = list(route)
    return solved, partial, max_level


def action_step_from_name(action: Any) -> dict[str, Any] | None:
    text = str(action or "")
    if not text.startswith("ACTION"):
        return None
    try:
        action_id = int(text.replace("ACTION", "", 1))
    except ValueError:
        return None
    if action_id <= 0:
        return None
    return {"id": action_id}


def run_action_count(result: dict[str, Any]) -> int:
    card = result.get("card") if isinstance(result, dict) else {}
    if not isinstance(card, dict):
        return 0
    actions = card.get("actions")
    if isinstance(actions, int):
        return actions
    runs = card.get("runs") or []
    if isinstance(runs, list):
        counts = [run.get("actions") for run in runs if isinstance(run, dict)]
        numeric = [int(count) for count in counts if isinstance(count, int)]
        if numeric:
            return max(numeric)
    return 0


def observer_log_path(log_dir: Path) -> Path:
    configured = os.environ.get("SIGIL_OBSERVER_PATH")
    if configured:
        return Path(os.path.expanduser(configured))
    return log_dir / "sigil_observer_vector.jsonl"


def load_recent_action_outcomes(game_id: str, log_dir: Path, action_count: int) -> list[dict[str, Any]]:
    paths = [observer_log_path(log_dir), log_dir / "sigil_observer_vector.jsonl"]
    seen_paths: set[Path] = set()
    outcomes: list[dict[str, Any]] = []
    for path in paths:
        if path in seen_paths or not path.exists():
            continue
        seen_paths.add(path)
        current: list[dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if event.get("type") != "action_outcome" or event.get("game_id") != game_id:
                        continue
                    if action_step_from_name(event.get("action")) is None:
                        continue
                    current.append(event)
        except OSError:
            continue
        if current:
            outcomes = current
            break
    if action_count > 0:
        return outcomes[-action_count:]
    return outcomes[-512:]


def _event_level(event: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return max(0, int(event.get(key, default)))
    except (TypeError, ValueError):
        return default


def extract_outcome_routes(outcomes: list[dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], int]:
    solved: dict[str, list[dict[str, Any]]] = {}
    partial: dict[str, list[dict[str, Any]]] = {}
    routes: dict[str, list[dict[str, Any]]] = {}
    max_level = 0

    for event in outcomes:
        step = action_step_from_name(event.get("action"))
        if step is None:
            continue
        before = _event_level(event, "prev_level", _event_level(event, "level", 0))
        after = _event_level(event, "level", before)
        key = str(before)
        route = routes.setdefault(key, [])
        route.append(step)
        partial[key] = list(route)
        if after > before:
            solved[key] = list(route)
            routes.setdefault(str(after), [])
            partial.setdefault(str(after), [])
        max_level = max(max_level, before, after)
    return solved, partial, max_level


def _step_key(step: dict[str, Any]) -> str:
    return json.dumps(step, sort_keys=True, separators=(",", ":"))


def trimmed_route(route: list[dict[str, Any]], max_len: int = 96) -> list[dict[str, Any]]:
    if not route:
        return []
    out: list[dict[str, Any]] = []
    last_key = ""
    repeat_count = 0
    for step in route:
        key = _step_key(step)
        repeat_count = repeat_count + 1 if key == last_key else 1
        last_key = key
        if repeat_count <= 8:
            out.append(dict(step))
    return out[-max_len:]


def remap_route(route: list[dict[str, Any]], action_map: dict[int, int], max_len: int = 96) -> list[dict[str, Any]]:
    mapped: list[dict[str, Any]] = []
    for step in route:
        action_id = step.get("id")
        if isinstance(action_id, int) and action_id in action_map:
            new_step = dict(step)
            new_step["id"] = action_map[action_id]
            mapped.append(new_step)
        else:
            mapped.append(dict(step))
    return trimmed_route(mapped, max_len=max_len)


def synthesize_candidate_route(
    failed_level: int,
    solved: dict[str, list[dict[str, Any]]],
    partial: dict[str, list[dict[str, Any]]],
    max_len: int = 96,
) -> list[dict[str, Any]]:
    failed_partial = trimmed_route(partial.get(str(failed_level), []), max_len=max_len)
    previous = trimmed_route(solved.get(str(failed_level - 1), []), max_len=max_len)
    any_solved = trimmed_route(solved.get(str(max([int(k) for k in solved.keys()] or [0])), []), max_len=max_len) if solved else []

    candidates: list[list[dict[str, Any]]] = []
    if failed_partial:
        candidates.append(failed_partial)
        candidates.append(trimmed_route(failed_partial + failed_partial[-16:], max_len=max_len))
    if previous:
        candidates.append(previous)
        candidates.append(remap_route(previous, {1: 2, 2: 1}, max_len=max_len))
        candidates.append(remap_route(previous, {3: 4, 4: 3}, max_len=max_len))
        candidates.append(remap_route(previous, {1: 2, 2: 1, 3: 4, 4: 3}, max_len=max_len))
    if any_solved:
        candidates.append(any_solved)

    seen: set[str] = set()
    for candidate in candidates:
        if not candidate:
            continue
        key = "|".join(_step_key(step) for step in candidate)
        if key in seen:
            continue
        return candidate[:max_len]
    return []


def prior_cache_path(log_dir: Path) -> Path:
    configured = os.environ.get("SIGIL_PRIOR_PLAN_PATH")
    if configured:
        return Path(os.path.expanduser(configured))
    return log_dir / "sigil_arc3_prior_plans.json"


def load_prior_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def save_prior_cache(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def synthesize_failed_game_plan(
    game_id: str,
    result: dict[str, Any],
    log_dir: Path,
    events_path: Path,
) -> dict[str, Any]:
    rec_path = latest_recording_path(game_id)
    if rec_path is None:
        summary = {"planned": False, "reason": "no_recording", "game_id": game_id}
        append_jsonl(events_path, {"type": "mental_synthesis_skipped", **summary})
        return summary

    action_count = run_action_count(result)
    outcomes = load_recent_action_outcomes(game_id, log_dir, action_count)
    if outcomes:
        solved, partial, max_level = extract_outcome_routes(outcomes)
        source = "observer"
    else:
        frames = load_recording_frames(rec_path)
        solved, partial, max_level = extract_level_routes(frames)
        source = "recording"
    failed_level = max(int(result.get("best_levels", 0) or 0), max_level)
    candidate = synthesize_candidate_route(failed_level, solved, partial)
    planned = bool(candidate)

    stored_levels: list[str] = []
    if solved or candidate:
        path = prior_cache_path(log_dir)
        prior = load_prior_cache(path)
        cache_key = game_id.split("-")[0]
        bucket = prior.setdefault(cache_key, {})
        if isinstance(bucket, dict):
            for level, route in solved.items():
                compact = trimmed_route(route, max_len=128)
                existing = bucket.get(level)
                if compact and (not isinstance(existing, list) or len(compact) <= len(existing) or level not in bucket):
                    bucket[level] = compact
                    stored_levels.append(level)
            if candidate:
                bucket[str(failed_level)] = candidate
                stored_levels.append(str(failed_level))
            save_prior_cache(path, prior)

    summary = {
        "planned": planned,
        "game_id": game_id,
        "failed_level": failed_level,
        "candidate_len": len(candidate),
        "source": source,
        "action_count": action_count,
        "solved_levels": sorted(solved.keys(), key=lambda value: int(value)),
        "stored_levels": sorted(set(stored_levels), key=lambda value: int(value)),
        "recording": str(rec_path),
    }
    append_jsonl(events_path, {"type": "mental_synthesis_done", **summary})
    return summary


def run_one_game(game_id: str, tags: list[str]) -> dict[str, Any]:
    swarm = Swarm("myagent", ROOT_URL, [game_id], tags=tags)
    scorecard = swarm.main()
    data = scorecard_dict(scorecard)
    card = game_card(data, game_id)
    return {
        "scorecard": data,
        "card": card,
        "solved": is_win(card),
        "best_levels": best_levels(card),
        "card_id": data.get("card_id"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", default="", help="Comma-separated game id prefixes.")
    parser.add_argument("--max-passes", type=int, default=0, help="0 means run until solved.")
    parser.add_argument("--max-hours", type=float, default=0.0, help="0 means no wall-clock limit.")
    parser.add_argument("--max-actions", type=int, default=0, help="Per-game action cap; 0 keeps current env/default.")
    parser.add_argument("--stall-actions", type=int, default=-1, help="Per-level stall cap; -1 keeps current env/default.")
    parser.add_argument("--bfs-timeout", type=int, default=0, help="Per-level BFS timeout seconds; 0 keeps current env/default.")
    parser.add_argument("--bfs-scan-timeout", type=int, default=0, help="BFS action-scan timeout seconds; 0 keeps current env/default.")
    parser.add_argument("--sleep", type=float, default=2.0, help="Seconds between games.")
    parser.add_argument("--tag", action="append", default=[], help="Extra scorecard tag.")
    parser.add_argument("--retry-solved", action="store_true", help="Replay already solved games.")
    parser.add_argument("--mental-retry", dest="mental_retry", action="store_true", default=True, help="Synthesize a prior plan from failed recordings and retry once.")
    parser.add_argument("--no-mental-retry", dest="mental_retry", action="store_false", help="Disable failed-game synthesis retry.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    log_dir = Path(os.path.expanduser(os.environ.get("SIGIL_LOG_DIR", "~/arc3_logs")))
    configure_logging(log_dir)

    if not HEADERS["X-API-Key"]:
        logging.error("ARC_API_KEY is not set.")
        return 2

    progress_path = log_dir / "learn_all_api_games_progress.json"
    events_path = log_dir / "learn_all_api_games_events.jsonl"
    progress = load_progress(progress_path)

    prefixes = [part.strip() for part in args.games.split(",") if part.strip()]
    games = fetch_games(prefixes or None)
    if not games:
        logging.error("No API games returned for prefixes=%s", prefixes)
        return 2

    start = time.time()
    pass_no = 0
    base_tags = ["learn-all-api-games", "myagent"] + list(args.tag)
    if args.max_actions > 0:
        os.environ["SIGIL_MAX_ACTIONS_PER_GAME"] = str(args.max_actions)
    if args.stall_actions >= 0:
        os.environ["SIGIL_LEVEL_STALL_ACTIONS"] = str(args.stall_actions)
    if args.bfs_timeout > 0:
        os.environ["SIGIL_BFS_TIMEOUT"] = str(args.bfs_timeout)
    if args.bfs_scan_timeout > 0:
        os.environ["SIGIL_BFS_SCAN_TIMEOUT"] = str(args.bfs_scan_timeout)

    logging.info("Loaded %d API games from %s", len(games), ROOT_URL)

    while True:
        pass_no += 1
        unsolved = [
            game
            for game in games
            if args.retry_solved or not progress.get(game, {}).get("solved")
        ]
        if not unsolved:
            logging.info("All %d games are marked solved.", len(games))
            return 0
        if args.max_passes and pass_no > args.max_passes:
            logging.info("Reached max passes=%d with %d unsolved.", args.max_passes, len(unsolved))
            return 1
        if args.max_hours and (time.time() - start) / 3600.0 >= args.max_hours:
            logging.info("Reached max hours=%.2f with %d unsolved.", args.max_hours, len(unsolved))
            return 1

        logging.info("Starting pass %d over %d unsolved games.", pass_no, len(unsolved))
        for index, game_id in enumerate(unsolved, start=1):
            if args.max_hours and (time.time() - start) / 3600.0 >= args.max_hours:
                break
            run_start = time.time()
            event: dict[str, Any] = {
                "type": "game_run_start",
                "pass": pass_no,
                "index": index,
                "remaining": len(unsolved) - index,
                "game_id": game_id,
                "t": round(run_start, 3),
            }
            append_jsonl(events_path, event)
            logging.info("Pass %d [%d/%d] running %s", pass_no, index, len(unsolved), game_id)

            try:
                result = run_one_game(game_id, tags=base_tags + [f"pass-{pass_no}"])
                prior = progress.get(game_id, {})
                progress[game_id] = {
                    "game_id": game_id,
                    "solved": bool(result["solved"]),
                    "best_levels": max(int(prior.get("best_levels", 0) or 0), int(result["best_levels"])),
                    "last_levels": int(result["best_levels"]),
                    "last_card_id": result.get("card_id"),
                    "last_seconds": round(time.time() - run_start, 3),
                    "last_pass": pass_no,
                    "runs": int(prior.get("runs", 0) or 0) + 1,
                    "updated": round(time.time(), 3),
                }
                append_jsonl(
                    events_path,
                    {
                        "type": "game_run_done",
                        **progress[game_id],
                    },
                )
                save_progress(progress_path, progress)
                logging.info(
                    "Done %s solved=%s levels=%s seconds=%.1f",
                    game_id,
                    progress[game_id]["solved"],
                    progress[game_id]["last_levels"],
                    progress[game_id]["last_seconds"],
                )

                if args.mental_retry and not progress[game_id]["solved"]:
                    synthesis = synthesize_failed_game_plan(game_id, result, log_dir, events_path)
                    if synthesis.get("planned"):
                        retry_start = time.time()
                        append_jsonl(
                            events_path,
                            {
                                "type": "mental_retry_start",
                                "pass": pass_no,
                                "game_id": game_id,
                                "failed_level": synthesis.get("failed_level"),
                                "candidate_len": synthesis.get("candidate_len"),
                                "t": round(retry_start, 3),
                            },
                        )
                        logging.info(
                            "Mental retry %s level=%s candidate_len=%s",
                            game_id,
                            synthesis.get("failed_level"),
                            synthesis.get("candidate_len"),
                        )
                        retry_result = run_one_game(
                            game_id,
                            tags=base_tags + [f"pass-{pass_no}", "mental-retry"],
                        )
                        prior = progress.get(game_id, {})
                        progress[game_id] = {
                            **prior,
                            "game_id": game_id,
                            "solved": bool(retry_result["solved"]),
                            "best_levels": max(
                                int(prior.get("best_levels", 0) or 0),
                                int(retry_result["best_levels"]),
                            ),
                            "last_levels": int(retry_result["best_levels"]),
                            "last_card_id": retry_result.get("card_id"),
                            "last_seconds": round(time.time() - retry_start, 3),
                            "last_pass": pass_no,
                            "runs": int(prior.get("runs", 0) or 0) + 1,
                            "mental_retries": int(prior.get("mental_retries", 0) or 0) + 1,
                            "last_synthesis": synthesis,
                            "updated": round(time.time(), 3),
                        }
                        append_jsonl(
                            events_path,
                            {
                                "type": "mental_retry_done",
                                **progress[game_id],
                            },
                        )
                        save_progress(progress_path, progress)
                        logging.info(
                            "Mental retry done %s solved=%s levels=%s seconds=%.1f",
                            game_id,
                            progress[game_id]["solved"],
                            progress[game_id]["last_levels"],
                            progress[game_id]["last_seconds"],
                        )
            except KeyboardInterrupt:
                save_progress(progress_path, progress)
                raise
            except Exception as exc:
                prior = progress.get(game_id, {})
                progress[game_id] = {
                    **prior,
                    "game_id": game_id,
                    "solved": bool(prior.get("solved", False)),
                    "error": f"{type(exc).__name__}: {exc}",
                    "last_pass": pass_no,
                    "runs": int(prior.get("runs", 0) or 0) + 1,
                    "updated": round(time.time(), 3),
                }
                append_jsonl(events_path, {"type": "game_run_error", **progress[game_id]})
                save_progress(progress_path, progress)
                logging.exception("Failed %s", game_id)

            if args.sleep > 0:
                time.sleep(args.sleep)


if __name__ == "__main__":
    raise SystemExit(main())
