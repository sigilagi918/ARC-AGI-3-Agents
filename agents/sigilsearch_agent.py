from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
from arcengine import FrameData, GameAction, GameState

from .agent import Agent

logger = logging.getLogger(__name__)

ACTION_PRIOR_NAMES = {
    "UP": 1,
    "DOWN": 2,
    "LEFT": 3,
    "RIGHT": 4,
    "ACTION": 5,
    "CLICK": 6,
    "UNDO": 7,
}


class SigilSearchAgent(Agent):
    """Online ARC-AGI-3 agent using SigilSearch-V style visual traces."""

    MAX_ACTIONS = int(os.environ.get("SIGILSEARCH_MAX_ACTIONS", "240"))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.MAX_ACTIONS = int(os.environ.get("SIGILSEARCH_MAX_ACTIONS", str(self.MAX_ACTIONS)))
        seed = int(os.environ.get("SIGILSEARCH_SEED", "918")) + abs(hash(self.game_id)) % 100000
        self.rng = random.Random(seed)
        self.last_raw: np.ndarray | None = None
        self.last_hash = ""
        self.last_action_id = 0
        self.last_action_data: dict[str, Any] | None = None
        self.last_level = 0
        self.hash_counts: Counter[str] = Counter()
        self.action_scores: defaultdict[int, float] = defaultdict(float)
        self.action_counts: Counter[int] = Counter()
        self.recent_actions: deque[int] = deque(maxlen=12)
        self.click_queue: deque[tuple[int, int, str]] = deque()
        self.priors = self._load_priors()
        self.exact_routes = self._load_exact_routes()
        self.exact_route_level = -1
        self.exact_route_index = 0
        self.trace_path = self._trace_path()
        self.trace_i = 0
        logger.info(
            "SigilSearchAgent game=%s max_actions=%s trace=%s priors=%s exact_levels=%s",
            self.game_id,
            self.MAX_ACTIONS,
            self.trace_path,
            dict(self.priors),
            sorted(self.exact_routes.keys()),
        )

    @property
    def name(self) -> str:
        return f"{self.game_id}.sigilsearch"

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    def choose_action(self, frames: list[FrameData], latest_frame: FrameData) -> GameAction:
        if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            action = GameAction.RESET
            action.reasoning = "sigilsearch reset/start"
            self._remember(action, None)
            return action

        raw = self._raw(latest_frame)
        level = int(getattr(latest_frame, "levels_completed", 0) or 0)
        self._observe(raw, level, latest_frame)

        graph = self._graph(raw, level)
        available = self._available_action_ids(latest_frame)
        self._refresh_clicks(graph, available)
        exact = self._next_exact_step(level, available)
        if exact is not None:
            action_id, data, reason = exact
        else:
            action_id, data, reason = self._select_action(available)
        if data and "x" in data and "y" in data:
            h, w = raw.shape[:2]
            data = {
                "x": max(0, min(int(data["x"]), w - 1)),
                "y": max(0, min(int(data["y"]), h - 1)),
            }

        action = GameAction.from_id(action_id)
        if data:
            action.set_data(data)
            action.reasoning = {"model": "sigilsearch-v", "reason": reason, "graph": graph["summary"]}
        else:
            action.reasoning = f"sigilsearch-v: {reason}"

        self._write_trace(
            "action_trace_to_policy",
            {"current_state": graph, "valid_actions": available, "recent_actions": list(self.recent_actions)},
            {"chosen_action": action.name, "action_id": action_id, "data": data or {}, "ranked_actions": self._rank(available)},
        )
        self._remember(action, data)
        self.last_raw = raw.copy()
        self.last_hash = self._hash(raw)
        self.last_level = level
        return action

    def _trace_path(self) -> Path:
        root = Path(os.path.expanduser(os.environ.get("SIGIL_LOG_DIR", "~/arc3_logs")))
        root.mkdir(parents=True, exist_ok=True)
        return root / "sigilsearch_api_traces.jsonl"

    def _load_priors(self) -> Counter[int]:
        path = Path(os.environ.get("SIGILSEARCH_TRAINING_PAIRS", "/home/nine1eight/Downloads/sigilsearch_v_training_pairs/sample_training_pairs.jsonl"))
        priors: Counter[int] = Counter()
        if not path.exists():
            return priors
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                output = json.loads(line).get("output", {})
                chosen = str(output.get("chosen_action", "")).upper()
                if chosen in ACTION_PRIOR_NAMES:
                    priors[ACTION_PRIOR_NAMES[chosen]] += 2
                for item in output.get("ranked_actions", []) or []:
                    name = str(item.get("action", "")).upper()
                    if name in ACTION_PRIOR_NAMES:
                        priors[ACTION_PRIOR_NAMES[name]] += float(item.get("score", 0.1))
        except Exception as exc:
            logger.warning("failed to load SigilSearch priors from %s: %s", path, exc)
        return priors

    def _load_exact_routes(self) -> dict[int, list[dict[str, Any]]]:
        paths = [
            Path(os.environ.get("SIGILSEARCH_EXACT_GLYPH_ROUTES", "/home/nine1eight/arc3_logs/sigilsearch_exact_glyph_routes.json")),
            Path(os.environ.get("SIGIL_PRIOR_PLAN_PATH", "/home/nine1eight/arc3_logs/sigil_arc3_prior_plans.json")),
        ]
        game_keys = [self.game_id, self.game_id.split("-")[0]]
        for path in paths:
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("failed to load exact routes from %s: %s", path, exc)
                continue
            if isinstance(data, dict) and "routes" in data and isinstance(data["routes"], dict):
                data = data["routes"]
            for key in game_keys:
                bucket = data.get(key) if isinstance(data, dict) else None
                if isinstance(bucket, dict):
                    parsed: dict[int, list[dict[str, Any]]] = {}
                    for route_level, route in bucket.items():
                        try:
                            level_id = int(route_level)
                        except (TypeError, ValueError):
                            continue
                        parsed[level_id] = [step for step in (self._parse_step(item) for item in route) if step]
                    if parsed:
                        return parsed
                if isinstance(bucket, list) and bucket:
                    route = bucket[0] if all(isinstance(item, list) for item in bucket) else bucket
                    parsed_route = [step for step in (self._parse_step(item) for item in route) if step]
                    if parsed_route:
                        return {0: parsed_route}
        return {}

    def _parse_step(self, item: Any) -> dict[str, Any] | None:
        if isinstance(item, dict):
            try:
                action_id = int(item.get("id"))
            except (TypeError, ValueError):
                return None
            step: dict[str, Any] = {"id": action_id}
            data = item.get("data")
            if isinstance(data, dict):
                clean = {k: int(v) for k, v in data.items() if k in {"x", "y"}}
                if clean:
                    step["data"] = clean
            step["glyph"] = item.get("glyph") or self._step_glyph(step)
            return step
        if not isinstance(item, str):
            return None
        name = item.strip().upper()
        match = re.fullmatch(r"CLICK\((\d+),(\d+)\)", name)
        if match:
            step = {"id": 6, "data": {"x": int(match.group(1)), "y": int(match.group(2))}}
            step["glyph"] = self._step_glyph(step)
            return step
        mapping = {"UP": 1, "DOWN": 2, "LEFT": 3, "RIGHT": 4, "INTERACT": 5, "SELECT": 5, "UNDO": 7}
        if name in mapping:
            step = {"id": mapping[name]}
            step["glyph"] = self._step_glyph(step)
            return step
        return None

    def _next_exact_step(self, level: int, available: list[int]) -> tuple[int, dict[str, int] | None, str] | None:
        if level != self.exact_route_level:
            self.exact_route_level = level
            self.exact_route_index = 0
        route = self.exact_routes.get(level)
        if not route or self.exact_route_index >= len(route):
            return None
        step = route[self.exact_route_index]
        action_id = int(step["id"])
        if action_id not in available:
            return None
        self.exact_route_index += 1
        data = step.get("data") if isinstance(step.get("data"), dict) else None
        reason = f"exact known glyph route level={level} step={self.exact_route_index}/{len(route)} glyph={step.get('glyph')}"
        self._write_trace(
            "glyph_to_plan",
            {"game_id": self.game_id, "level": level, "route_index": self.exact_route_index - 1, "glyph": step.get("glyph")},
            {"action_id": action_id, "data": data or {}, "source": "exact_known_moves"},
        )
        return action_id, data, reason

    @staticmethod
    def _step_glyph(step: dict[str, Any]) -> str:
        names = {1: "UP", 2: "DOWN", 3: "LEFT", 4: "RIGHT", 5: "INTERACT", 6: "CLICK", 7: "UNDO"}
        action_id = int(step.get("id", 0))
        if action_id == 6 and isinstance(step.get("data"), dict):
            data = step["data"]
            return f"[EXACT]->CLICK({int(data.get('x', 0))},{int(data.get('y', 0))})"
        return f"[EXACT]->{names.get(action_id, f'ACTION{action_id}')}"

    def _raw(self, frame: FrameData) -> np.ndarray:
        arr = np.array(frame.frame, dtype=np.int16)
        return arr[-1] if arr.ndim == 3 else arr

    def _available_action_ids(self, frame: FrameData) -> list[int]:
        ids: list[int] = []
        for item in getattr(frame, "available_actions", None) or []:
            try:
                if isinstance(item, GameAction):
                    ids.append(int(item.value))
                elif isinstance(item, dict):
                    ids.append(int(item.get("id", item.get("value"))))
                else:
                    ids.append(int(item))
            except Exception:
                continue
        if not ids:
            ids = [int(action.value) for action in GameAction if action is not GameAction.RESET]
        return sorted({x for x in ids if x > 0})

    def _graph(self, raw: np.ndarray, level: int) -> dict[str, Any]:
        flat = raw.reshape(-1)
        counts = np.bincount(flat, minlength=max(16, int(flat.max(initial=0)) + 1))
        bg = int(counts.argmax())
        objects: list[dict[str, Any]] = []
        h, w = raw.shape[:2]
        for color, count in enumerate(counts):
            if color == bg or count <= 0:
                continue
            ys, xs = np.where(raw == color)
            if len(xs) == 0:
                continue
            objects.append(
                {
                    "id": f"c{color}",
                    "color": int(color),
                    "pixels": int(count),
                    "centroid": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)],
                    "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                }
            )
        objects.sort(key=lambda item: (item["pixels"], item["color"]))
        return {
            "schema_version": "sigilsearch.v1",
            "game_id": self.game_id,
            "level": level,
            "grid_size": [int(w), int(h)],
            "background": bg,
            "objects": objects[:24],
            "summary": {"object_count": len(objects), "rare_colors": [obj["color"] for obj in objects[:8]], "hash": self._hash(raw)[:16]},
        }

    def _refresh_clicks(self, graph: dict[str, Any], available: list[int]) -> None:
        if 6 not in available or (self.click_queue and self.action_counter % 7 != 0):
            return
        for obj in graph["objects"][:8]:
            x, y = obj["centroid"]
            self.click_queue.append((max(0, min(63, int(round(x)))), max(0, min(63, int(round(y)))), f"color={obj['color']} pixels={obj['pixels']}"))

    def _observe(self, raw: np.ndarray, level: int, latest_frame: FrameData) -> None:
        current_hash = self._hash(raw)
        self.hash_counts[current_hash] += 1
        if self.last_raw is None or self.last_action_id <= 0:
            return
        changed = int(np.count_nonzero(raw != self.last_raw))
        level_gain = max(0, level - self.last_level)
        reward = 100.0 * level_gain + min(4.0, math.log1p(changed))
        if changed == 0:
            reward -= 2.0
        if self.hash_counts[current_hash] > 2:
            reward -= min(4.0, self.hash_counts[current_hash] - 1)
        if latest_frame.state is GameState.GAME_OVER:
            reward -= 8.0
        self.action_scores[self.last_action_id] += reward
        self.action_counts[self.last_action_id] += 1
        self._write_trace(
            "transition_to_glyph",
            {"before_hash": self.last_hash, "after_hash": current_hash, "action_id": self.last_action_id, "action_data": self.last_action_data or {}},
            {"glyph_trace": self._glyph(self.last_action_id, changed, level_gain), "reward": round(reward, 4), "changed_px": changed, "level_gain": level_gain},
        )

    def _select_action(self, available: list[int]) -> tuple[int, dict[str, int] | None, str]:
        if 6 in available and self.click_queue and self.hash_counts.get(self.last_hash, 0) >= 2:
            x, y, why = self.click_queue.popleft()
            return 6, {"x": x, "y": y}, f"click rare object after stall: {why}"
        ranked = self._rank(available)
        action_id = int(ranked[0]["id"]) if ranked else available[0]
        if action_id == 6 and self.click_queue:
            x, y, why = self.click_queue.popleft()
            return 6, {"x": x, "y": y}, f"click search candidate: {why}"
        return action_id, None, "ranked by SigilSearch visual reward/ucb prior"

    def _rank(self, available: list[int]) -> list[dict[str, Any]]:
        total = max(1, sum(self.action_counts.values()))
        out: list[dict[str, Any]] = []
        for action_id in available:
            count = self.action_counts[action_id]
            mean = self.action_scores[action_id] / max(1, count)
            ucb = math.sqrt(math.log(total + 1) / max(1, count))
            prior = 0.15 * float(self.priors.get(action_id, 0.0))
            penalty = 0.8 * list(self.recent_actions).count(action_id)
            if action_id == 6 and not self.click_queue:
                penalty += 2.0
            out.append({"id": action_id, "score": round(mean + ucb + prior - penalty, 5), "mean_reward": round(mean, 5), "count": int(count), "prior": round(prior, 5)})
        out.sort(key=lambda item: (-item["score"], item["count"], item["id"]))
        return out

    def _remember(self, action: GameAction, data: dict[str, Any] | None) -> None:
        action_id = int(action.value)
        self.last_action_id = action_id
        self.last_action_data = dict(data) if data else None
        if action_id > 0:
            self.recent_actions.append(action_id)

    def _write_trace(self, task_type: str, inp: dict[str, Any], out: dict[str, Any]) -> None:
        self.trace_i += 1
        row = {
            "schema_version": "sigilsearch.v1",
            "pair_id": f"{self.game_id}.live.{self.guid or 'noguid'}.{self.trace_i}",
            "task_type": task_type,
            "input": inp,
            "output": out,
            "metadata": {"split": "api-live", "source": "SigilSearchAgent", "game_id": self.game_id, "action_counter": self.action_counter, "t": round(time.time(), 3)},
        }
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    @staticmethod
    def _glyph(action_id: int, changed: int, level_gain: int) -> str:
        marker = "WIN" if level_gain else ("CHANGE" if changed else "UNKNOWN")
        return f"object frame -> ACTION{action_id} {marker}"

    @staticmethod
    def _hash(raw: np.ndarray) -> str:
        return str(hash(raw.tobytes()))
