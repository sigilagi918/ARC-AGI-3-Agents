from __future__ import annotations

# =====================================================================
# GGUF-driven ARC-AGI-3 submission agent
# The policy is served locally through llama.cpp; no API AI calls are used.
# =====================================================================
import base64
import hashlib
import io
import json
import logging
import os
import random
import re
import subprocess
import tempfile
import textwrap
import threading
import time
import traceback
from typing import Any

from arcengine import FrameData, GameAction, GameState
from PIL import Image

from agents.agent import Agent
from agents.model_discovery import DEFAULT_GGUF_MODEL_PATH, format_gguf_candidates, resolve_gguf_model_path
from agents.reasoning_pipeline import (
    CandidateAction,
    CNNDetection,
    ContemplationDecision,
    ContemplationGateInputs,
    EvidencePacket,
    OCRObservation,
    PlanCandidate,
    RetraceResult,
    RewardTerms,
    SandboxContext,
    StepTrace,
    StoryboardFrame,
    TransitionSummary,
    choose_contemplation_mode,
    compute_sparse_reward,
)

logger = logging.getLogger(__name__)

# All MyAgent instances share one submission budget.  Swarm creates one agent
# per game concurrently, so an instance-local timer would allow the aggregate
# run to exceed Kaggle's wall-clock limit.
_SUBMISSION_STARTED_AT = time.monotonic()


class GemmaMechanicsAgent(Agent):
    """GGUF-powered ARC agent that emits one JSON action per step."""

    name = os.getenv("ARC_AGENT_NAME", "forge_v47_gemma31b_mechanics_reverse_engineer_local")

    MODEL_TO_GAME_ACTION = {
        "up": "ACTION1",
        "down": "ACTION2",
        "left": "ACTION3",
        "right": "ACTION4",
        "spacebar": "ACTION5",
        "click": "ACTION6",
        "undo": "ACTION7",
        "reset": "RESET",
    }
    GAME_TO_MODEL_ACTION = {
        game_name: model_name for model_name, game_name in MODEL_TO_GAME_ACTION.items()
    }
    MAX_ACTIONS = 200
    # Submission safety limits, matching the official GPT-OSS template style.
    # Swarm runs one thread per game; each thread must finish so the scorecard can close.
    GAME_TIME_LIMIT_S = 8 * 60 * 60
    FIRST_ACTION_DEADLINE_S = 14 * 60
    LLM_REQUEST_TIMEOUT_S = 400
    GLOBAL_TIME_LIMIT_SECONDS = 9 * 60 * 60
    GLOBAL_SHUTDOWN_RESERVE_SECONDS = 20 * 60
    MODEL_PATH = os.getenv("GGUF_MODEL_PATH", DEFAULT_GGUF_MODEL_PATH)
    MAX_HISTORY = 12
    MAX_FRAME_MEMORY = 11
    ACTION_CONTEXT_FRAMES = 4
    REFLECTION_INTERVAL = 10
    MAX_REFLECTION_CHARS = 1800
    MAX_PLAN_ACTIONS = 4
    FRAME_BORDER_IGNORE = 3
    MAX_NEW_TOKENS = 1024
    REPAIR_MAX_NEW_TOKENS = 256
    REFLECTION_MAX_NEW_TOKENS = 10000
    LEVEL_CONTEMPLATION_TOKENS = 10000
    MAX_LEVEL_CONTEMPLATION_CHARS = 6000
    FRAME_IMAGE_SCALE = 8
    ACTION_CANDIDATES = 3
    ARBITER_MAX_NEW_TOKENS = 512
    DEFAULT_TRACE_PATH = "/kaggle/working/llm_inference_trace.jsonl"
    LLAMA_CLI_PATH = os.getenv("LLAMA_CLI_PATH", "/home/nine1eight/llama.cpp/build/bin/llama-cli")
    GGUF_MODEL_PATH = MODEL_PATH
    ARC_PALETTE = [
        (0, 0, 0),
        (0, 116, 217),
        (255, 65, 54),
        (46, 204, 64),
        (255, 220, 0),
        (170, 170, 170),
        (240, 18, 190),
        (255, 133, 27),
        (127, 219, 255),
        (135, 12, 37),
        (57, 204, 204),
        (177, 13, 201),
        (1, 255, 112),
        (133, 20, 75),
        (61, 153, 112),
        (221, 221, 221),
    ]
    LABEL_GLYPHS = {
        " ": ["000", "000", "000", "000", "000"],
        "0": ["111", "101", "101", "101", "111"],
        "1": ["010", "110", "010", "010", "111"],
        "2": ["111", "001", "111", "100", "111"],
        "3": ["111", "001", "111", "001", "111"],
        "4": ["101", "101", "111", "001", "001"],
        "5": ["111", "100", "111", "001", "111"],
        "6": ["111", "100", "111", "101", "111"],
        "7": ["111", "001", "010", "010", "010"],
        "8": ["111", "101", "111", "101", "111"],
        "9": ["111", "101", "111", "001", "111"],
        "E": ["111", "100", "111", "100", "111"],
        "P": ["111", "101", "111", "100", "100"],
        "S": ["111", "100", "111", "001", "111"],
        "T": ["111", "010", "010", "010", "010"],
    }
    _client: Any = None
    _served_model: str | None = None
    _server_process: subprocess.Popen[bytes] | None = None
    _server_log: Any = None
    _server_lock = threading.Lock()
    _gguf_startup_error: str | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        seed_material = ":".join(
            [
                os.getenv("ARC_AGENT_NAME", self.name),
                str(self.game_id),
                os.getenv("AGENT_RANDOM_SEED", "0"),
            ]
        )
        seed = int(hashlib.sha1(seed_material.encode("utf-8")).hexdigest()[:12], 16)
        self.rng = random.Random(seed)
        self.history: list[dict[str, Any]] = []
        self.frame_memory: list[dict[str, Any]] = []
        self.pending_actions: list[dict[str, Any]] = []
        self.last_plan_summary = ""
        self.reflection_buffer: list[dict[str, Any]] = []
        self.reflection_memory_path = self._reflection_memory_path()
        self.reflection_memory = self._load_reflection_memory()
        self.reflections_completed = 0
        self.level_contemplations: dict[int, str] = {}
        self.level_contemplation_tokens_used: dict[int, int] = {}
        self.current_level_number = 1
        self.failed_state_actions: dict[str, set[str]] = {}
        self._game_started_monotonic = time.monotonic()
        self._deadline_hit = False
        self.pipeline_trace_path = self._pipeline_trace_path()
        self.last_evidence_packet: EvidencePacket | None = None
        self.last_contemplation_decision = ContemplationDecision(False, "short", "startup")
        self.current_plan_candidate: PlanCandidate | None = None
        self.last_retrace_result: RetraceResult | None = None
        self.last_reward_terms: RewardTerms | None = None
        self.repeat_streak = 0
        self.no_change_streak = 0

    def _reflection_memory_path(self) -> str:
        default_dir = (
            "/kaggle/working/agent_memory"
            if os.path.isdir("/kaggle/working")
            else os.path.join(os.getcwd(), "agent_memory")
        )
        base_dir = os.getenv("LLM_MEMORY_DIR", default_dir)
        safe_game_id = "".join(
            char if char.isalnum() or char in "-_" else "_" for char in self.game_id
        )
        return os.path.join(base_dir, f"{safe_game_id}.md")

    def _load_reflection_memory(self) -> str:
        try:
            with open(self.reflection_memory_path, "r", encoding="utf-8") as memory_file:
                memory = memory_file.read().strip()
            if memory:
                return memory[: self.MAX_REFLECTION_CHARS]
        except OSError:
            pass
        return "# Agent Memory\n\nNo reflection has been completed yet."

    @classmethod
    def _global_deadline(cls) -> float:
        try:
            limit = float(
                os.getenv(
                    "AGENT_GLOBAL_TIME_LIMIT_SECONDS",
                    str(cls.GLOBAL_TIME_LIMIT_SECONDS),
                )
            )
        except ValueError:
            limit = float(cls.GLOBAL_TIME_LIMIT_SECONDS)
        try:
            reserve = float(
                os.getenv(
                    "AGENT_GLOBAL_SHUTDOWN_RESERVE_SECONDS",
                    str(cls.GLOBAL_SHUTDOWN_RESERVE_SECONDS),
                )
            )
        except ValueError:
            reserve = float(cls.GLOBAL_SHUTDOWN_RESERVE_SECONDS)
        return _SUBMISSION_STARTED_AT + max(0.0, limit - max(0.0, reserve))

    @classmethod
    def _remaining_global_seconds(cls) -> float:
        return max(0.0, cls._global_deadline() - time.monotonic())

    @classmethod
    def _load_gguf_once(cls) -> None:
        if cls._client is not None and cls._served_model is not None:
            return

        with cls._server_lock:
            if cls._client is not None and cls._served_model is not None:
                return
            cli_path = os.getenv("LLAMA_CLI_PATH", cls.LLAMA_CLI_PATH)
            model_path = resolve_gguf_model_path()
            if not os.path.exists(cli_path):
                raise FileNotFoundError(f"llama-cli not found: {cli_path}")
            cls._client = {"cli_path": cli_path, "model_path": model_path}
            cls._served_model = model_path
            logger.info(
                "Using local GGUF model via llama.cpp: %s (top local candidates: %s)",
                model_path,
                format_gguf_candidates(),
            )

    @classmethod
    def _ensure_gguf_available(cls) -> None:
        if cls._gguf_startup_error is not None:
            raise RuntimeError(
                f"GGUF inference disabled after startup failure: {cls._gguf_startup_error}"
            )
        try:
            cls._load_gguf_once()
        except Exception as exc:
            cls._gguf_startup_error = f"{type(exc).__name__}: {exc}"
            raise

    def _pipeline_trace_path(self) -> str:
        configured = os.getenv("LLM_PIPELINE_TRACE_PATH", "").strip()
        if configured:
            return os.path.expanduser(configured)
        base_trace = os.getenv("LLM_TRACE_PATH", self.DEFAULT_TRACE_PATH)
        base_dir = os.path.dirname(base_trace) or "."
        return os.path.join(base_dir, "reasoning_pipeline_trace.jsonl")

    def _contemplation_budget_total(self) -> int:
        try:
            return max(0, int(os.getenv("LLM_LEVEL_CONTEMPLATION_TOKENS", str(self.LEVEL_CONTEMPLATION_TOKENS))))
        except ValueError:
            return self.LEVEL_CONTEMPLATION_TOKENS

    def _contemplation_budget_remaining(self) -> int:
        return max(0, self._contemplation_budget_total() - sum(self.level_contemplation_tokens_used.values()))

    def _ocr_observations(self, latest_frame: FrameData) -> list[OCRObservation]:
        return []

    def _cnn_detections(self, latest_frame: FrameData) -> list[CNNDetection]:
        return []

    def _candidate_click_points(self, latest_frame: FrameData, limit: int = 4) -> list[tuple[int, int]]:
        grid = latest_frame.frame[-1] if latest_frame.frame else []
        allowed = {
            (x, y)
            for y, row in enumerate(grid[:64])
            for x, value in enumerate(row[:64])
            if int(value) != 0
        }
        centers = self._component_centers(allowed) if allowed else []
        if not centers:
            centers = [self._pick_interesting_coordinate(latest_frame.frame, latest_frame)]
        deduped: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for point in centers:
            if point in seen:
                continue
            seen.add(point)
            deduped.append(point)
            if len(deduped) >= limit:
                break
        return deduped

    def _candidate_action_contracts(self, latest_frame: FrameData) -> list[CandidateAction]:
        actions: list[CandidateAction] = []
        for raw_name in self._available_action_names(latest_frame):
            if raw_name == "ACTION6":
                for x, y in self._candidate_click_points(latest_frame):
                    actions.append(
                        CandidateAction(
                            name="ACTION6",
                            x=x,
                            y=y,
                            reasoning="candidate_click",
                            expected_effect="test or exploit a clickable non-background region",
                        )
                    )
            else:
                actions.append(
                    CandidateAction(
                        name=raw_name,
                        reasoning="legal_action",
                        expected_effect="probe or advance the current mechanics hypothesis",
                    )
                )
        return actions

    def _transition_summary_from_memory(self, latest_frame: FrameData) -> TransitionSummary | None:
        if len(self.frame_memory) < 2:
            return None
        before = self.frame_memory[-2]
        after = self.frame_memory[-1]
        descriptor = self._transition_descriptor(before["frame"], after["frame"])
        frame_sig = self._frame_signature(after["frame"])
        area = max(1, int(frame_sig.get("height", 0)) * int(frame_sig.get("width", 0)))
        return TransitionSummary(
            from_step=before.get("step"),
            to_step=after.get("step"),
            changed_pixels=int(descriptor.get("changed_pixels", 0) or 0),
            change_ratio=round(float(descriptor.get("changed_pixels", 0) or 0) / area, 4),
            repeated_state=bool(any(item.get("frame_hash") == after.get("frame_hash") for item in self.frame_memory[:-1])),
            no_change=not bool(descriptor.get("changed_pixels", 0)),
            changed_regions=[
                {"x": pt[0], "y": pt[1], "before": pt[2], "after": pt[3]}
                for pt in descriptor.get("changed_point_samples", [])
            ],
            changed_objects=list(descriptor.get("after_top_components", []))[:6],
        )

    def _sandbox_context(self) -> SandboxContext | None:
        if self.last_retrace_result is None:
            return None
        return SandboxContext(
            last_match_score=self.last_retrace_result.match_score,
            last_mismatch_tags=list(self.last_retrace_result.mismatch_tags),
            last_adjustment=self.last_retrace_result.recommended_adjustment,
        )

    def _policy_flags(self) -> dict[str, Any]:
        return {
            "no_priors": str(os.getenv("SIGIL_USE_PRIOR_PLAN_CACHE", "0")).strip().lower() not in {"1", "true", "yes", "on"},
            "exact_route_disabled": True,
            "bfs_enabled": str(os.getenv("ORPP_USE_BFS", "0")).strip().lower() in {"1", "true", "yes", "on"},
            "contemplation_budget_left": self._contemplation_budget_remaining(),
            "short_plan_in_progress": bool(self.pending_actions),
        }

    def _build_evidence_packet(self, latest_frame: FrameData) -> EvidencePacket:
        return EvidencePacket(
            game_id=self.game_id,
            step=self.action_counter,
            level_index=self._current_level_index(latest_frame),
            state=latest_frame.state.name,
            frame_hash=self._frame_hash(latest_frame.frame),
            frame_descriptor=self._frame_descriptor(latest_frame.frame),
            candidate_actions=self._candidate_action_contracts(latest_frame),
            transition_summary=self._transition_summary_from_memory(latest_frame),
            ocr_summary=self._ocr_observations(latest_frame),
            cnn_summary=self._cnn_detections(latest_frame),
            reflection_memory=self.reflection_memory,
            sandbox_context=self._sandbox_context(),
            policy_flags=self._policy_flags(),
        )

    def _storyboard_frames_from_parsed(
        self,
        parsed: dict[str, Any],
        candidate_actions: list[CandidateAction],
    ) -> list[StoryboardFrame]:
        storyboard = parsed.get("video_storyboard")
        frames: list[StoryboardFrame] = []
        if isinstance(storyboard, list):
            for index, item in enumerate(storyboard[: self._max_plan_actions()], start=1):
                if not isinstance(item, dict):
                    continue
                action = candidate_actions[index - 1] if index - 1 < len(candidate_actions) else None
                frames.append(
                    StoryboardFrame(
                        index=index,
                        caption=str(item.get("caption", f"Frame {index}")),
                        predicted_change=str(item.get("predicted_change", parsed.get("plan_summary", ""))),
                        action=action,
                        expected_frame_hash=str(item.get("expected_frame_hash", "")),
                    )
                )
        if frames:
            return frames
        return [
            StoryboardFrame(
                index=index,
                caption=f"Execute {action.name}",
                predicted_change=str(parsed.get("plan_summary", "")),
                action=action,
            )
            for index, action in enumerate(candidate_actions[: self._max_plan_actions()], start=1)
        ]

    def _build_plan_candidate(
        self,
        parsed: dict[str, Any],
        latest_frame: FrameData,
        token_mode: str,
    ) -> PlanCandidate:
        raw_actions = parsed.get("actions")
        if not isinstance(raw_actions, list):
            raw_action = parsed.get("action")
            raw_actions = [{"name": raw_action}] if raw_action else []
        candidate_actions: list[CandidateAction] = []
        for raw_spec in raw_actions[: self._max_plan_actions()]:
            if not isinstance(raw_spec, dict):
                raw_spec = {"name": raw_spec}
            normalized_name = self._normalize_action_name(str(raw_spec.get("name", "")))
            if not normalized_name:
                continue
            candidate_actions.append(
                CandidateAction(
                    name=normalized_name,
                    x=(self._clamp_coordinate(raw_spec.get("x", 0)) if normalized_name == "ACTION6" else None),
                    y=(self._clamp_coordinate(raw_spec.get("y", 0)) if normalized_name == "ACTION6" else None),
                    reasoning=str(parsed.get("mechanics_hypothesis", parsed.get("reasoning", "")))[:400],
                    expected_effect=str(parsed.get("board_change_assessment", parsed.get("plan_summary", "")))[:300],
                )
            )
        sources = ["frame", "transition", "memory"]
        if self.last_evidence_packet and self.last_evidence_packet.ocr_summary:
            sources.append("ocr")
        if self.last_evidence_packet and self.last_evidence_packet.cnn_summary:
            sources.append("cnn")
        return PlanCandidate(
            frame_reverse_engineering=str(parsed.get("frame_reverse_engineering", parsed.get("object_detection", "")))[:800],
            mechanics_hypothesis=str(parsed.get("mechanics_hypothesis", ""))[:800],
            plan_summary=str(parsed.get("plan_summary", ""))[:500],
            video_storyboard=self._storyboard_frames_from_parsed(parsed, candidate_actions),
            actions=candidate_actions,
            expected_outcome={
                "predicted_frame_hash": str(parsed.get("expected_frame_hash", "")),
                "predicted_level_delta": int(parsed.get("predicted_level_delta", 0) or 0),
                "plan_length": len(candidate_actions),
                "current_frame_hash": self._frame_hash(latest_frame.frame),
            },
            confidence=self._coerce_confidence(parsed.get("confidence")),
            token_mode="long" if token_mode == "long" else "short",
            sources=sources,
        )

    def _retrace_plan_candidate(
        self,
        latest_frame: FrameData,
        plan_candidate: PlanCandidate | None,
    ) -> RetraceResult:
        if plan_candidate is None or not plan_candidate.actions:
            return RetraceResult(match_score=0.0, mismatch_tags=["empty_plan"], recommended_adjustment="fallback_to_single_legal_action")
        mismatch_tags: list[str] = []
        score = 0.55
        first = plan_candidate.actions[0]
        try:
            action = GameAction.RESET if first.name == "RESET" else GameAction.from_name(first.name)
        except ValueError:
            return RetraceResult(
                predicted_actions=plan_candidate.actions,
                executed_prefix=[],
                match_score=0.0,
                mismatch_tags=["unknown_action"],
                recommended_adjustment="fallback_to_single_legal_action",
            )
        if action is not GameAction.RESET and not self._is_action_available(latest_frame, action):
            mismatch_tags.append("unavailable_action")
            score -= 0.45
        if self._model_action_name(action) in self._ineffective_actions_for_current_state(latest_frame):
            mismatch_tags.append("known_failed_action")
            score -= 0.25
        if action.is_complex():
            spec = {"x": first.x or 0, "y": first.y or 0}
            if self._click_near_failed(spec, latest_frame):
                mismatch_tags.append("near_failed_click")
                score -= 0.15
            grid = latest_frame.frame[-1] if latest_frame.frame else []
            x = self._clamp_coordinate(first.x or 0)
            y = self._clamp_coordinate(first.y or 0)
            if not grid or y >= len(grid) or x >= len(grid[y]):
                mismatch_tags.append("out_of_bounds_click")
                score -= 0.25
            elif int(grid[y][x]) == 0:
                mismatch_tags.append("blank_click")
                score -= 0.10
        if plan_candidate.confidence < 0.55:
            mismatch_tags.append("low_confidence")
            score -= 0.05
        if len(plan_candidate.actions) > 2:
            mismatch_tags.append("long_plan_prefix")
            score -= 0.05
        score = max(0.0, min(1.0, score))
        prefix_len = 1 if score < 0.75 else min(2, len(plan_candidate.actions))
        return RetraceResult(
            predicted_actions=plan_candidate.actions,
            executed_prefix=plan_candidate.actions[:prefix_len],
            predicted_level_delta=int(plan_candidate.expected_outcome.get("predicted_level_delta", 0) or 0),
            predicted_changed_pixels=0,
            predicted_frame_hash=str(plan_candidate.expected_outcome.get("predicted_frame_hash", "")),
            match_score=round(score, 4),
            mismatch_tags=mismatch_tags,
            recommended_adjustment=(
                "execute_single_action_then_reobserve"
                if score < 0.75
                else "execute_validated_short_prefix"
            ),
        )

    def _make_step_trace(self, latest_frame: FrameData, action: GameAction) -> StepTrace:
        evidence = self.last_evidence_packet or self._build_evidence_packet(latest_frame)
        executed_action = CandidateAction(
            name=action.name,
            x=self._action_data_dict(action).get("x"),
            y=self._action_data_dict(action).get("y"),
            reasoning=str(getattr(action, "reasoning", ""))[:400],
        )
        return StepTrace(
            evidence=evidence,
            contemplation=self.last_contemplation_decision,
            plan_candidate=self.current_plan_candidate,
            retrace=self.last_retrace_result,
            executed_action=executed_action,
            observed_outcome={},
            notes=[f"step={self.action_counter}", f"state={latest_frame.state.name}"],
        )

    def _write_pipeline_trace(self, trace: StepTrace) -> None:
        try:
            trace_dir = os.path.dirname(self.pipeline_trace_path)
            if trace_dir:
                os.makedirs(trace_dir, exist_ok=True)
            with open(self.pipeline_trace_path, "a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps(trace.to_dict(), ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            logger.warning("Failed to write reasoning pipeline trace: %s", exc)

    @property
    def game_elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self._game_started_monotonic)

    @property
    def game_time_remaining_s(self) -> float:
        limit = float(os.getenv("GAME_TIME_LIMIT_S", str(self.GAME_TIME_LIMIT_S)))
        if limit <= 0:
            return self._remaining_global_seconds()
        return max(0.0, min(limit - self.game_elapsed_s, self._remaining_global_seconds()))

    def _mark_deadline_hit(self, reason: str) -> None:
        if not self._deadline_hit:
            logger.info(
                "%s for %s after %s actions and %.2fs",
                reason,
                self.game_id,
                self.action_counter,
                self.game_elapsed_s,
            )
        self._deadline_hit = True

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        if latest_frame.state is GameState.WIN:
            return True
        if self._remaining_global_seconds() <= 0:
            self._mark_deadline_hit("Global submission time budget exhausted")
            return True
        if self._deadline_hit:
            return True
        # Always allow the first RESET action; the gateway needs early activity.
        if self.action_counter == 0:
            return False
        if self.game_time_remaining_s <= 0:
            self._mark_deadline_hit("Per-game time limit reached")
            return True
        return False

    def choose_action(self, frames: list[FrameData], latest_frame: FrameData) -> GameAction:
        prompt = ""
        response_text = ""
        timings: dict[str, float] = {}
        turn_start = time.perf_counter()
        try:
            if self._remaining_global_seconds() <= 0:
                action = GameAction.RESET
                action.reasoning = "Global submission time budget exhausted."
                return action
            if self.action_counter == 0:
                startup_elapsed_s = time.monotonic() - _SUBMISSION_STARTED_AT
                first_action_deadline_s = float(
                    os.getenv("FIRST_ACTION_DEADLINE_S", str(self.FIRST_ACTION_DEADLINE_S))
                )
                if startup_elapsed_s > first_action_deadline_s:
                    logger.warning(
                        "First action for %s selected after %.2fs, past %.2fs target",
                        self.game_id,
                        startup_elapsed_s,
                        first_action_deadline_s,
                    )
                action = GameAction.RESET
                action.reasoning = "Initial RESET before slow model startup."
                return action
            if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
                self.pending_actions = []
                action = GameAction.RESET
                action.reasoning = "Environment requires RESET before play."
                return action
            if self.game_time_remaining_s <= 0:
                self._mark_deadline_hit("Per-game time limit reached before LLM action")
                return self._fallback_action(latest_frame, "Per-game time limit reached.")

            # The gateway receives RESET before potentially slow model startup.
            self._ensure_gguf_available()

            stage_start = time.perf_counter()
            self._observe_frame(latest_frame)
            timings["observe_frame"] = time.perf_counter() - stage_start

            evidence_packet = self._build_evidence_packet(latest_frame)
            self.last_evidence_packet = evidence_packet
            self.last_contemplation_decision = choose_contemplation_mode(
                ContemplationGateInputs(
                    new_level=self._current_level_index(latest_frame) not in self.level_contemplations,
                    no_change_streak=self.no_change_streak,
                    repeat_streak=self.repeat_streak,
                    candidate_confidence=1.0,
                    retrace_match_score=self.last_retrace_result.match_score if self.last_retrace_result else 1.0,
                    sandbox_failed=bool(self.last_retrace_result and "sandbox_failed" in self.last_retrace_result.mismatch_tags),
                    salient_ui_change=bool(evidence_packet.ocr_summary or evidence_packet.cnn_summary),
                    budget_remaining_tokens=self._contemplation_budget_remaining(),
                    global_seconds_remaining=self._remaining_global_seconds(),
                    short_plan_in_progress=bool(self.pending_actions),
                )
            )
            if self.last_contemplation_decision.should_run and self.last_contemplation_decision.mode == "long":
                self._ensure_level_contemplation(latest_frame)

            reflection_interval = self._reflection_interval()
            if reflection_interval and len(self.reflection_buffer) >= reflection_interval:
                stage_start = time.perf_counter()
                self._run_reflection(latest_frame)
                timings["reflection"] = time.perf_counter() - stage_start

            if self.pending_actions:
                action = self._dequeue_action(
                    latest_frame,
                    extra_reasoning={
                        "contemplation_decision": self.last_contemplation_decision.reason,
                        "contemplation_mode": self.last_contemplation_decision.mode,
                        "evidence_frame_hash": evidence_packet.frame_hash,
                        "pipeline_trace_path": self.pipeline_trace_path,
                        "retrace_match_score": (
                            self.last_retrace_result.match_score if self.last_retrace_result else None
                        ),
                    },
                )
                timings["total_choose_action"] = time.perf_counter() - turn_start
                logger.info(
                    "Agent timing step=%s dequeued_action=%s remaining=%s total_choose_action=%.3fs",
                    self.action_counter,
                    action.name,
                    len(self.pending_actions),
                    timings["total_choose_action"],
                )
                return action

            stage_start = time.perf_counter()
            prompt = self._build_prompt(frames, latest_frame)
            timings["build_prompt"] = time.perf_counter() - stage_start
            stage_start = time.perf_counter()
            frame_images = self._build_context_images(latest_frame.frame)
            timings["build_context_images"] = time.perf_counter() - stage_start
            try:
                stage_start = time.perf_counter()
                response_text, parsed = self._generate_action_response(
                    prompt,
                    frame_images,
                    latest_frame,
                )
                timings["generate_response"] = time.perf_counter() - stage_start
            except Exception as exc:
                self._write_llm_trace(latest_frame, prompt, response_text, context_images=frame_images, error=repr(exc))
                raise

            if parsed is None:
                raise ValueError("Model loop produced no JSON payload")
            if not ("actions" in parsed or "action" in parsed):
                exc = ValueError(f"Model did not finish with an action payload: {parsed}")
                repair_prompt = self._build_json_repair_prompt(prompt, response_text)
                try:
                    stage_start = time.perf_counter()
                    repair_text = self._generate_response(
                        repair_prompt,
                        frame_images,
                        enable_thinking=False,
                        max_new_tokens=self.REPAIR_MAX_NEW_TOKENS,
                    )
                    timings["repair_generate_response"] = time.perf_counter() - stage_start
                    stage_start = time.perf_counter()
                    parsed = self._extract_action_json(repair_text)
                    timings["repair_extract_json"] = time.perf_counter() - stage_start
                    response_text = response_text + "\n\nJSON_REPAIR_OUTPUT:\n" + repair_text
                except Exception:
                    self._write_llm_trace(
                        latest_frame,
                        prompt,
                        response_text,
                        context_images=frame_images,
                        error=repr(exc),
                    )
                    raise exc

            stage_start = time.perf_counter()
            planned_actions = self._normalize_action_specs(parsed, latest_frame)
            if not planned_actions:
                logger.warning("Model returned no usable actions, using ordered fallback: %s", parsed)
                action = self._fallback_action(latest_frame, "Model returned no usable actions.")
                self._write_llm_trace(
                    latest_frame,
                    prompt,
                    response_text,
                    parsed=parsed,
                    chosen_action=action,
                    context_images=frame_images,
                    error="empty_or_unusable_action_plan",
                )
                self._remember_step(latest_frame, action, response_text, parsed)
                timings["plan_to_action"] = time.perf_counter() - stage_start
                timings["total_choose_action"] = time.perf_counter() - turn_start
                self._log_timing(latest_frame, frame_images, timings)
                return action
            self.pending_actions = planned_actions
            self.last_plan_summary = str(parsed.get("plan_summary", "")).strip()
            self.current_plan_candidate = self._build_plan_candidate(
                parsed,
                latest_frame,
                self.last_contemplation_decision.mode,
            )
            self.last_retrace_result = self._retrace_plan_candidate(
                latest_frame,
                self.current_plan_candidate,
            )
            action = self._dequeue_action(
                latest_frame,
                {
                    "raw_plan": parsed,
                    "plan_length": len(planned_actions),
                    "plan_summary": self.last_plan_summary,
                    "contemplation_decision": self.last_contemplation_decision.reason,
                    "contemplation_mode": self.last_contemplation_decision.mode,
                    "evidence_frame_hash": evidence_packet.frame_hash,
                    "pipeline_trace_path": self.pipeline_trace_path,
                    "retrace_match_score": self.last_retrace_result.match_score,
                    "retrace_recommended_adjustment": self.last_retrace_result.recommended_adjustment,
                },
                remember=False,
            )
            timings["plan_to_action"] = time.perf_counter() - stage_start
            stage_start = time.perf_counter()
            self._write_llm_trace(
                latest_frame,
                prompt,
                response_text,
                parsed=parsed,
                chosen_action=action,
                context_images=frame_images,
            )
            timings["write_trace"] = time.perf_counter() - stage_start
            stage_start = time.perf_counter()
            self._remember_step(latest_frame, action, response_text, parsed)
            timings["remember_step"] = time.perf_counter() - stage_start
            timings["total_choose_action"] = time.perf_counter() - turn_start
            self._log_timing(latest_frame, frame_images, timings)
            return action
        except Exception as exc:
            logger.warning("GGUF action generation failed: %s", exc)
            traceback.print_exc()
            action = self._fallback_action(latest_frame, f"GGUF failure: {exc}")
            if not self.history or self.history[-1].get("step") != self.action_counter:
                self._remember_step(
                    latest_frame,
                    action,
                    response_text or "FALLBACK_AFTER_GGUF_FAILURE",
                    {
                        "reasoning": "Fallback after local GGUF model or JSON failure.",
                        "plan_summary": f"Fallback action after local GGUF error: {exc}",
                    },
                )
            return action

    def _build_prompt(self, frames: list[FrameData], latest_frame: FrameData) -> str:
        available_actions = self._available_model_action_names(latest_frame)
        recent_history = json.dumps(self._prompt_history()[-4:], ensure_ascii=True)
        thinking_directive = "/think" if self._action_thinking_enabled() else "/no_think"
        example_action: dict[str, Any] = {"name": available_actions[0]}
        if "click" in available_actions:
            example_action = {"name": "click", "x": 12, "y": 34}
        example_payload: dict[str, Any] = {
            "object_detection": "persistent objects, movable candidates, targets, blockers, and changed components",
            "mechanics_hypothesis": "rule inferred from object and image transitions",
            "board_change_assessment": "central-board evidence from the latest transition",
            "plan_summary": "test one rule or pursue the current subgoal",
            "actions": [example_action],
        }
        if self._confidence_prompt_enabled():
            example_payload = {
                "confidence": 0.72,
                "object_detection": "persistent objects, movable candidates, targets, blockers, and changed components",
                "mechanics_hypothesis": "rule inferred from object and image transitions",
                "board_change_assessment": "central-board evidence from the latest transition",
                "controllable_object": "object or cursor inferred from transitions",
                "goal_hypothesis": "what must change to advance the level",
                "plan_summary": "test one rule or pursue the current subgoal",
                "actions": [example_action],
            }
        output_example = json.dumps(example_payload, ensure_ascii=True)
        ineffective_actions = self._ineffective_actions_for_current_state(latest_frame)
        legal_action_instructions = self._legal_action_instructions(available_actions)
        frame_descriptor_block = ""
        if self._include_frame_descriptor():
            frame_descriptor = json.dumps(
                self._frame_descriptor(latest_frame.frame),
                ensure_ascii=True,
                separators=(",", ":"),
            )
            frame_descriptor_block = f"\n\nObject and mechanics evidence descriptor:\n{frame_descriptor}"
        confidence_instruction = ""
        if self._confidence_prompt_enabled():
            confidence_instruction = (
                "\nInclude confidence from 0.0 to 1.0. If confidence is below 0.55,"
                "\nchoose a reversible diagnostic action instead of a long plan."
            )

        return textwrap.dedent(
            f"""
            You are reverse-engineering an unknown ARC-AGI-3 game from vision.
            Treat every turn as object detection plus mechanics inference before acting.
            The images are chronological; the last is current. Red STEP labels are added
            chronology, not game UI. Ignore the outer {self._border_ignore_pixels()} pixels
            when judging progress. Trust numeric object/component transitions over visual guesses.

            First identify persistent objects, movable objects, targets, blockers, UI-like
            regions, and color-coded roles. Then infer causal mechanics from the last
            action results: which objects moved, appeared, disappeared, transformed,
            merged, split, collected, unlocked, blocked, or advanced a level. Use that
            text reasoning to choose an action that tests or exploits one concrete rule.
            Prefer purposeful new states. A repeated state is not progress. Do not invent
            counters, bars, or goals without evidence.

            Legal actions for this exact state: {available_actions}
            Action format rules for this state only:
            {legal_action_instructions}
            Do not output any action name outside Legal actions for this exact state.
            Ineffective in this exact state: {ineffective_actions}

            Reflection memory (authoritative but revisable):
            {self.reflection_memory}

            Current-level contemplation (fresh reverse engineering for this level):
            {self._current_level_contemplation(latest_frame)}

            Recent transitions:
            {recent_history}{frame_descriptor_block}

            Return exactly one JSON object, no tools or markdown. Include 1 to
            {self._max_plan_actions()} actions; use one exploratory action if uncertain.{confidence_instruction}
            Example: {output_example}
            {thinking_directive}
            """
        ).strip()

    def _env_flag(self, name: str, default: str) -> bool:
        value = os.getenv(name, default).strip().lower()
        return value in {"1", "true", "yes", "on"}

    def _include_frame_descriptor(self) -> bool:
        return self._env_flag("LLM_INCLUDE_FRAME_DESCRIPTOR", "1")

    def _confidence_prompt_enabled(self) -> bool:
        return self._env_flag("LLM_CONFIDENCE_PROMPT", "1")

    def _reflection_interval(self) -> int:
        try:
            return max(0, int(os.getenv("LLM_REFLECTION_INTERVAL", str(self.REFLECTION_INTERVAL))))
        except ValueError:
            return self.REFLECTION_INTERVAL

    def _reflection_max_new_tokens(self) -> int:
        try:
            return max(
                64,
                int(os.getenv("LLM_REFLECTION_MAX_NEW_TOKENS", str(self.REFLECTION_MAX_NEW_TOKENS))),
            )
        except ValueError:
            return self.REFLECTION_MAX_NEW_TOKENS

    def _level_contemplation_tokens(self) -> int:
        try:
            return max(
                0,
                int(os.getenv("LLM_LEVEL_CONTEMPLATION_TOKENS", str(self.LEVEL_CONTEMPLATION_TOKENS))),
            )
        except ValueError:
            return self.LEVEL_CONTEMPLATION_TOKENS

    def _max_level_contemplation_chars(self) -> int:
        try:
            return max(
                256,
                int(os.getenv("LLM_MAX_LEVEL_CONTEMPLATION_CHARS", str(self.MAX_LEVEL_CONTEMPLATION_CHARS))),
            )
        except ValueError:
            return self.MAX_LEVEL_CONTEMPLATION_CHARS

    def _action_context_frames(self) -> int:
        try:
            return max(1, int(os.getenv("LLM_ACTION_CONTEXT_FRAMES", str(self.ACTION_CONTEXT_FRAMES))))
        except ValueError:
            return self.ACTION_CONTEXT_FRAMES

    def _max_plan_actions(self) -> int:
        try:
            return max(1, min(8, int(os.getenv("LLM_MAX_PLAN_ACTIONS", str(self.MAX_PLAN_ACTIONS)))))
        except ValueError:
            return self.MAX_PLAN_ACTIONS

    def _generate_action_response(
        self,
        prompt: str,
        frame_images: list[Image.Image],
        latest_frame: FrameData,
    ) -> tuple[str, dict[str, Any]]:
        candidate_count = self._action_candidate_count()
        if candidate_count <= 1:
            response_text = self._generate_response(
                prompt,
                frame_images,
                enable_thinking=self._action_thinking_enabled(),
            )
            parsed, response_text = self._parse_or_repair_action_json(
                prompt,
                response_text,
                frame_images,
            )
            return response_text, parsed

        responses = self._generate_responses(
            prompt,
            frame_images,
            enable_thinking=self._action_thinking_enabled(),
            choice_count=candidate_count,
        )
        candidates: list[dict[str, Any]] = []
        errors: list[str] = []
        for index, response_text in enumerate(responses):
            try:
                parsed, full_text = self._parse_or_repair_action_json(
                    prompt,
                    response_text,
                    frame_images,
                )
                normalized = self._normalize_action_specs(parsed, latest_frame)
                if not normalized:
                    errors.append(f"candidate {index}: no usable actions")
                    continue
                candidates.append(
                    {
                        "index": index,
                        "response_text": full_text,
                        "parsed": parsed,
                        "actions": normalized,
                        "score": self._candidate_static_score(
                            parsed,
                            normalized,
                            latest_frame,
                            index,
                        ),
                    }
                )
            except Exception as exc:
                errors.append(f"candidate {index}: {type(exc).__name__}: {exc}")

        if not candidates:
            raise ValueError(
                f"All {len(responses)} model candidates failed: {errors[:4]}"
            )

        selected = max(candidates, key=lambda item: item["score"])
        if len(candidates) > 1 and self._candidate_arbiter_enabled():
            selected = self._select_candidate_with_arbiter(
                frame_images,
                latest_frame,
                candidates,
                selected,
            )
        parsed = dict(selected["parsed"])
        parsed["_candidate_selection"] = {
            "candidate_count": len(responses),
            "valid_candidates": len(candidates),
            "selected_index": selected["index"],
            "static_score": selected["score"],
            "errors": errors[:4],
        }
        return selected["response_text"], parsed

    def _parse_or_repair_action_json(
        self,
        prompt: str,
        response_text: str,
        frame_images: list[Image.Image],
    ) -> tuple[dict[str, Any], str]:
        try:
            return self._extract_action_json(response_text), response_text
        except Exception:
            repair_response = self._generate_response(
                self._build_json_repair_prompt(prompt, response_text),
                frame_images,
                enable_thinking=False,
                max_new_tokens=self.REPAIR_MAX_NEW_TOKENS,
            )
            full_text = response_text + "\n\nJSON_REPAIR_OUTPUT:\n" + repair_response
            return self._extract_action_json(repair_response), full_text

    def _action_candidate_count(self) -> int:
        try:
            count = int(os.getenv("LLM_ACTION_CANDIDATES", str(self.ACTION_CANDIDATES)))
        except ValueError:
            count = self.ACTION_CANDIDATES
        if self.game_time_remaining_s < float(os.getenv("LLM_CANDIDATE_MIN_SECONDS", "900")):
            return 1
        return max(1, min(5, count))

    def _candidate_arbiter_enabled(self) -> bool:
        value = os.getenv("LLM_CANDIDATE_ARBITER", "1").strip().lower()
        return value in {"1", "true", "yes", "on"}

    def _candidate_static_score(
        self,
        parsed: dict[str, Any],
        actions: list[dict[str, Any]],
        latest_frame: FrameData,
        index: int,
    ) -> float:
        score = 100.0 - index * 0.25
        confidence = self._coerce_confidence(parsed.get("confidence"))
        score += confidence * 8.0
        if len(actions) > 1:
            score += min(len(actions), self.MAX_PLAN_ACTIONS) * 0.35
        if actions and actions[0].get("name") == "RESET":
            score -= 25.0
        if actions and actions[0].get("name") == "ACTION6":
            score += self._click_action_score(actions[0], latest_frame)
        summary = str(parsed.get("plan_summary", "")).lower()
        assessment = str(parsed.get("board_change_assessment", "")).lower()
        useful_words = (
            "goal",
            "win",
            "complete",
            "match",
            "move",
            "collect",
            "open",
            "unlock",
            "test",
            "progress",
        )
        score += sum(0.15 for word in useful_words if word in summary or word in assessment)
        risky_words = ("random", "guess", "uncertain", "stuck", "repeat")
        score -= sum(0.5 for word in risky_words if word in summary or word in assessment)
        return score

    def _coerce_confidence(self, raw_value: Any) -> float:
        if isinstance(raw_value, (int, float)):
            return max(0.0, min(1.0, float(raw_value)))
        text = str(raw_value or "").strip().lower()
        if not text:
            return 0.5
        if text.endswith("%"):
            try:
                return max(0.0, min(1.0, float(text[:-1]) / 100.0))
            except ValueError:
                return 0.5
        labels = {
            "low": 0.25,
            "medium": 0.55,
            "med": 0.55,
            "high": 0.8,
            "certain": 0.95,
        }
        if text in labels:
            return labels[text]
        try:
            value = float(text)
            return max(0.0, min(1.0, value if value <= 1.0 else value / 100.0))
        except ValueError:
            return 0.5

    def _click_action_score(self, action_spec: dict[str, Any], latest_frame: FrameData) -> float:
        grid = latest_frame.frame[-1] if latest_frame.frame else []
        x = self._clamp_coordinate(action_spec.get("x", 0))
        y = self._clamp_coordinate(action_spec.get("y", 0))
        if not grid or y >= len(grid) or x >= len(grid[y]):
            return -2.0
        value = int(grid[y][x])
        if value == 0:
            return -0.4
        non_zero = [
            (xx, yy)
            for yy, row in enumerate(grid)
            for xx, cell in enumerate(row)
            if int(cell) != 0
        ]
        if not non_zero:
            return 0.0
        min_x = min(xx for xx, _ in non_zero)
        max_x = max(xx for xx, _ in non_zero)
        min_y = min(yy for _, yy in non_zero)
        max_y = max(yy for _, yy in non_zero)
        margin = 2
        inside_content = min_x - margin <= x <= max_x + margin and min_y - margin <= y <= max_y + margin
        return 1.2 if inside_content else 0.2

    def _select_candidate_with_arbiter(
        self,
        frame_images: list[Image.Image],
        latest_frame: FrameData,
        candidates: list[dict[str, Any]],
        default_candidate: dict[str, Any],
    ) -> dict[str, Any]:
        arbiter_payload = []
        for item in candidates:
            parsed = item["parsed"]
            arbiter_payload.append(
                {
                    "id": item["index"],
                    "actions": item["actions"],
                    "confidence": parsed.get("confidence"),
                    "plan_summary": str(parsed.get("plan_summary", ""))[:500],
                    "board_change_assessment": str(parsed.get("board_change_assessment", ""))[:500],
                    "static_score": round(float(item["score"]), 3),
                }
            )
        prompt = textwrap.dedent(
            f"""
            You are choosing among candidate action plans for the same ARC-AGI-3 state.
            The images are chronological with red STEP labels; the last image is current.
            Pick the plan most likely to complete the current level with few actions.
            Penalize repeated-state guesses, unsupported clicks, and reset unless necessary.

            State: {latest_frame.state.name}
            Levels completed: {latest_frame.levels_completed}
            Available actions: {self._available_model_action_names(latest_frame)}
            Ineffective in this exact state: {self._ineffective_actions_for_current_state(latest_frame)}
            Recent transitions: {json.dumps(self._prompt_history()[-4:], ensure_ascii=True)}

            Candidate plans:
            {json.dumps(arbiter_payload, ensure_ascii=True)}

            Return exactly one JSON object: {{"choice": <candidate id>, "reason": "short evidence"}}
            /no_think
            """
        ).strip()
        try:
            response_text = self._generate_response(
                prompt,
                frame_images,
                enable_thinking=False,
                max_new_tokens=self.ARBITER_MAX_NEW_TOKENS,
                json_mode=True,
            )
            parsed = self._extract_action_json(response_text)
            choice = int(parsed.get("choice"))
            for item in candidates:
                if item["index"] == choice:
                    item["parsed"] = dict(item["parsed"])
                    item["parsed"]["_arbiter"] = {
                        "choice": choice,
                        "reason": str(parsed.get("reason", ""))[:500],
                    }
                    return item
        except Exception as exc:
            logger.info("Candidate arbiter failed; using static score: %s", exc)
        return default_candidate

    def _generate_response(
        self,
        prompt: str,
        frame_images: list[Image.Image],
        enable_thinking: bool,
        max_new_tokens: int | None = None,
        json_mode: bool = True,
    ) -> str:
        return self._generate_responses(
            prompt,
            frame_images,
            enable_thinking,
            max_new_tokens=max_new_tokens,
            json_mode=json_mode,
            choice_count=1,
        )[0]

    def _generate_responses(
        self,
        prompt: str,
        frame_images: list[Image.Image],
        enable_thinking: bool,
        max_new_tokens: int | None = None,
        json_mode: bool = True,
        choice_count: int = 1,
    ) -> list[str]:
        if self._client is None or self._served_model is None:
            raise RuntimeError("GGUF client is not initialized")
        response_start = time.perf_counter()
        token_budget = max_new_tokens or int(
            os.getenv("LLM_MAX_NEW_TOKENS", str(self.MAX_NEW_TOKENS))
        )
        descriptor = json.dumps(
            self._frame_descriptor(self.frame_memory[-1]["frame"] if self.frame_memory else []),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        gguf_prompt = textwrap.dedent(
            f"""
            You are a local GGUF reasoning model. No image API is available.
            Reverse-engineer the ARC-AGI-3 game from structured grid evidence,
            connected components, recent transitions, and action history.
            Return exactly one JSON object.

            STRUCTURED_OBJECT_AND_TRANSITION_EVIDENCE:
            {descriptor}

            TASK_PROMPT:
            {prompt}
            """
        ).strip()
        request_count = max(1, min(5, int(choice_count)))
        outputs: list[str] = []
        for _ in range(request_count):
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".prompt", delete=False) as prompt_file:
                prompt_file.write(gguf_prompt)
                prompt_path = prompt_file.name
            is_level_contemplation = (
                bool(enable_thinking)
                and max_new_tokens is not None
                and int(max_new_tokens) == self._level_contemplation_tokens()
            )
            command = [
                str(self._client["cli_path"]),
                "-m",
                str(self._client["model_path"]),
                "-f",
                prompt_path,
                "-n",
                str(token_budget),
                "-c",
                os.getenv("GGUF_CTX_SIZE", "8192"),
                "--temp",
                os.getenv("LLM_TEMPERATURE", "0.2" if not enable_thinking else "0.6"),
                "--top-p",
                os.getenv("LLM_TOP_P", "0.95"),
                "--no-display-prompt",
                "--single-turn",
                "--simple-io",
                "--log-disable",
            ]
            if is_level_contemplation and self._env_flag("LLM_LEVEL_CONTEMPLATION_IGNORE_EOS", "1"):
                command.append("--ignore-eos")
            timeout = max(1.0, min(float(os.getenv("GGUF_REQUEST_TIMEOUT", "180")), self.game_time_remaining_s))
            try:
                completed = subprocess.run(
                    command,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=timeout,
                )
            finally:
                try:
                    os.unlink(prompt_path)
                except OSError:
                    pass
            output = completed.stdout.strip()
            if completed.stderr and self._timing_enabled():
                logger.info("llama-cli stderr tail: %s", completed.stderr[-1000:])
            outputs.append(output)
        if self._timing_enabled():
            logger.info(
                "GGUF timing step=%s choices=%s budget=%s total=%.3fs model=%s",
                self.action_counter,
                len(outputs),
                token_budget,
                time.perf_counter() - response_start,
                self._served_model,
            )
        return outputs or [""]

    def _build_json_repair_prompt(self, original_prompt: str, bad_output: str) -> str:
        return textwrap.dedent(
            f"""
            The previous answer did not contain a valid JSON object.

            Original task:
            {original_prompt}

            Previous non-JSON answer:
            {bad_output[:3000]}

            Return exactly one JSON object now. Do not include thought, markdown, prose, or code fences.
            Required final shape:
            {{"actions": [{{"name": "up"}}, {{"name": "click", "x": 12, "y": 34}}]}}
            /no_think
            """
        ).strip()

    def _extract_action_json(self, text: str) -> dict[str, Any]:
        decoder = json.JSONDecoder()
        errors: list[str] = []
        command_payloads: list[tuple[int, int, dict[str, Any]]] = []
        other_payloads: list[tuple[int, int, dict[str, Any]]] = []
        for start, char in enumerate(text):
            if char != "{":
                continue
            try:
                payload, length = decoder.raw_decode(text[start:])
            except json.JSONDecodeError as exc:
                errors.append(str(exc))
                continue
            if isinstance(payload, dict):
                candidate = (start, start + length, payload)
                if "actions" in payload or "action" in payload:
                    command_payloads.append(candidate)
                else:
                    other_payloads.append(candidate)
        if command_payloads:
            return max(command_payloads, key=lambda item: (item[1], -item[0]))[2]
        if other_payloads:
            return max(other_payloads, key=lambda item: (item[1], -item[0]))[2]
        raise ValueError(f"No JSON object found in model output: {text!r}; parse_errors={errors[:3]}")

    def _normalize_action_specs(
        self,
        payload: dict[str, Any],
        latest_frame: FrameData,
    ) -> list[dict[str, Any]]:
        raw_actions = payload.get("actions")
        if raw_actions is None and payload.get("action"):
            raw_actions = [payload]
        elif raw_actions is not None and not isinstance(raw_actions, list):
            raw_actions = [raw_actions]
        if not isinstance(raw_actions, list):
            return []

        normalized: list[dict[str, Any]] = []
        ineffective_actions = set(self._ineffective_actions_for_current_state(latest_frame))
        for item in raw_actions[: self._max_plan_actions()]:
            action_payload = item if isinstance(item, dict) else {}
            raw_name = self._coerce_action_name(
                action_payload.get("name") or action_payload.get("action") or item
            )
            if raw_name == "RESET":
                action = GameAction.RESET
            else:
                try:
                    action = GameAction.from_name(raw_name)
                except ValueError:
                    logger.info("Skipping unknown planned action %s", raw_name)
                    continue
            if action is not GameAction.RESET and not self._is_action_available(latest_frame, action):
                logger.info("Skipping unavailable planned action %s", raw_name)
                continue
            spec: dict[str, Any] = {"name": action.name}
            if action.is_complex():
                spec["x"] = self._clamp_coordinate(action_payload.get("x", 0))
                spec["y"] = self._clamp_coordinate(action_payload.get("y", 0))
            ineffective_key = self._action_failure_key_from_spec(spec)
            if ineffective_key in ineffective_actions:
                logger.info("Skipping action proven ineffective in current state: %s", ineffective_key)
                continue
            if action is GameAction.ACTION6 and self._click_near_failed(spec, latest_frame):
                logger.info("Skipping click near failed point in current state: %s", spec)
                continue
            normalized.append(spec)
        return normalized

    def _coerce_action_name(self, raw_name: Any) -> str:
        raw_text = str(raw_name or "").strip()
        semantic_name = raw_text.lower().replace("-", "_").replace(" ", "_")
        semantic_aliases = {
            "move_up": "up",
            "move_down": "down",
            "move_left": "left",
            "move_right": "right",
        }
        semantic_name = semantic_aliases.get(semantic_name, semantic_name)
        if semantic_name in self.MODEL_TO_GAME_ACTION:
            return self.MODEL_TO_GAME_ACTION[semantic_name]

        text = raw_text.upper()
        if not text:
            return ""
        if text.isdigit():
            try:
                return GameAction.from_id(int(text)).name
            except ValueError:
                return ""
        digit_match = re.fullmatch(r"ACTION[_\s-]*(\d+)", text)
        if digit_match:
            return f"ACTION{digit_match.group(1)}"
        return text

    def _dequeue_action(
        self,
        latest_frame: FrameData,
        extra_reasoning: dict[str, Any] | None = None,
        remember: bool = True,
    ) -> GameAction:
        spec = self.pending_actions.pop(0)
        action = self._materialize_action(spec, latest_frame)
        reasoning: dict[str, Any] = {
            "driver": "llama-cpp-gguf",
            "model": self._served_model,
            "thinking_enabled": self._action_thinking_enabled(),
            "from_plan_queue": True,
            "remaining_planned_actions": len(self.pending_actions),
            "plan_summary": self.last_plan_summary,
            "raw_plan_action": spec,
            "available_actions": list(latest_frame.available_actions or []),
        }
        if extra_reasoning:
            reasoning.update(extra_reasoning)
        action.reasoning = reasoning
        if remember:
            self._remember_step(latest_frame, action, "DEQUEUED_FROM_PLAN", self._action_to_payload(action))
        logger.info(
            "Dequeued planned action %s for %s (%s remaining)",
            action.name,
            self.game_id,
            len(self.pending_actions),
        )
        return action

    def _materialize_action(self, spec: dict[str, Any], latest_frame: FrameData) -> GameAction:
        raw_name = str(spec.get("name", "")).upper().strip()
        action = GameAction.RESET if raw_name == "RESET" else GameAction.from_name(raw_name)
        if action is not GameAction.RESET and not self._is_action_available(latest_frame, action):
            self.pending_actions = []
            return self._fallback_action(latest_frame, f"Planned action {action.name} no longer available.")
        if self._model_action_name(action) in self._ineffective_actions_for_current_state(latest_frame):
            self.pending_actions = []
            return self._fallback_action(
                latest_frame, f"Planned action {action.name} already failed in this state."
            )
        if action.is_complex():
            if self._click_near_failed(spec, latest_frame):
                self.pending_actions = []
                return self._fallback_action(
                    latest_frame,
                    f"Planned click near failed point in this state: {spec}.",
                )
            action.set_data(
                {
                    "x": self._clamp_coordinate(spec.get("x", 0)),
                    "y": self._clamp_coordinate(spec.get("y", 0)),
                }
            )
        return action

    def _action_to_payload(self, action: GameAction) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": action.name}
        payload.update(self._action_data_dict(action))
        return payload

    def _action_data_dict(self, action: GameAction | None) -> dict[str, Any]:
        if action is None:
            return {}
        action_data = getattr(action, "action_data", None)
        if hasattr(action_data, "model_dump"):
            raw_data = action_data.model_dump()
        elif isinstance(action_data, dict):
            raw_data = action_data
        else:
            raw_data = {}
        return {
            key: self._clamp_coordinate(raw_data[key])
            for key in ("x", "y")
            if key in raw_data
        }

    def _action_failure_key_from_spec(self, spec: dict[str, Any]) -> str:
        action_name = str(spec.get("name", "")).upper().strip()
        if action_name == "ACTION6":
            x = self._clamp_coordinate(spec.get("x", 0))
            y = self._clamp_coordinate(spec.get("y", 0))
            return f"click@{x},{y}"
        try:
            return self._model_action_name(GameAction.from_name(action_name))
        except ValueError:
            return action_name.lower()

    def _action_failure_key(self, action: GameAction) -> str:
        if action.is_complex():
            data = self._action_data_dict(action)
            return f"click@{data.get('x', 0)},{data.get('y', 0)}"
        return self._model_action_name(action)

    def _ineffective_actions_for_current_state(
        self, latest_frame: FrameData
    ) -> list[str]:
        failed = getattr(self, "failed_state_actions", {})
        return sorted(failed.get(self._frame_hash(latest_frame.frame), set()))

    def _current_level_index(self, latest_frame: FrameData) -> int:
        return int(latest_frame.levels_completed or 0)

    def _current_level_contemplation(self, latest_frame: FrameData) -> str:
        return self.level_contemplations.get(
            self._current_level_index(latest_frame),
            "No dedicated level contemplation has been completed yet.",
        )

    def _build_level_contemplation_prompt(self, latest_frame: FrameData) -> str:
        level_index = self._current_level_index(latest_frame)
        descriptor = json.dumps(
            self._frame_descriptor(latest_frame.frame),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        recent_history = json.dumps(self._prompt_history()[-8:], ensure_ascii=True)
        budget = self._level_contemplation_tokens()
        return textwrap.dedent(
            f"""
            You are the dedicated vLLM-style level reverse-engineering system for ARC-AGI-3.
            Spend this level contemplation pass building a precise model of the current
            level before any action plan is chosen. This pass has an extra budget of
            {budget} max new tokens for this level. Use the budget for exhaustive
            object detection, mechanics hypotheses, causal tests, win-condition analysis,
            action affordances, coordinate/click hypotheses, and failure avoidance.

            Game id: {self.game_id}
            Current zero-based level index: {level_index}
            Current one-based level number: {level_index + 1}
            Current state: {latest_frame.state.name}

            Reflection memory from previous transitions:
            {self.reflection_memory}

            Recent transition evidence:
            {recent_history}

            Structured current-frame descriptor:
            {descriptor}

            Return a dense Markdown research note with these headings:
            # Level Contemplation
            ## Objects And Spatial Relations
            ## Candidate Mechanics
            ## Win Condition
            ## Action Experiments
            ## Recommended Policy
            ## Avoid
            /think
            """
        ).strip()

    def _clean_level_contemplation(self, text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return "No usable level contemplation was generated."
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines:
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        if not cleaned.startswith("# Level Contemplation"):
            cleaned = "# Level Contemplation\n\n" + cleaned
        return cleaned[: self._max_level_contemplation_chars()].rstrip()

    def _ensure_level_contemplation(self, latest_frame: FrameData) -> None:
        token_budget = self._level_contemplation_tokens()
        if token_budget <= 0:
            return
        level_index = self._current_level_index(latest_frame)
        if level_index in self.level_contemplations:
            return
        prompt = self._build_level_contemplation_prompt(latest_frame)
        images = self._build_context_images(latest_frame.frame, limit=self._action_context_frames())
        try:
            response = self._generate_response(
                prompt,
                images,
                enable_thinking=True,
                max_new_tokens=token_budget,
                json_mode=False,
            )
            self.level_contemplations[level_index] = self._clean_level_contemplation(response)
            self.level_contemplation_tokens_used[level_index] = token_budget
            logger.info(
                "Level contemplation completed game=%s level=%s max_new_tokens=%s chars=%s",
                self.game_id,
                level_index,
                token_budget,
                len(self.level_contemplations[level_index]),
            )
        except Exception as exc:
            self.level_contemplations[level_index] = f"# Level Contemplation\n\nFailed: {type(exc).__name__}: {exc}"
            self.level_contemplation_tokens_used[level_index] = token_budget
            logger.warning("Level contemplation failed game=%s level=%s: %s", self.game_id, level_index, exc)

    def _build_reflection_prompt(self, latest_frame: FrameData) -> str:
        reflection_interval = self._reflection_interval()
        transitions = json.dumps(
            self.reflection_buffer[-reflection_interval :], ensure_ascii=True
        )
        return textwrap.dedent(
            f"""
            You are the reflection agent for an ARC-AGI-3 game. Review the previous
            memory, the last {reflection_interval} completed transitions, and the
            chronological images. The final image is current. Pixel changes may be movement, transformation, collection,
            animation, or UI, so do not assume translation.

            Keep only evidence-supported, useful conclusions. Correct stale beliefs.
            Distinguish confirmed rules from hypotheses and state a concrete next goal.
            Return only a compact Markdown document under {self.MAX_REFLECTION_CHARS}
            characters with exactly these headings:

            # Agent Memory
            ## Rules
            ## Goal
            ## Progress
            ## Avoid

            Previous memory:
            {self.reflection_memory}

            Current level: {int(latest_frame.levels_completed) + 1}
            Completed transitions:
            {transitions}
            /no_think
            """
        ).strip()

    def _clean_reflection_markdown(self, text: str) -> str:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines:
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        if not cleaned:
            return self.reflection_memory
        if not cleaned.startswith("# Agent Memory"):
            cleaned = "# Agent Memory\n\n" + cleaned
        return cleaned[: self.MAX_REFLECTION_CHARS].rstrip()

    def _save_reflection_memory(self) -> None:
        try:
            memory_dir = os.path.dirname(self.reflection_memory_path)
            if memory_dir:
                os.makedirs(memory_dir, exist_ok=True)
            temp_path = self.reflection_memory_path + ".tmp"
            with open(temp_path, "w", encoding="utf-8") as memory_file:
                memory_file.write(self.reflection_memory + "\n")
            os.replace(temp_path, self.reflection_memory_path)
        except OSError as exc:
            logger.warning("Failed to save reflection memory: %s", exc)

    def _run_reflection(self, latest_frame: FrameData) -> None:
        reflection_interval = self._reflection_interval()
        if not reflection_interval or len(self.reflection_buffer) < reflection_interval:
            return
        # A reflection may revise the goal, so discard any stale queued plan.
        self.pending_actions = []
        prompt = self._build_reflection_prompt(latest_frame)
        images = self._build_context_images(
            latest_frame.frame, limit=reflection_interval + 1
        )
        try:
            response = self._generate_response(
                prompt,
                images,
                enable_thinking=False,
                max_new_tokens=self._reflection_max_new_tokens(),
                json_mode=False,
            )
            self.reflection_memory = self._clean_reflection_markdown(response)
            self._save_reflection_memory()
            self.reflections_completed += 1
            logger.info(
                "Reflection completed for %s after %s transitions; memory=%s",
                self.game_id,
                reflection_interval,
                self.reflection_memory_path,
            )
        except Exception as exc:
            logger.warning("Reflection failed for %s: %s", self.game_id, exc)
        finally:
            del self.reflection_buffer[:reflection_interval]

    def _remember_step(
        self,
        latest_frame: FrameData,
        action: GameAction,
        raw_text: str,
        parsed: dict[str, Any],
    ) -> None:
        item = {
            "step": self.action_counter,
            "state": latest_frame.state.name,
            "levels_completed": latest_frame.levels_completed,
            "available_actions": self._available_model_action_names(latest_frame),
            "chosen_action": self._model_action_name(action),
            "action_data": self._action_data_dict(action) or None,
            "failure_key": self._action_failure_key(action),
            "raw_model_output": raw_text[:400],
            "parsed_output": parsed,
            "reasoning": parsed.get("reasoning", ""),
            "plan_before_action": parsed.get("plan_summary", ""),
            "frame_signature": self._frame_signature(latest_frame.frame),
            "contemplation_mode": self.last_contemplation_decision.mode,
            "contemplation_reason": self.last_contemplation_decision.reason,
            "evidence_frame_hash": self.last_evidence_packet.frame_hash if self.last_evidence_packet else "",
            "evidence_policy_flags": (self.last_evidence_packet.policy_flags if self.last_evidence_packet else {}),
            "plan_candidate": (self.current_plan_candidate.to_dict() if self.current_plan_candidate else None),
            "planned_retrace": (self.last_retrace_result.to_dict() if self.last_retrace_result else None),
            "pipeline_trace_path": self.pipeline_trace_path,
        }
        self.history.append(item)
        if len(self.history) > self.MAX_HISTORY:
            self.history = self.history[-self.MAX_HISTORY :]
        self._write_pipeline_trace(self._make_step_trace(latest_frame, action))

    def _write_llm_trace(
        self,
        latest_frame: FrameData,
        prompt: str,
        response_text: str,
        parsed: dict[str, Any] | None = None,
        chosen_action: GameAction | None = None,
        context_images: list[Image.Image] | None = None,
        error: str | None = None,
    ) -> None:
        trace_path = os.getenv("LLM_TRACE_PATH", self.DEFAULT_TRACE_PATH)
        action_data = (self._action_data_dict(chosen_action) or None) if chosen_action else None
        context_image_paths = self._save_trace_images(trace_path, context_images)
        record = {
            "timestamp": time.time(),
            "game_id": self.game_id,
            "step": self.action_counter,
            "state": latest_frame.state.name,
            "levels_completed": latest_frame.levels_completed,
            "available_actions": self._available_action_names(latest_frame),
            "frame_signature": self._frame_signature(latest_frame.frame),
            "reflection_memory_path": self.reflection_memory_path,
            "reflection_memory": self.reflection_memory,
            "reflections_completed": self.reflections_completed,
            "level_contemplation_tokens": self.level_contemplation_tokens_used.get(self._current_level_index(latest_frame)),
            "level_contemplation": self._current_level_contemplation(latest_frame),
            "pipeline": {
                "trace_path": self.pipeline_trace_path,
                "evidence_packet": (self.last_evidence_packet.to_dict() if self.last_evidence_packet else None),
                "contemplation_decision": {
                    "should_run": self.last_contemplation_decision.should_run,
                    "mode": self.last_contemplation_decision.mode,
                    "reason": self.last_contemplation_decision.reason,
                },
                "plan_candidate": (self.current_plan_candidate.to_dict() if self.current_plan_candidate else None),
                "retrace_result": (self.last_retrace_result.to_dict() if self.last_retrace_result else None),
                "last_reward_terms": (self.last_reward_terms.to_dict() if self.last_reward_terms else None),
            },
            "input": {
                "prompt": prompt,
                "images": {
                    "source": "separate chronological observation frames, oldest first",
                    "paths": context_image_paths,
                    "format": "ordered PIL RGB images with red STEP labels",
                    "scale": self.FRAME_IMAGE_SCALE,
                },
            },
            "output": {
                "raw_text": response_text,
                "parsed_json": parsed,
                "plan_summary": parsed.get("plan_summary", "") if parsed else "",
                "planned_actions": parsed.get("actions") if parsed else None,
                "chosen_action": (
                    self._model_action_name(chosen_action) if chosen_action else None
                ),
                "game_action": chosen_action.name if chosen_action else None,
                "action_data": action_data,
                "pending_actions_after_choice": self.pending_actions,
            },
            "error": error,
        }
        try:
            trace_dir = os.path.dirname(trace_path)
            if trace_dir:
                os.makedirs(trace_dir, exist_ok=True)
            with open(trace_path, "a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.warning("Failed to write LLM trace JSON: %s", exc)

    def _timing_enabled(self) -> bool:
        value = os.getenv("LLM_TIMING", "1").strip().lower()
        return value not in {"0", "false", "no", "off"}

    def _action_thinking_enabled(self) -> bool:
        value = os.getenv("LLM_ACTION_THINKING", "0").strip().lower()
        return value in {"1", "true", "yes", "on"}

    def _log_timing(
        self,
        latest_frame: FrameData,
        context_images: list[Image.Image],
        timings: dict[str, float],
    ) -> None:
        if not self._timing_enabled():
            return
        ordered = [
            "observe_frame",
            "build_prompt",
            "build_context_images",
            "generate_response",
            "extract_json",
            "repair_generate_response",
            "repair_extract_json",
            "plan_to_action",
            "write_trace",
            "remember_step",
            "total_choose_action",
        ]
        timing_text = " ".join(
            f"{name}={timings[name]:.3f}s" for name in ordered if name in timings
        )
        logger.info(
            "Agent timing step=%s state=%s levels=%s images=%s %s",
            self.action_counter,
            latest_frame.state.name,
            latest_frame.levels_completed,
            [f"{image.width}x{image.height}" for image in context_images],
            timing_text,
        )

    def _observe_frame(self, latest_frame: FrameData) -> None:
        level_number = int(latest_frame.levels_completed) + 1
        if level_number != self.current_level_number:
            self.current_level_number = level_number
            self.failed_state_actions = {}
            self.pending_actions = []
        current_hash = self._frame_hash(latest_frame.frame)
        current_entry = {
            "step": self.action_counter,
            "state": latest_frame.state.name,
            "levels_completed": latest_frame.levels_completed,
            "frame": latest_frame.frame,
            "frame_hash": current_hash,
            "frame_signature": self._frame_signature(latest_frame.frame),
        }

        if self.frame_memory and self.frame_memory[-1]["step"] == self.action_counter:
            self.frame_memory[-1] = current_entry
        else:
            self.frame_memory.append(current_entry)
            if len(self.frame_memory) > self.MAX_FRAME_MEMORY:
                self.frame_memory = self.frame_memory[-self.MAX_FRAME_MEMORY :]

        if not self.history:
            return
        previous_action = self.history[-1]
        if "after_frame_signature" in previous_action:
            return
        if previous_action["step"] >= self.action_counter:
            return

        before_entry = None
        for item in reversed(self.frame_memory[:-1]):
            if item["step"] == previous_action["step"]:
                before_entry = item
                break
        if before_entry is None and len(self.frame_memory) >= 2:
            before_entry = self.frame_memory[-2]
        if before_entry is None:
            return

        changed_pixels = self._changed_pixels(before_entry["frame"], latest_frame.frame)
        levels_delta = latest_frame.levels_completed - previous_action["levels_completed"]
        repeated_state = any(
            item["frame_hash"] == current_hash for item in self.frame_memory[:-1]
        )
        no_change = changed_pixels == 0 and levels_delta == 0
        if no_change:
            failed_actions = getattr(self, "failed_state_actions", None)
            if failed_actions is None:
                self.failed_state_actions = {}
                failed_actions = self.failed_state_actions
            failed_actions.setdefault(before_entry["frame_hash"], set()).add(
                previous_action.get("failure_key") or previous_action["chosen_action"]
            )
            self.pending_actions = []
        elif repeated_state and levels_delta == 0:
            self.pending_actions = []

        self.no_change_streak = (self.no_change_streak + 1) if no_change else 0
        self.repeat_streak = (self.repeat_streak + 1) if (repeated_state and levels_delta == 0) else 0

        planned_retrace = dict(previous_action.get("planned_retrace") or {})
        planned_retrace["observed_level_delta"] = levels_delta
        planned_retrace["observed_changed_pixels"] = changed_pixels
        planned_retrace["observed_frame_hash"] = current_hash
        observed_match = float(planned_retrace.get("match_score", 0.5) or 0.5)
        if levels_delta > 0:
            observed_match = max(observed_match, 0.9)
        elif changed_pixels > 0 and not repeated_state:
            observed_match = min(1.0, observed_match + 0.15)
        elif no_change:
            observed_match = max(0.0, observed_match - 0.25)
        planned_retrace["match_score"] = round(observed_match, 4)
        previous_action["planned_retrace"] = planned_retrace

        self.last_reward_terms = compute_sparse_reward(
            level_gain=levels_delta,
            retrace_match_score=observed_match,
            novel_progress=min(1.0, changed_pixels / 128.0),
            used_long_contemplation=previous_action.get("contemplation_mode") == "long",
            repeat_streak=self.repeat_streak,
            no_change_streak=self.no_change_streak,
        )
        previous_action.update(
            {
                "after_step": self.action_counter,
                "after_state": latest_frame.state.name,
                "after_levels_completed": latest_frame.levels_completed,
                "after_frame_signature": self._frame_signature(latest_frame.frame),
                "after_frame_hash": current_hash,
                "changed_pixels": changed_pixels,
                "levels_delta": levels_delta,
                "state_changed": before_entry["frame_hash"] != current_hash,
                "repeated_state": repeated_state,
                "no_change": no_change,
                "reward_terms": self.last_reward_terms.to_dict(),
            }
        )
        self.reflection_buffer.append(self._compact_history_item(previous_action))

    def _compact_history_item(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "step": item.get("step"),
            "action": item.get("chosen_action"),
            "action_data": item.get("action_data"),
            "failure_key": item.get("failure_key"),
            "levels_before": item.get("levels_completed"),
            "levels_after": item.get("after_levels_completed"),
            "levels_delta": item.get("levels_delta"),
            "changed_pixels": item.get("changed_pixels"),
            "state_changed": item.get("state_changed"),
            "repeated_state": item.get("repeated_state"),
            "plan_before_action": item.get("plan_before_action", ""),
            "frame_before": item.get("frame_signature"),
            "frame_after": item.get("after_frame_signature"),
        }

    def _prompt_history(self) -> list[dict[str, Any]]:
        return [
            self._compact_history_item(item)
            for item in self.history[-self.MAX_HISTORY :]
        ]

    def _save_trace_images(
        self,
        trace_path: str,
        context_images: list[Image.Image] | None,
    ) -> list[str]:
        if not context_images:
            return []
        trace_images = os.getenv("LLM_TRACE_IMAGES", "0").strip().lower()
        if trace_images not in {"1", "true", "yes", "on"}:
            return []
        try:
            base_dir = os.getenv("LLM_TRACE_IMAGE_DIR")
            if not base_dir:
                trace_dir = os.path.dirname(trace_path) or "."
                base_dir = os.path.join(trace_dir, "llm_trace_images")
            os.makedirs(base_dir, exist_ok=True)
            safe_game_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.game_id)
            image_paths = []
            for index, context_image in enumerate(context_images):
                image_path = os.path.join(
                    base_dir,
                    f"{safe_game_id}_step_{self.action_counter:04d}_frame_{index:02d}.png",
                )
                context_image.save(image_path)
                image_paths.append(image_path)
            return image_paths
        except Exception as exc:
            logger.warning("Failed to save LLM trace images: %s", exc)
            return []

    def _fallback_action(self, latest_frame: FrameData, reason: str) -> GameAction:
        ineffective_actions = set(self._ineffective_actions_for_current_state(latest_frame))
        available = [
            action
            for action in [
                GameAction.ACTION1,
                GameAction.ACTION2,
                GameAction.ACTION3,
                GameAction.ACTION4,
                GameAction.ACTION5,
                GameAction.ACTION6,
                GameAction.ACTION7,
            ]
            if self._is_action_available(latest_frame, action)
            and self._model_action_name(action) not in ineffective_actions
        ]
        if not available:
            available = [
                action
                for action in [
                    GameAction.ACTION1,
                    GameAction.ACTION2,
                    GameAction.ACTION3,
                    GameAction.ACTION4,
                    GameAction.ACTION5,
                    GameAction.ACTION6,
                    GameAction.ACTION7,
                ]
                if self._is_action_available(latest_frame, action)
            ]
        if not available:
            action = GameAction.ACTION5
            action.reasoning = {"fallback": True, "reason": reason, "note": "No availability metadata"}
            return action

        action = available[self.action_counter % len(available)]
        if action.is_complex():
            x, y = self._pick_interesting_coordinate(latest_frame.frame, latest_frame)
            action.set_data({"x": x, "y": y})
        action.reasoning = {
            "fallback": True,
            "reason": reason,
            "strategy": "ordered_legal_action_cycle",
        }
        return action

    def _pick_interesting_coordinate(
        self,
        frame_3d: list[list[list[Any]]],
        latest_frame: FrameData | None = None,
    ) -> tuple[int, int]:
        last_grid = frame_3d[-1] if frame_3d else []
        non_zero = []
        failed_points = (
            self._failed_click_points_for_current_state(latest_frame)
            if latest_frame is not None
            else []
        )
        radius = self._click_failure_radius()
        for y, row in enumerate(last_grid[:64]):
            for x, value in enumerate(row[:64]):
                if int(value) != 0:
                    non_zero.append((x, y))
        if failed_points and radius > 0:
            filtered = [
                (x, y)
                for x, y in non_zero
                if all(abs(x - fx) > radius or abs(y - fy) > radius for fx, fy in failed_points)
            ]
            if filtered:
                non_zero = filtered
        if non_zero:
            component_centers = self._component_centers(set(non_zero))
            if component_centers:
                index = self.action_counter % len(component_centers)
                return component_centers[index]
            return non_zero[self.action_counter % len(non_zero)]
        return self.rng.randint(0, 63), self.rng.randint(0, 63)

    def _component_centers(
        self,
        allowed_points: set[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        seen: set[tuple[int, int]] = set()
        components: list[tuple[int, int, int, int, int, int]] = []
        for start in sorted(allowed_points):
            if start in seen:
                continue
            stack = [start]
            seen.add(start)
            cells: list[tuple[int, int]] = []
            while stack:
                x, y = stack.pop()
                cells.append((x, y))
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    point = (nx, ny)
                    if point in seen or point not in allowed_points:
                        continue
                    seen.add(point)
                    stack.append(point)
            xs = [x for x, _ in cells]
            ys = [y for _, y in cells]
            area = len(cells)
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            center_x = round(sum(xs) / area)
            center_y = round(sum(ys) / area)
            components.append((area, (max_x - min_x + 1) * (max_y - min_y + 1), center_x, center_y, min_x, min_y))
        components.sort()
        return [(center_x, center_y) for _area, _bbox_area, center_x, center_y, _min_x, _min_y in components]

    def _available_action_names(self, latest_frame: FrameData) -> list[str]:
        available_actions = latest_frame.available_actions or []
        if not available_actions:
            return [
                "ACTION1",
                "ACTION2",
                "ACTION3",
                "ACTION4",
                "ACTION5",
                "ACTION6",
                "ACTION7",
            ]
        names = []
        for item in available_actions:
            value = int(item.value) if hasattr(item, "value") else int(item)
            names.append(f"ACTION{value}")
        return names

    def _available_model_action_names(self, latest_frame: FrameData) -> list[str]:
        return [
            self.GAME_TO_MODEL_ACTION.get(name, name.lower())
            for name in self._available_action_names(latest_frame)
        ]

    def _model_action_name(self, action: GameAction) -> str:
        return self.GAME_TO_MODEL_ACTION.get(action.name, action.name.lower())

    def _legal_action_instructions(self, available_actions: list[str]) -> str:
        descriptions = {
            "up": '- {"name":"up"}: move up',
            "down": '- {"name":"down"}: move down',
            "left": '- {"name":"left"}: move left',
            "right": '- {"name":"right"}: move right',
            "spacebar": '- {"name":"spacebar"}: activate/confirm',
            "click": '- {"name":"click","x":12,"y":34}: click original grid coordinates, x/y integers in [0,63], not scaled image pixels or STEP-label pixels',
            "undo": '- {"name":"undo"}: undo/reverse',
        }
        return "\n".join(descriptions[action] for action in available_actions if action in descriptions)

    def _grid_components(
        self,
        grid: list[list[Any]],
        max_components: int = 24,
    ) -> list[dict[str, Any]]:
        points_by_color: dict[int, set[tuple[int, int]]] = {}
        for y, row in enumerate(grid):
            for x, value in enumerate(row):
                try:
                    color = int(value)
                except (TypeError, ValueError):
                    color = 0
                if color == 0:
                    continue
                points_by_color.setdefault(color, set()).add((x, y))

        components: list[dict[str, Any]] = []
        for color, remaining in points_by_color.items():
            while remaining:
                seed = remaining.pop()
                stack = [seed]
                points = [seed]
                while stack:
                    x, y = stack.pop()
                    for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if (nx, ny) in remaining:
                            remaining.remove((nx, ny))
                            stack.append((nx, ny))
                            points.append((nx, ny))
                xs = [point[0] for point in points]
                ys = [point[1] for point in points]
                bbox = [min(xs), min(ys), max(xs), max(ys)]
                components.append(
                    {
                        "id": f"c{color}_{bbox[0]}_{bbox[1]}_{len(points)}",
                        "color": color,
                        "size": len(points),
                        "bbox": bbox,
                        "center": [round(sum(xs) / len(xs), 2), round(sum(ys) / len(ys), 2)],
                    }
                )
        components.sort(key=lambda item: (-int(item["size"]), item["color"], item["bbox"]))
        return components[:max_components]

    def _transition_descriptor(
        self,
        before_3d: list[list[list[Any]]],
        after_3d: list[list[list[Any]]],
    ) -> dict[str, Any]:
        before = before_3d[-1] if before_3d else []
        after = after_3d[-1] if after_3d else []
        height = max(len(before), len(after))
        width = max(
            max((len(row) for row in before), default=0),
            max((len(row) for row in after), default=0),
        )
        changed_by_color: dict[str, int] = {}
        changed_points: list[list[int]] = []
        for y in range(height):
            before_row = before[y] if y < len(before) else []
            after_row = after[y] if y < len(after) else []
            for x in range(width):
                before_value = before_row[x] if x < len(before_row) else 0
                after_value = after_row[x] if x < len(after_row) else 0
                if before_value == after_value:
                    continue
                key = f"{before_value}->{after_value}"
                changed_by_color[key] = changed_by_color.get(key, 0) + 1
                if len(changed_points) < 16:
                    changed_points.append([x, y, int(before_value), int(after_value)])
        before_components = self._grid_components(before, max_components=16)
        after_components = self._grid_components(after, max_components=16)
        return {
            "changed_pixels": self._changed_pixels(before_3d, after_3d),
            "changed_color_pairs": dict(
                sorted(changed_by_color.items(), key=lambda item: -item[1])[:12]
            ),
            "changed_point_samples": changed_points,
            "before_top_components": before_components[:8],
            "after_top_components": after_components[:8],
            "component_count_delta": len(after_components) - len(before_components),
        }

    def _frame_descriptor(self, frame_3d: list[list[list[Any]]]) -> dict[str, Any]:
        grid = frame_3d[-1] if frame_3d else []
        if not grid:
            return {"height": 0, "width": 0, "colors": {}, "objects": [], "recent_transitions": []}
        height = len(grid)
        width = max((len(row) for row in grid), default=0)
        colors: dict[str, dict[str, Any]] = {}
        for y, row in enumerate(grid):
            for x, value in enumerate(row):
                color = int(value)
                if color == 0:
                    continue
                key = str(color)
                item = colors.setdefault(
                    key,
                    {"count": 0, "bbox": [x, y, x, y], "sample": []},
                )
                item["count"] += 1
                bbox = item["bbox"]
                bbox[0] = min(bbox[0], x)
                bbox[1] = min(bbox[1], y)
                bbox[2] = max(bbox[2], x)
                bbox[3] = max(bbox[3], y)
                if len(item["sample"]) < 6:
                    item["sample"].append([x, y])
        top_colors = sorted(colors.items(), key=lambda pair: pair[1]["count"], reverse=True)[:10]
        recent_transitions: list[dict[str, Any]] = []
        for before_entry, after_entry in zip(self.frame_memory[-4:-1], self.frame_memory[-3:]):
            recent_transitions.append(
                {
                    "from_step": before_entry.get("step"),
                    "to_step": after_entry.get("step"),
                    **self._transition_descriptor(before_entry.get("frame", []), after_entry.get("frame", [])),
                }
            )
        return {
            "height": height,
            "width": width,
            "nonzero_colors": {key: value for key, value in top_colors},
            "objects": self._grid_components(grid),
            "recent_transitions": recent_transitions,
            "interpretation_instruction": (
                "Use objects as candidate pieces, goals, blockers, keys, doors, hazards, or UI. "
                "Use transitions to infer action mechanics before choosing the next action."
            ),
        }

    def _is_action_available(self, latest_frame: FrameData, action: GameAction) -> bool:
        available_actions = latest_frame.available_actions or []
        if not available_actions:
            return action is not GameAction.RESET
        available_ids = {
            int(item.value) if hasattr(item, "value") else int(item)
            for item in available_actions
        }
        return int(action.value) in available_ids

    def _clamp_coordinate(self, value: Any) -> int:
        try:
            coord = int(value)
        except (TypeError, ValueError):
            coord = 0
        return max(0, min(63, coord))

    def _click_failure_radius(self) -> int:
        try:
            return max(0, int(os.getenv("LLM_CLICK_FAILURE_RADIUS", "0")))
        except ValueError:
            return 0

    def _failed_click_points_for_current_state(
        self, latest_frame: FrameData | None
    ) -> list[tuple[int, int]]:
        if latest_frame is None:
            return []
        points: list[tuple[int, int]] = []
        for key in self._ineffective_actions_for_current_state(latest_frame):
            match = re.fullmatch(r"click@(\d+),(\d+)", key)
            if match:
                points.append((int(match.group(1)), int(match.group(2))))
        return points

    def _click_near_failed(
        self,
        spec: dict[str, Any],
        latest_frame: FrameData,
    ) -> bool:
        radius = self._click_failure_radius()
        if radius <= 0:
            return False
        x = self._clamp_coordinate(spec.get("x", 0))
        y = self._clamp_coordinate(spec.get("y", 0))
        for failed_x, failed_y in self._failed_click_points_for_current_state(latest_frame):
            if abs(x - failed_x) <= radius and abs(y - failed_y) <= radius:
                return True
        return False

    def _frame_signature(self, frame_3d: list[list[list[Any]]]) -> dict[str, Any]:
        last_grid = frame_3d[-1] if frame_3d else []
        if not last_grid:
            return {"height": 0, "width": 0, "non_zero": 0}
        height = len(last_grid)
        width = len(last_grid[0]) if last_grid[0] else 0
        non_zero = sum(1 for row in last_grid for value in row if int(value) != 0)
        return {"height": height, "width": width, "non_zero": non_zero}

    def _frame_hash(self, frame_3d: list[list[list[Any]]]) -> str:
        grid = frame_3d[-1] if frame_3d else []
        payload = json.dumps(
            self._comparison_grid(grid), separators=(",", ":"), ensure_ascii=True
        )
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]

    def _border_ignore_pixels(self) -> int:
        raw_value = os.getenv("LLM_FRAME_BORDER_IGNORE", str(self.FRAME_BORDER_IGNORE))
        try:
            return max(0, int(raw_value))
        except ValueError:
            return self.FRAME_BORDER_IGNORE

    def _comparison_grid(self, grid: list[list[Any]]) -> list[list[Any]]:
        border = self._border_ignore_pixels()
        if border == 0 or len(grid) <= border * 2:
            return grid
        trimmed = []
        for row in grid[border:-border]:
            if len(row) <= border * 2:
                trimmed.append(row)
            else:
                trimmed.append(row[border:-border])
        return trimmed

    def _changed_pixels(
        self,
        before_3d: list[list[list[Any]]],
        after_3d: list[list[list[Any]]],
    ) -> int:
        before = self._comparison_grid(before_3d[-1] if before_3d else [])
        after = self._comparison_grid(after_3d[-1] if after_3d else [])
        height = max(len(before), len(after))
        width = max(
            max((len(row) for row in before), default=0),
            max((len(row) for row in after), default=0),
        )
        changed = 0
        for y in range(height):
            before_row = before[y] if y < len(before) else []
            after_row = after[y] if y < len(after) else []
            for x in range(width):
                before_value = before_row[x] if x < len(before_row) else 0
                after_value = after_row[x] if x < len(after_row) else 0
                if before_value != after_value:
                    changed += 1
        return changed

    def _frame_to_image(self, frame_3d: list[list[list[Any]]]) -> Image.Image:
        last_grid = frame_3d[-1] if frame_3d else []
        if not last_grid:
            last_grid = [[0 for _ in range(64)] for _ in range(64)]

        height = max(len(last_grid), 1)
        width = max(max((len(row) for row in last_grid), default=0), 1)
        image = Image.new("RGB", (width, height), self.ARC_PALETTE[0])
        pixels = []
        for y in range(height):
            row = last_grid[y] if y < len(last_grid) else []
            for x in range(width):
                value = row[x] if x < len(row) else 0
                try:
                    color_index = int(value) % len(self.ARC_PALETTE)
                except (TypeError, ValueError):
                    color_index = 0
                pixels.append(self.ARC_PALETTE[color_index])
        image.putdata(pixels)

        if self.FRAME_IMAGE_SCALE > 1:
            resampling = getattr(Image, "Resampling", Image).NEAREST
            image = image.resize(
                (image.width * self.FRAME_IMAGE_SCALE, image.height * self.FRAME_IMAGE_SCALE),
                resampling,
            )
        return image

    def _build_context_images(
        self,
        latest_frame_3d: list[list[list[Any]]],
        limit: int | None = None,
    ) -> list[Image.Image]:
        frame_limit = limit or self._action_context_frames()
        recent_entries = self.frame_memory[-frame_limit:] or [
            {"step": self.action_counter, "frame": latest_frame_3d}
        ]
        return [
            self._label_image(self._frame_to_image(item["frame"]), f"STEP {item['step']}")
            for item in recent_entries
        ]

    def _label_font(self, image_font: Any) -> Any:
        try:
            return image_font.truetype("DejaVuSans-Bold.ttf", 32)
        except OSError:
            try:
                return image_font.load_default(size=32)
            except TypeError:
                return image_font.load_default()

    def _label_image(self, image: Image.Image, label: str) -> Image.Image:
        labeled = image.copy()
        try:
            from PIL import ImageDraw, ImageFont

            draw = ImageDraw.Draw(labeled)
            draw.text(
                (8, 6),
                label,
                font=self._label_font(ImageFont),
                fill=(255, 32, 32),
                stroke_width=3,
                stroke_fill=(0, 0, 0),
            )
            return labeled
        except Exception as exc:
            logger.warning("Falling back to bitmap STEP label: %s", exc)
            self._draw_bitmap_text(labeled, label.upper(), 4, 4, 2)
            return labeled

    def _draw_bitmap_text(
        self,
        image: Image.Image,
        text: str,
        x: int,
        y: int,
        scale: int,
        color: tuple[int, int, int] = (255, 65, 54),
    ) -> None:
        cursor = x
        for char in text:
            glyph = self.LABEL_GLYPHS.get(char, self.LABEL_GLYPHS[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit != "1":
                        continue
                    left = cursor + gx * scale
                    top = y + gy * scale
                    for py in range(scale):
                        for px in range(scale):
                            xx = left + px
                            yy = top + py
                            if 0 <= xx < image.width and 0 <= yy < image.height:
                                image.putpixel((xx, yy), color)
            cursor += 4 * scale
            if cursor >= image.width:
                break

    def _pretty_print_3d(self, array_3d: list[list[list[Any]]]) -> str:
        lines = []
        for i, block in enumerate(array_3d):
            lines.append(f"Grid {i}:")
            for row in block:
                lines.append(f"  {row}")
        return "\n".join(lines)

# Backwards-compatible alias for notebook imports.
MyAgent = GemmaMechanicsAgent
