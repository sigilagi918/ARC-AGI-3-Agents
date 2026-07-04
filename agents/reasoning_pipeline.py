from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ContemplationMode = Literal["none", "short", "long"]
EvidenceSource = Literal["frame", "ocr", "cnn", "transition", "sandbox", "memory"]
ActionName = Literal["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION6", "ACTION7", "RESET"]


@dataclass(slots=True)
class OCRObservation:
    text: str
    normalized_text: str = ""
    bbox: tuple[int, int, int, int] | None = None
    confidence: float = 0.0
    kind: Literal["hud", "counter", "label", "glyph_like", "unknown"] = "unknown"


@dataclass(slots=True)
class CNNDetection:
    label: str
    score: float = 0.0
    bbox: tuple[int, int, int, int] | None = None
    role_hint: Literal["player", "target", "blocker", "collectible", "ui", "unknown"] = "unknown"
    attributes: dict[str, Any] = field(default_factory=dict)
    points: list[tuple[int, int]] = field(default_factory=list)


@dataclass(slots=True)
class TransitionSummary:
    from_step: int | None = None
    to_step: int | None = None
    changed_pixels: int = 0
    change_ratio: float = 0.0
    repeated_state: bool = False
    no_change: bool = False
    changed_regions: list[dict[str, Any]] = field(default_factory=list)
    changed_objects: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class CandidateAction:
    name: ActionName
    x: int | None = None
    y: int | None = None
    reasoning: str = ""
    expected_effect: str = ""


@dataclass(slots=True)
class StoryboardFrame:
    index: int
    caption: str
    predicted_change: str
    action: CandidateAction | None = None
    expected_frame_hash: str = ""


@dataclass(slots=True)
class SandboxContext:
    last_match_score: float | None = None
    last_mismatch_tags: list[str] = field(default_factory=list)
    last_adjustment: str = ""


@dataclass(slots=True)
class EvidencePacket:
    game_id: str
    step: int
    level_index: int
    state: str
    frame_hash: str
    frame_descriptor: dict[str, Any]
    candidate_actions: list[CandidateAction] = field(default_factory=list)
    transition_summary: TransitionSummary | None = None
    ocr_summary: list[OCRObservation] = field(default_factory=list)
    cnn_summary: list[CNNDetection] = field(default_factory=list)
    reflection_memory: str = ""
    sandbox_context: SandboxContext | None = None
    policy_flags: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ContemplationGateInputs:
    new_level: bool = False
    no_change_streak: int = 0
    repeat_streak: int = 0
    candidate_confidence: float = 1.0
    retrace_match_score: float = 1.0
    sandbox_failed: bool = False
    salient_ui_change: bool = False
    budget_remaining_tokens: int = 0
    global_seconds_remaining: float = 0.0
    short_plan_in_progress: bool = False


@dataclass(slots=True)
class ContemplationDecision:
    should_run: bool
    mode: ContemplationMode
    reason: str


@dataclass(slots=True)
class PlanCandidate:
    frame_reverse_engineering: str
    mechanics_hypothesis: str
    plan_summary: str
    video_storyboard: list[StoryboardFrame]
    actions: list[CandidateAction]
    expected_outcome: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    token_mode: ContemplationMode = "short"
    sources: list[EvidenceSource] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RetraceResult:
    predicted_actions: list[CandidateAction] = field(default_factory=list)
    executed_prefix: list[CandidateAction] = field(default_factory=list)
    predicted_level_delta: int = 0
    observed_level_delta: int = 0
    predicted_changed_pixels: int = 0
    observed_changed_pixels: int = 0
    predicted_frame_hash: str = ""
    observed_frame_hash: str = ""
    match_score: float = 0.0
    mismatch_tags: list[str] = field(default_factory=list)
    recommended_adjustment: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RewardTerms:
    level_gain_reward: float = 0.0
    prediction_match_reward: float = 0.0
    novel_progress_reward: float = 0.0
    token_efficiency_reward: float = 0.0
    wasted_token_penalty: float = 0.0
    loop_penalty: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.level_gain_reward
            + self.prediction_match_reward
            + self.novel_progress_reward
            + self.token_efficiency_reward
            - self.wasted_token_penalty
            - self.loop_penalty
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["total"] = self.total
        return payload


@dataclass(slots=True)
class StepTrace:
    evidence: EvidencePacket
    contemplation: ContemplationDecision
    plan_candidate: PlanCandidate | None = None
    retrace: RetraceResult | None = None
    rewards: RewardTerms | None = None
    executed_action: CandidateAction | None = None
    observed_outcome: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def choose_contemplation_mode(inputs: ContemplationGateInputs) -> ContemplationDecision:
    if inputs.short_plan_in_progress and inputs.retrace_match_score >= 0.75:
        return ContemplationDecision(False, "none", "validated short plan still progressing")
    if inputs.global_seconds_remaining <= 120 or inputs.budget_remaining_tokens <= 0:
        return ContemplationDecision(False, "none", "time or token budget exhausted")
    if inputs.new_level:
        return ContemplationDecision(True, "long", "new level")
    if inputs.sandbox_failed:
        return ContemplationDecision(True, "long", "sandbox retrace failed")
    if inputs.no_change_streak >= 3:
        return ContemplationDecision(True, "long", "no-change streak")
    if inputs.repeat_streak >= 4:
        return ContemplationDecision(True, "long", "repeated-state streak")
    if inputs.candidate_confidence < 0.55:
        return ContemplationDecision(True, "long", "low planner confidence")
    if inputs.retrace_match_score < 0.45:
        return ContemplationDecision(True, "long", "prediction mismatch")
    if inputs.salient_ui_change:
        return ContemplationDecision(True, "short", "new salient ui or object regime")
    return ContemplationDecision(False, "short", "standard short-path planning")


def compute_sparse_reward(
    *,
    level_gain: int,
    retrace_match_score: float,
    novel_progress: float,
    used_long_contemplation: bool,
    repeat_streak: int,
    no_change_streak: int,
) -> RewardTerms:
    level_gain_reward = 100.0 * max(0, level_gain)
    prediction_match_reward = 25.0 * max(0.0, min(1.0, retrace_match_score))
    novel_progress_reward = 10.0 * max(0.0, min(1.0, novel_progress))
    if used_long_contemplation and retrace_match_score < 0.45:
        token_efficiency_reward = 0.0
        wasted_token_penalty = 8.0
    elif used_long_contemplation:
        token_efficiency_reward = 2.0
        wasted_token_penalty = 0.0
    else:
        token_efficiency_reward = 8.0
        wasted_token_penalty = 0.0
    loop_penalty = float(max(0, repeat_streak - 1) + max(0, no_change_streak - 1))
    return RewardTerms(
        level_gain_reward=level_gain_reward,
        prediction_match_reward=prediction_match_reward,
        novel_progress_reward=novel_progress_reward,
        token_efficiency_reward=token_efficiency_reward,
        wasted_token_penalty=wasted_token_penalty,
        loop_penalty=loop_penalty,
    )
