# Robust Reasoning Pipeline

## Goal

Define a single runtime pipeline for ARC-AGI-3 agents that:
- starts from live frames only,
- converts frames into structured evidence,
- spends long-form model tokens sparingly,
- plans through predicted state changes instead of raw action guesses,
- retraces plans in a local sandbox before and after execution,
- learns from prediction error rather than only final score.

This document is a contract for integrating the existing runtime pieces already present in this repo:
- `GemmaMechanicsAgent` for descriptors, reflection memory, and plan queues.
- `VLLMReverseVideoAgent` for storyboard-first planning and long contemplation.
- `SigilSandboxPlannerV26` for bounded retrace and local rollouts.
- `FactoryReasoningAgent` for sparse-token reward accounting.

## Principles

- Use live frame evidence only. No known routes, prior-plan datasets, memorized solutions, or cross-game leakage.
- Keep the solver in control. Long contemplation supports action choice; it does not replace local search or exact validated paths.
- Require explicit intermediate artifacts. Every expensive step must emit a structured object that can be logged, scored, and compared with outcomes.
- Spend 10,000-token contemplation only when uncertainty or stall evidence justifies it.
- Retrace every nontrivial plan. The model is trusted for hypotheses, not for authority.

## Runtime Artifacts

### Evidence Packet

A per-step artifact built before planning. It is the only input to long contemplation and policy planning.

Fields:
- `game_id`, `step`, `level_index`, `frame_hash`, `state`
- `frame_descriptor`: output from `_frame_descriptor(...)`
- `ocr_summary`: HUD text, counters, glyph-like regions, confidence, span boxes
- `cnn_summary`: object detections, masks, saliency hints, controllable-object candidates
- `transition_summary`: recent before/after deltas, changed regions, changed objects, no-change counts
- `candidate_actions`: legal actions and click candidates valid for the exact state
- `reflection_memory`: current compact working memory
- `sandbox_context`: last retrace mismatch summary, if any
- `policy_flags`: no-priors, exact-route-disabled, bfs-enabled, contemplation-budget-left

### Contemplation Note

A long-form research note produced only when the gate opens.

Required sections:
- Objects and spatial relations
- Candidate mechanics
- Win condition
- Action experiments
- Recommended policy
- Avoid

Rules:
- It must cite only fields from the Evidence Packet.
- It may propose hypotheses, but each hypothesis must imply a checkable predicted state change.
- It should end with a compact plan objective that can be converted into a storyboard and action set.

### Plan Candidate

A structured output produced by the planner model.

Fields:
- `frame_reverse_engineering`
- `mechanics_hypothesis`
- `plan_summary`
- `video_storyboard`: 1 to 4 predicted next states
- `actions`: 1 to 4 legal actions
- `expected_outcome`: predicted frame hash summary, changed-region summary, expected level delta
- `confidence`: 0.0 to 1.0
- `token_mode`: `short` or `long`

### Retrace Result

Produced by local sandbox replay.

Fields:
- `predicted_actions`
- `executed_prefix`
- `predicted_level_delta`
- `observed_level_delta`
- `predicted_changed_pixels`
- `observed_changed_pixels`
- `predicted_frame_hash`
- `observed_frame_hash`
- `match_score`
- `mismatch_tags`
- `recommended_adjustment`

### Reflection Memory

A compact persistent memory updated every fixed transition interval or on major mismatch.

Required sections:
- Rules
- Goal
- Progress
- Avoid

It must remain short, evidence-backed, and revisable. Reflection can invalidate queued actions.

## Decision Loop

1. Observe the newest frame.
2. Build `EvidencePacket` from raw frame, recent transitions, OCR summary, CNN summary, and legal actions.
3. Evaluate the contemplation gate.
4. If the gate opens, produce a long-form `ContemplationNote` with up to 10,000 tokens.
5. Generate one or more `PlanCandidate` objects from the Evidence Packet plus optional contemplation note.
6. Score candidates locally using legality, confidence, click quality, predicted progress, and prior mismatches.
7. Retrace the top candidate in the sandbox for 1 to 2 steps.
8. Execute only the first action, or a very short validated prefix.
9. Observe the real next frame.
10. Compare prediction versus reality and produce `RetraceResult`.
11. Update reward terms, reflection memory, and future contemplation gating signals.
12. Repeat until win, timeout, or hard stop.

## Contemplation Gate

Long contemplation is allowed only when at least one high-value condition is true.

Open the 10,000-token gate when:
- entering a new level,
- a repeated-state threshold is hit,
- a no-change threshold is hit,
- a plan candidate confidence is below target,
- sandbox retrace disagrees with model prediction,
- local search cannot separate top candidates,
- OCR or CNN detects a new salient UI/object regime.

Keep the gate closed when:
- a validated short plan is still progressing,
- a sandbox-validated route prefix exists,
- the current step is routine and prediction error is low,
- global or per-game time budget is too tight.

Recommended defaults:
- `new_level`: open
- `no_change_streak >= 3`: open
- `repeat_streak >= 4`: open
- `candidate_confidence < 0.55`: open
- `retrace_match_score < 0.45`: open
- otherwise: closed

## Sparse Token Reward

Use the long token budget as a resource, not a right.

Per-step reward terms:
- `level_gain_reward`: large positive for completed levels or win
- `prediction_match_reward`: positive when storyboard and actual frame agree
- `novel_progress_reward`: positive for meaningful new states
- `token_efficiency_reward`: positive when long contemplation is skipped or used well
- `wasted_token_penalty`: negative when long contemplation is used and prediction mismatch remains high
- `loop_penalty`: negative for repeated states or no-change loops

Recommended formula:
- `total = 100 * level_gain + 25 * prediction_match + 10 * novel_progress + token_efficiency - wasted_token_penalty - loop_penalty`

Recommended token efficiency rule:
- no long contemplation used: `+8`
- long contemplation used and retrace match is good: `+2`
- long contemplation used and retrace match is poor: `-8`

## OCR Role

OCR is advisory evidence, not a controller.

Use OCR for:
- scoreboard digits,
- level labels,
- text counters,
- glyph-like tutorial hints,
- icon/text disambiguation.

Do not let OCR directly emit actions.

Required OCR output fields:
- `text`
- `normalized_text`
- `bbox`
- `confidence`
- `kind`: `hud`, `counter`, `label`, `glyph_like`, `unknown`

## CNN Role

CNN is also advisory evidence, not a controller.

Use CNN or local visual modules for:
- object proposals,
- connected-component classification,
- saliency,
- likely controllable-object ranking,
- likely target or blocker ranking,
- transition-region segmentation.

Do not let CNN directly emit actions.

Required CNN output fields:
- `label`
- `bbox`
- `mask_ref` or `points`
- `score`
- `attributes`
- `role_hint`: `player`, `target`, `blocker`, `collectible`, `ui`, `unknown`

## Planning Workflow

### Short path

Use when the gate is closed.
- Build Evidence Packet.
- Generate 1 to 3 compact candidates.
- Score locally.
- Sandbox retrace top candidate.
- Execute first validated action.

### Long path

Use when the gate is open.
- Build Evidence Packet.
- Run 10,000-token contemplation.
- Convert contemplation into 1 to 3 storyboarded candidates.
- Use arbiter if needed.
- Sandbox retrace top candidate.
- Execute first validated action.
- Penalize long-path usage if retrace mismatch is poor.

## Retrace Workflow

Pre-action retrace:
- Validate that the chosen plan is legal.
- Estimate whether the first 1 to 2 actions move toward the predicted storyboard.
- Reject obviously contradictory plans.

Post-action retrace:
- Compare predicted versus actual frame hash and changed regions.
- Mark the underlying mechanics hypothesis as confirmed, uncertain, or contradicted.
- If contradicted, clear queued actions and force replanning.

## Failure Handling

If the planner fails:
- fall back to compact short-path generation,
- keep the Evidence Packet and failure reason in trace logs,
- do not silently continue with stale queued actions.

If OCR or CNN fails:
- leave their summaries empty,
- continue with raw frame descriptor and transition evidence,
- log the missing evidence source explicitly.

If sandbox retrace fails:
- execute at most one reversible action,
- lower confidence,
- increase the chance that the long gate opens next step.

## Logging Requirements

Each step should emit one structured trace row containing:
- Evidence Packet summary
- whether long contemplation was used
- token budget and estimated use
- chosen candidate summary
- sandbox retrace result
- executed action
- actual observed outcome
- sparse reward terms
- updated reflection summary

## Integration Mapping

Use these current repo hooks:
- `GemmaMechanicsAgent._frame_descriptor(...)` as the base for `frame_descriptor`
- `GemmaMechanicsAgent._run_reflection(...)` for reflection updates
- `GemmaMechanicsAgent.pending_actions` for short validated plan prefixes
- `VLLMReverseVideoAgent._ensure_level_contemplation(...)` for long-form contemplation
- `VLLMReverseVideoAgent._render_storyboard_video(...)` for visualized predicted execution
- `SigilSandboxPlannerV26.choose(...)` and rollout helpers for retrace
- `FactoryReasoningAgent._reflection_token_ledger(...)` as the base sparse-token reward ledger

## Suggested Implementation Order

1. Create a shared typed contract for Evidence Packet, candidate plans, retrace results, and reward terms.
2. Refactor frame, OCR, and CNN evidence into one builder that returns an Evidence Packet.
3. Add a contemplation gate module that decides whether the long path opens.
4. Route both Gemma and vLLM planners through the same candidate contract.
5. Add retrace mismatch scoring before and after execution.
6. Persist step traces and reward terms into JSONL for later analysis.
7. Only after the above, tune model prompts or budgets.

## Non-Goals

- Replacing local search with text reasoning.
- Allowing prior-plan replay in this pipeline by default.
- Spending long tokens every step.
- Treating OCR or CNN as direct action policies.
