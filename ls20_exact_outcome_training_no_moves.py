#!/usr/bin/env python3
"""LS20 outcome training without exact-move behavior cloning.

Training target is action-conditioned transition outcome, not the observed next
move as a policy label. The observed action is an input candidate_action; the
labels are effects such as changed/level_up/delta/pixel_delta/value.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


DEFAULT_CFG = {
    "height": 64,
    "width": 64,
    "colors": 16,
    "max_action_id": 4097,
    "action_embed": 32,
    "hidden": 192,
}


def _as_grid(value: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(value, dtype=np.int64)
    except Exception:
        return None
    if arr.ndim == 3:
        arr = arr[-1]
    if arr.ndim != 2 or arr.size == 0:
        return None
    h, w = arr.shape
    out = np.zeros((64, 64), dtype=np.int64)
    hh = min(64, h)
    ww = min(64, w)
    out[:hh, :ww] = np.clip(arr[:hh, :ww], 0, 15)
    return out


def _action_id(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, dict):
        for key in ("id", "action_id", "action"):
            out = _action_id(value.get(key))
            if out is not None:
                return out
    if hasattr(value, "value"):
        return _action_id(getattr(value, "value"))
    if hasattr(value, "id"):
        return _action_id(getattr(value, "id"))
    text = str(value)
    if "ACTION" in text:
        try:
            return int(text.split("ACTION", 1)[1].split(":", 1)[0].split()[0])
        except Exception:
            return None
    try:
        return int(text)
    except Exception:
        return None


def _event_records(path: str | Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def load_outcome_rows(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    prev_grid: np.ndarray | None = None
    prev_level = 0

    for path in paths:
        for event in _event_records(path):
            data = event.get("data") if isinstance(event.get("data"), dict) else event
            frame = _as_grid(data.get("frame") if isinstance(data, dict) else None)
            if frame is None and isinstance(data, dict):
                frame = _as_grid(data.get("frames") or data.get("grid"))
            level = data.get("levels_completed", data.get("level", prev_level)) if isinstance(data, dict) else prev_level
            try:
                level = int(level or 0)
            except Exception:
                level = prev_level

            # Observer action_outcome rows already contain action-conditioned labels.
            if event.get("type") in {"action_outcome", "blindsight_outcome"}:
                aid = _action_id(event.get("action"))
                if aid is None or pending is None:
                    continue
                curr_grid = frame if frame is not None else pending.get("next_frame")
                if curr_grid is None:
                    curr_grid = pending["grid"]
                pixel_delta = int(np.count_nonzero(curr_grid != pending["grid"]))
                level_delta = event.get("level_delta")
                try:
                    level_delta = int(level_delta or 0)
                except Exception:
                    level_delta = 0
                changed = bool(event.get("changed", pixel_delta > 0))
                state = str(event.get("state", ""))
                done = "WIN" in state or "GAME_OVER" in state
                level_up = level_delta > 0
                value = (2.5 * level_delta) + (0.6 if changed else -0.1) + min(pixel_delta, 2048) / 2048.0
                if "GAME_OVER" in state:
                    value -= 1.0
                rows.append({
                    "grid": pending["grid"],
                    "action_id": int(aid),
                    "changed": float(changed),
                    "level_up": float(level_up),
                    "done": float(done),
                    "delta_level": float(level_delta),
                    "pixel_delta": float(pixel_delta),
                    "value": float(value),
                })
                continue

            # ARC recording rows usually expose the chosen action in action_input.
            # We use that action only as the candidate_action input and derive the
            # target from the following frame transition.
            action_input = data.get("action_input") if isinstance(data, dict) else None
            aid = _action_id(action_input)
            if pending is not None and frame is not None:
                pixel_delta = int(np.count_nonzero(frame != pending["grid"]))
                level_delta = int(level - pending["level"])
                state = str(data.get("state", "")) if isinstance(data, dict) else ""
                done = "WIN" in state or "GAME_OVER" in state
                changed = pixel_delta > 0
                level_up = level_delta > 0
                value = (2.5 * level_delta) + (0.6 if changed else -0.1) + min(pixel_delta, 2048) / 2048.0
                if "GAME_OVER" in state:
                    value -= 1.0
                rows.append({
                    "grid": pending["grid"],
                    "action_id": int(pending["action_id"]),
                    "changed": float(changed),
                    "level_up": float(level_up),
                    "done": float(done),
                    "delta_level": float(level_delta),
                    "pixel_delta": float(pixel_delta),
                    "value": float(value),
                })
            if frame is not None:
                prev_grid = frame
                prev_level = level
            if aid is not None and frame is not None:
                pending = {"grid": frame, "level": level, "action_id": int(aid)}
    return rows


class OutcomeDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        grid = torch.as_tensor(r["grid"], dtype=torch.long).clamp(0, 15)
        action = torch.tensor(int(r["action_id"]), dtype=torch.long)
        targets = torch.tensor([
            float(r["changed"]),
            float(r["level_up"]),
            float(r["done"]),
            float(r["delta_level"]),
            math.log1p(max(0.0, float(r["pixel_delta"]))),
            float(r["value"]),
        ], dtype=torch.float32)
        return grid, action, targets


class LS20OutcomeModel(nn.Module):
    def __init__(self, cfg: dict[str, Any] | None = None):
        super().__init__()
        self.cfg = dict(DEFAULT_CFG)
        if cfg:
            self.cfg.update(cfg)
        c = int(self.cfg["colors"])
        ae = int(self.cfg["action_embed"])
        hidden = int(self.cfg["hidden"])
        self.embed = nn.Embedding(int(self.cfg["max_action_id"]), ae)
        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Linear(64 + ae, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden // 2), nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 6),
        )

    def forward(self, grid: torch.Tensor, action_id: torch.Tensor) -> torch.Tensor:
        if grid.ndim == 2:
            grid = grid.unsqueeze(0)
        x = F.one_hot(grid.long().clamp(0, 15), num_classes=int(self.cfg["colors"])).permute(0, 3, 1, 2).float()
        z = self.conv(x).flatten(1)
        a = self.embed(action_id.long().clamp(0, int(self.cfg["max_action_id"]) - 1))
        return self.head(torch.cat([z, a], dim=1))


def train(jsonl: list[str], out: str, epochs: int = 25, batch_size: int = 128, lr: float = 1e-3) -> None:
    rows = load_outcome_rows(jsonl)
    if not rows:
        raise SystemExit("no outcome rows found")
    ds = OutcomeDataset(rows)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LS20OutcomeModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(1, epochs + 1):
        total = 0.0
        n = 0
        for grid, action, target in dl:
            grid = grid.to(device)
            action = action.to(device)
            target = target.to(device)
            pred = model(grid, action)
            loss_bin = F.binary_cross_entropy_with_logits(pred[:, :3], target[:, :3])
            loss_reg = F.smooth_l1_loss(pred[:, 3:], target[:, 3:])
            loss = loss_bin + loss_reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * grid.size(0)
            n += grid.size(0)
        print(f"epoch={ep} loss={total / max(1, n):.6f} rows={len(rows)}")
    torch.save({"cfg": model.cfg, "state_dict": model.state_dict(), "rows": len(rows)}, out)


def load_model(path: str | Path):
    ckpt = torch.load(path, map_location="cpu")
    cfg = dict(DEFAULT_CFG)
    cfg.update(ckpt.get("cfg", {}))
    model = LS20OutcomeModel(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg


def _available_id(action: Any) -> int | None:
    return _action_id(action)


def score_available_actions(model: nn.Module, grid: Any, available_actions: Iterable[Any], cfg: dict[str, Any] | None = None):
    g = _as_grid(grid)
    if g is None:
        return []
    ids = []
    for action in available_actions or []:
        aid = _available_id(action)
        if aid is not None and aid > 0:
            ids.append(int(aid))
    if not ids:
        ids = [1, 2, 3, 4, 5]
    ids = sorted(set(ids))
    device = next(model.parameters()).device
    grid_t = torch.as_tensor(np.stack([g] * len(ids)), dtype=torch.long, device=device)
    action_t = torch.as_tensor(ids, dtype=torch.long, device=device)
    with torch.no_grad():
        pred = model(grid_t, action_t).cpu()
    rows = []
    for aid, row in zip(ids, pred):
        changed = float(torch.sigmoid(row[0]))
        level_up = float(torch.sigmoid(row[1]))
        done = float(torch.sigmoid(row[2]))
        delta_level = float(row[3])
        pixel_delta = float(torch.expm1(row[4]).clamp(min=0.0))
        value = float(row[5]) + 2.0 * level_up + 0.4 * changed - 0.2 * done
        rows.append({
            "action_id": int(aid),
            "changed": changed,
            "level_up": level_up,
            "done": done,
            "delta_level": delta_level,
            "pixel_delta": pixel_delta,
            "value": value,
        })
    rows.sort(key=lambda r: r["value"], reverse=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ns = ap.parse_args()
    paths: list[str] = []
    for pat in ns.jsonl:
        matches = glob.glob(pat)
        paths.extend(matches or [pat])
    train(paths, ns.out, epochs=ns.epochs, batch_size=ns.batch_size, lr=ns.lr)


if __name__ == "__main__":
    main()
