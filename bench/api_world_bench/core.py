from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    os.replace(temporary, path)


def C(error: float, tau: float) -> float:
    if not (math.isfinite(error) and math.isfinite(tau) and error >= 0 and tau > 0):
        raise ValueError("C requires finite nonnegative error and positive tau")
    return 100 * max(0.0, 1 - error / tau)


def Q(actual: float, target: float) -> float:
    return C(abs(actual - target), abs(target))


def B(actual: float, target: float) -> float:
    if not (math.isfinite(actual) and math.isfinite(target) and actual > 0 and target > 0):
        return 0.0
    return 100 * min(actual, target) / max(actual, target)


@dataclass
class Metric:
    name: str
    value: Any = None
    unit: str = ""
    raw_score: float | None = None
    status: str = "fail"  # measured, fail, skipped_semantic_fail, missing_event, evaluator_error
    reason: str = ""
    evidence: list[int] = field(default_factory=list)
    window: dict = field(default_factory=dict)
    measurement_notes: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.status in {"fail", "skipped_semantic_fail", "missing_event"}:
            self.raw_score = 0.0
        elif self.status in {"evaluator_error", "pending"}:
            self.raw_score = None
        elif self.status != "measured":
            raise ValueError(f"Invalid metric status: {self.status}")
        elif self.raw_score is None or not math.isfinite(self.raw_score) or not 0 <= self.raw_score <= 100.000001:
            raise ValueError("Measured metric requires a finite score between 0 and 100")

    def score(self) -> float | None:
        return self.raw_score


@dataclass
class Event:
    name: str
    time_s: float | None = None
    frame_id: int | None = None
    status: str = "fail"
    reason: str = ""
    bracket_s: list[float] = field(default_factory=list)


@dataclass
class Check:
    check_id: str
    verdict: str | None = None
    evidence: list[int] = field(default_factory=list)
    reason: str = ""
    error: str | None = None
    completed_steps: dict[str, list[int]] | None = None


@dataclass
class Rule:
    check_id: str
    question: str
    effect: str  # mechanism or semantic
    metrics: list[str] = field(default_factory=list)
    affects_relative: bool = False
    cause: str = ""
    scope: str = "event"  # event or whole-video capability
    window_s: list[float] | None = None



@dataclass
class Measurement:
    episode_id: str
    status: str = "evaluated"
    metrics: dict[str, Metric] = field(default_factory=dict)
    events: dict[str, Event] = field(default_factory=dict)
    checks: dict[str, Check] = field(default_factory=dict)
    relative_value: float | None = None
    relative_status: str = "fail"
    calibration: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    contract_hash: str = ''

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["metrics"] = {k: Metric(**v) for k, v in d.get("metrics", {}).items()}
        d["events"] = {k: Event(**v) for k, v in d.get("events", {}).items()}
        d["checks"] = {k: Check(**v) for k, v in d.get("checks", {}).items()}
        return cls(**d)
