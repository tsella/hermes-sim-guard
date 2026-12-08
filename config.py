"""Typed configuration for the ``hermes-sim-guard`` plugin."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

try:
    from .constants import (
        AUX_TASK_EVOLVER,
        AUX_TASK_REVIEWER,
        BETA_MIN_MARGIN_OVER_GAMMA,
        DEFAULT_ATTRIBUTION_WINDOW,
        DEFAULT_AUTO_ROLLBACK,
        DEFAULT_BETA_HURT,
        DEFAULT_CHECKLIST_MIN_TOOL_CALLS,
        DEFAULT_DELTA_CONTRAST,
        DEFAULT_DELTA_NOISE,
        DEFAULT_ENABLE_LLM_REVIEW,
        DEFAULT_GAMMA_HELP,
        DEFAULT_H_MAX,
        DEFAULT_H_REP,
        DEFAULT_MODE,
        DEFAULT_MU_MIN,
        DEFAULT_PLAYBOOK_MAX_CHARS,
        DEFAULT_POOL_SIZE,
        DEFAULT_REJECTION_LEDGER_WINDOW,
        DEFAULT_SIM_HISTORY_ENABLED,
        MAX_ATTRIBUTION_WINDOW,
        MAX_BETA_HURT,
        MAX_CHECKLIST_MIN_TOOL_CALLS,
        MAX_DELTA_CONTRAST,
        MAX_DELTA_NOISE,
        MAX_GAMMA_HELP,
        MAX_H_MAX,
        MAX_H_REP,
        MAX_MU_MIN,
        MAX_PLAYBOOK_MAX_CHARS,
        MAX_POOL_SIZE,
        MAX_REJECTION_LEDGER_WINDOW,
        MIN_ATTRIBUTION_WINDOW,
        MIN_BETA_HURT,
        MIN_CHECKLIST_MIN_TOOL_CALLS,
        MIN_DELTA_CONTRAST,
        MIN_DELTA_NOISE,
        MIN_GAMMA_HELP,
        MIN_H_MAX,
        MIN_H_REP,
        MIN_MU_MIN,
        MIN_PLAYBOOK_MAX_CHARS,
        MIN_POOL_SIZE,
        MIN_REJECTION_LEDGER_WINDOW,
    )
except ImportError:
    from constants import (
        AUX_TASK_EVOLVER,
        AUX_TASK_REVIEWER,
        BETA_MIN_MARGIN_OVER_GAMMA,
        DEFAULT_ATTRIBUTION_WINDOW,
        DEFAULT_AUTO_ROLLBACK,
        DEFAULT_BETA_HURT,
        DEFAULT_CHECKLIST_MIN_TOOL_CALLS,
        DEFAULT_DELTA_CONTRAST,
        DEFAULT_DELTA_NOISE,
        DEFAULT_ENABLE_LLM_REVIEW,
        DEFAULT_GAMMA_HELP,
        DEFAULT_H_MAX,
        DEFAULT_H_REP,
        DEFAULT_MODE,
        DEFAULT_MU_MIN,
        DEFAULT_PLAYBOOK_MAX_CHARS,
        DEFAULT_POOL_SIZE,
        DEFAULT_REJECTION_LEDGER_WINDOW,
        DEFAULT_SIM_HISTORY_ENABLED,
        MAX_ATTRIBUTION_WINDOW,
        MAX_BETA_HURT,
        MAX_CHECKLIST_MIN_TOOL_CALLS,
        MAX_DELTA_CONTRAST,
        MAX_DELTA_NOISE,
        MAX_GAMMA_HELP,
        MAX_H_MAX,
        MAX_H_REP,
        MAX_MU_MIN,
        MAX_PLAYBOOK_MAX_CHARS,
        MAX_POOL_SIZE,
        MAX_REJECTION_LEDGER_WINDOW,
        MIN_ATTRIBUTION_WINDOW,
        MIN_BETA_HURT,
        MIN_CHECKLIST_MIN_TOOL_CALLS,
        MIN_DELTA_CONTRAST,
        MIN_DELTA_NOISE,
        MIN_GAMMA_HELP,
        MIN_H_MAX,
        MIN_H_REP,
        MIN_MU_MIN,
        MIN_PLAYBOOK_MAX_CHARS,
        MIN_POOL_SIZE,
        MIN_REJECTION_LEDGER_WINDOW,
    )

__all__ = ["AUX_TASK_EVOLVER", "AUX_TASK_REVIEWER", "ExecutionMode", "SimGuardConfig"]

ExecutionMode = Literal["augment+gate", "override"]


def _as_int(val: Any, default: int, *, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, float) and not math.isfinite(val):
        return default
    try:
        parsed = int(val)
    except (TypeError, ValueError, OverflowError):
        return default
    if parsed < minimum:
        return minimum
    if maximum is not None and parsed > maximum:
        return maximum
    return parsed


def _as_float(val: Any, default: float, *, minimum: float = 0.0, maximum: float | None = None) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        parsed = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(parsed):
        return default
    if parsed < minimum:
        return minimum
    if maximum is not None and parsed > maximum:
        return maximum
    return parsed


def _as_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
    return default


@dataclass(frozen=True)
class SimGuardConfig:
    """Immutable runtime parameters parsed from ``ctx.get_config``."""

    mode: ExecutionMode = DEFAULT_MODE
    pool_size: int = DEFAULT_POOL_SIZE
    beta_hurt: float = DEFAULT_BETA_HURT
    gamma_help: float = DEFAULT_GAMMA_HELP
    delta_noise: float = DEFAULT_DELTA_NOISE
    delta_contrast: float = DEFAULT_DELTA_CONTRAST
    h_max: int = DEFAULT_H_MAX
    h_rep: int = DEFAULT_H_REP
    mu_min: float = DEFAULT_MU_MIN
    playbook_max_chars: int = DEFAULT_PLAYBOOK_MAX_CHARS
    rejection_ledger_window: int = DEFAULT_REJECTION_LEDGER_WINDOW
    attribution_window: int = DEFAULT_ATTRIBUTION_WINDOW
    enable_llm_review: bool = DEFAULT_ENABLE_LLM_REVIEW
    auto_rollback: bool = DEFAULT_AUTO_ROLLBACK
    sim_history_enabled: bool = DEFAULT_SIM_HISTORY_ENABLED
    checklist_min_tool_calls: int = DEFAULT_CHECKLIST_MIN_TOOL_CALLS

    @classmethod
    def from_ctx(cls, ctx: Any) -> SimGuardConfig:
        raw_mode = str(ctx.get_config("mode", DEFAULT_MODE) or DEFAULT_MODE).strip().lower()
        mode: ExecutionMode = "override" if raw_mode == "override" else "augment+gate"
        gamma = _as_float(
            ctx.get_config("gamma_help", DEFAULT_GAMMA_HELP),
            DEFAULT_GAMMA_HELP,
            minimum=MIN_GAMMA_HELP,
            maximum=MAX_GAMMA_HELP,
        )
        beta = _as_float(
            ctx.get_config("beta_hurt", DEFAULT_BETA_HURT),
            DEFAULT_BETA_HURT,
            minimum=MIN_BETA_HURT,
            maximum=MAX_BETA_HURT,
        )
        if beta <= gamma:
            beta = min(MAX_BETA_HURT, gamma + BETA_MIN_MARGIN_OVER_GAMMA)
        return cls(
            mode=mode,
            pool_size=_as_int(
                ctx.get_config("pool_size", DEFAULT_POOL_SIZE),
                DEFAULT_POOL_SIZE,
                minimum=MIN_POOL_SIZE,
                maximum=MAX_POOL_SIZE,
            ),
            beta_hurt=beta,
            gamma_help=gamma,
            delta_noise=_as_float(
                ctx.get_config("delta_noise", DEFAULT_DELTA_NOISE),
                DEFAULT_DELTA_NOISE,
                minimum=MIN_DELTA_NOISE,
                maximum=MAX_DELTA_NOISE,
            ),
            delta_contrast=_as_float(
                ctx.get_config("delta_contrast", DEFAULT_DELTA_CONTRAST),
                DEFAULT_DELTA_CONTRAST,
                minimum=MIN_DELTA_CONTRAST,
                maximum=MAX_DELTA_CONTRAST,
            ),
            h_max=_as_int(
                ctx.get_config("h_max", DEFAULT_H_MAX),
                DEFAULT_H_MAX,
                minimum=MIN_H_MAX,
                maximum=MAX_H_MAX,
            ),
            h_rep=_as_int(
                ctx.get_config("h_rep", DEFAULT_H_REP),
                DEFAULT_H_REP,
                minimum=MIN_H_REP,
                maximum=MAX_H_REP,
            ),
            mu_min=_as_float(
                ctx.get_config("mu_min", DEFAULT_MU_MIN),
                DEFAULT_MU_MIN,
                minimum=MIN_MU_MIN,
                maximum=MAX_MU_MIN,
            ),
            playbook_max_chars=_as_int(
                ctx.get_config("playbook_max_chars", DEFAULT_PLAYBOOK_MAX_CHARS),
                DEFAULT_PLAYBOOK_MAX_CHARS,
                minimum=MIN_PLAYBOOK_MAX_CHARS,
                maximum=MAX_PLAYBOOK_MAX_CHARS,
            ),
            rejection_ledger_window=_as_int(
                ctx.get_config("rejection_ledger_window", DEFAULT_REJECTION_LEDGER_WINDOW),
                DEFAULT_REJECTION_LEDGER_WINDOW,
                minimum=MIN_REJECTION_LEDGER_WINDOW,
                maximum=MAX_REJECTION_LEDGER_WINDOW,
            ),
            attribution_window=_as_int(
                ctx.get_config("attribution_window", DEFAULT_ATTRIBUTION_WINDOW),
                DEFAULT_ATTRIBUTION_WINDOW,
                minimum=MIN_ATTRIBUTION_WINDOW,
                maximum=MAX_ATTRIBUTION_WINDOW,
            ),
            enable_llm_review=_as_bool(
                ctx.get_config("enable_llm_review", DEFAULT_ENABLE_LLM_REVIEW),
                DEFAULT_ENABLE_LLM_REVIEW,
            ),
            auto_rollback=_as_bool(
                ctx.get_config("auto_rollback", DEFAULT_AUTO_ROLLBACK),
                DEFAULT_AUTO_ROLLBACK,
            ),
            sim_history_enabled=_as_bool(
                ctx.get_config("sim_history_enabled", DEFAULT_SIM_HISTORY_ENABLED),
                DEFAULT_SIM_HISTORY_ENABLED,
            ),
            checklist_min_tool_calls=_as_int(
                ctx.get_config("checklist_min_tool_calls", DEFAULT_CHECKLIST_MIN_TOOL_CALLS),
                DEFAULT_CHECKLIST_MIN_TOOL_CALLS,
                minimum=MIN_CHECKLIST_MIN_TOOL_CALLS,
                maximum=MAX_CHECKLIST_MIN_TOOL_CALLS,
            ),
        )
