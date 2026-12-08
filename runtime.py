"""Stateful runtime coordinator wiring SIM + GUARD + Telemetry onto Hermes lifecycle hooks.

Profile-safe: every disk path and in-memory key is scoped dynamically by ``ctx.state.data_dir``
on each call, never cached at ``register()`` time, so multiplexed multi-profile gateways stay
isolated. Uses only Hermes's public plugin surfaces (zero private core imports).
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

try:
    from .config import SimGuardConfig
    from .constants import (
        CONFIG_CACHE_TTL_SECONDS,
        INFLIGHT_TTL_SECONDS,
        MAX_INFLIGHT_TURNS,
        MAX_OVERRIDE_SKILLS_PER_PASS,
        MAX_PENDING_SNAPSHOTS,
        MAX_SNAPSHOT_SKILLS,
        MAX_SNAPSHOT_TOTAL_BYTES,
        MAX_TOOL_TRACE_ITEMS,
        REJECTION_LEDGER_FILENAME,
        SIM_MEMORY_FILENAME,
        STRATEGY_POOL_FILENAME,
        TELEMETRY_FILENAME,
    )
    from .guard_checklist import ChecklistCriterion, grade_turn, summarize_tool_event
    from .guard_propose_gate import (
        RejectionLedger,
        StrategyPoolStore,
        check_soft_hurt_gate,
        critic_score_candidates,
        evaluate_candidate_metrics,
        rollback_skill_content,
        run_override_evolution_round,
    )
    from .guard_regret import build_regret_bundle
    from .sim_memory import SimMemoryStore
    from .storage import redact_text
    from .telemetry import TelemetryStore
except ImportError:
    from config import SimGuardConfig
    from constants import (
        CONFIG_CACHE_TTL_SECONDS,
        INFLIGHT_TTL_SECONDS,
        MAX_INFLIGHT_TURNS,
        MAX_OVERRIDE_SKILLS_PER_PASS,
        MAX_PENDING_SNAPSHOTS,
        MAX_SNAPSHOT_SKILLS,
        MAX_SNAPSHOT_TOTAL_BYTES,
        MAX_TOOL_TRACE_ITEMS,
        REJECTION_LEDGER_FILENAME,
        SIM_MEMORY_FILENAME,
        STRATEGY_POOL_FILENAME,
        TELEMETRY_FILENAME,
    )
    from guard_checklist import ChecklistCriterion, grade_turn, summarize_tool_event
    from guard_propose_gate import (
        RejectionLedger,
        StrategyPoolStore,
        check_soft_hurt_gate,
        critic_score_candidates,
        evaluate_candidate_metrics,
        rollback_skill_content,
        run_override_evolution_round,
    )
    from guard_regret import build_regret_bundle
    from sim_memory import SimMemoryStore
    from storage import redact_text
    from telemetry import TelemetryStore

logger = logging.getLogger("hermes_sim_guard")

_FRONTMATTER_NAME_RE = re.compile(r"(?m)^name\s*:\s*['\"]?([^'\"\n#]+)['\"]?\s*$")


@dataclass
class _TurnAccumulator:
    """Ephemeral per-profile/per-turn accumulator for the turn currently in flight."""

    created_at: float = field(default_factory=time.monotonic)
    user_message: str = ""
    model: str = ""
    platform: str = ""
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    skills_loaded: list[str] = field(default_factory=list)
    pre_checklist: list[ChecklistCriterion] = field(default_factory=list)
    input_tokens: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    api_calls: int = 0


@dataclass
class _ReviewSnapshot:
    created_at: float
    skills: dict[str, str]


def _extract_frontmatter_name(content: str) -> Optional[str]:
    if not content.startswith("---"):
        return None
    end = content.find("\n---", 3)
    if end == -1:
        return None
    match = _FRONTMATTER_NAME_RE.search(content[3:end])
    return match.group(1).strip() if match else None


def _read_skill_text(skill_name: str) -> Optional[str]:
    """Read a local skill's SKILL.md via Hermes's documented public ``tools.skills_tool`` API."""
    try:
        from tools.skills_tool import locate_skill, skill_search_dirs

        roots, _active_dir = skill_search_dirs()
        err, _skill_dir, skill_md = locate_skill(skill_name, None, roots)
        if err or skill_md is None:
            return None
        path = Path(skill_md)
        return path.read_text(encoding="utf-8") if path.is_file() else None
    except Exception:
        return None


def _snapshot_local_skills(skills_loaded: list[str]) -> dict[str, str]:
    """Snapshot loaded skills plus bounded user-writable skills using only public ``tools.skills_tool`` APIs.

    Indexes each skill under normalized keys (load name, directory basename, and frontmatter name)
    so lookups in ``post_background_review`` match regardless of naming form.
    """
    snapshots: dict[str, str] = {}
    total_bytes = 0
    captured_count = 0

    def _record(keys: list[str], text: str) -> bool:
        nonlocal total_bytes, captured_count
        encoded_len = len(text.encode("utf-8", errors="replace"))
        if captured_count >= MAX_SNAPSHOT_SKILLS or total_bytes + encoded_len > MAX_SNAPSHOT_TOTAL_BYTES:
            return False
        captured_count += 1
        total_bytes += encoded_len
        fm_name = _extract_frontmatter_name(text)
        all_keys = list(keys)
        if fm_name:
            all_keys.append(fm_name)
        for k in all_keys:
            clean = str(k or "").strip()
            if clean:
                snapshots[clean] = text
                if "/" in clean:
                    snapshots.setdefault(clean.rsplit("/", 1)[-1], text)
        return True

    # 1. Always prioritize skills loaded during the live session.
    for name in skills_loaded:
        text = _read_skill_text(name)
        if text is not None and not _record([name], text):
            return snapshots

    # 2. Also snapshot local skills under active_skills_dir so edits to non-loaded skills can be gated.
    try:
        from tools.skills_tool import skill_search_dirs

        _roots, active_dir = skill_search_dirs()
        active_root = Path(active_dir).resolve()
        if active_root.is_dir():
            for md_path in sorted(active_root.rglob("SKILL.md")):
                if captured_count >= MAX_SNAPSHOT_SKILLS or total_bytes >= MAX_SNAPSHOT_TOTAL_BYTES:
                    break
                if md_path.is_symlink():
                    continue
                try:
                    resolved = md_path.resolve()
                    if not resolved.is_relative_to(active_root) or not resolved.is_file():
                        continue
                    rel_dir = resolved.parent.relative_to(active_root).as_posix()
                    text = resolved.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                if rel_dir in snapshots or resolved.parent.name in snapshots:
                    continue
                if not _record([rel_dir, resolved.parent.name], text):
                    break
    except Exception:
        pass
    return snapshots


def _extract_user_text(user_message: Any) -> str:
    """Extract plain text from string or multimodal ``list[dict]`` user messages (skipping base64 images)."""
    if user_message is None:
        return ""
    if isinstance(user_message, str):
        return user_message
    if isinstance(user_message, list):
        parts: list[str] = []
        for block in user_message:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = str(block.get("type") or "").strip().lower()
                if btype in {"text", "input_text", ""}:
                    txt = block.get("text")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt)
        return "\n".join(parts)
    return str(user_message)


def _classify_skill_tool_calls(tool_calls: Optional[list[Any]]) -> dict[str, set[str]]:
    """Map skill name -> set of ``skill_manage`` mutation categories from ``post_background_review``.

    Supports both Hermes's live flat schema (``{"tool": "skill_manage", "action": ..., "name": ..., "success": True}``)
    and legacy nested ``{"name": "skill_manage", "args": {...}}`` records. Failed tool calls are ignored.
    """
    by_skill: dict[str, set[str]] = {}
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        if tc.get("success") is False:
            continue
        if str(tc.get("tool") or "").strip() == "skill_manage":
            sname = str(tc.get("name") or "").strip()
            action = str(tc.get("action") or "").strip().lower()
            file_path = tc.get("file_path")
        else:
            tname = str(tc.get("name") or tc.get("tool_name") or "").strip()
            if tname != "skill_manage":
                continue
            args = tc.get("args") or tc.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if not isinstance(args, dict):
                continue
            sname = str(args.get("name") or "").strip()
            action = str(args.get("action") or "").strip().lower()
            file_path = args.get("file_path")

        if not sname or not action:
            continue
        if (action == "patch" and file_path) or action in {"write_file", "remove_file"}:
            kind = "supporting_file"
        elif action == "create":
            kind = "create"
        elif action in {"edit", "patch"}:
            kind = "skill_md_edit"
        else:
            kind = action
        by_skill.setdefault(sname, set()).add(kind)
    return by_skill


class SimGuardRuntime:
    """Coordinates SIM memory, GUARD regret/propose/gate, and Pre/Post telemetry."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._lock = threading.Lock()
        self._turns: dict[tuple[str, str], _TurnAccumulator] = {}
        self._pending_review_snapshots: dict[tuple[str, str], _ReviewSnapshot] = {}
        self._internal_edits: dict[tuple[str, str], int] = {}
        self._cfg_cache: dict[str, tuple[float, SimGuardConfig]] = {}

    def _data_dir(self) -> Path:
        return Path(self.ctx.state.data_dir)

    def _cfg(self, data_dir: Optional[Path] = None) -> SimGuardConfig:
        scope = str(data_dir if data_dir is not None else self._data_dir())
        now = time.monotonic()
        with self._lock:
            cached = self._cfg_cache.get(scope)
            if cached is not None and (now - cached[0]) < CONFIG_CACHE_TTL_SECONDS:
                return cached[1]
        cfg = SimGuardConfig.from_ctx(self.ctx)
        with self._lock:
            if len(self._cfg_cache) > 64 and scope not in self._cfg_cache:
                self._cfg_cache.clear()
            self._cfg_cache[scope] = (now, cfg)
        return cfg

    def _stores(self, data_dir: Optional[Path] = None) -> tuple[SimMemoryStore, TelemetryStore, RejectionLedger, StrategyPoolStore]:
        resolved = data_dir if data_dir is not None else self._data_dir()
        return (
            SimMemoryStore(resolved / SIM_MEMORY_FILENAME),
            TelemetryStore(resolved / TELEMETRY_FILENAME),
            RejectionLedger(resolved / REJECTION_LEDGER_FILENAME),
            StrategyPoolStore(resolved / STRATEGY_POOL_FILENAME),
        )

    def _turn_key(
        self,
        data_dir: Path,
        session_id: Optional[str] = None,
        task_id: Optional[str] = None,
        turn_id: Optional[str] = None,
    ) -> tuple[str, str]:
        ident = str(turn_id or session_id or task_id or "default")
        return (str(data_dir), ident)

    def _review_key(self, data_dir: Path, session_id: Optional[str] = None) -> tuple[str, str]:
        return (str(data_dir), str(session_id or "default"))

    def _is_isolated_fork_or_child(self) -> bool:
        """Return True inside detached forks (background_review, /btw) or delegated children."""
        fork_fn = getattr(self.ctx, "fork_origin", None)
        if callable(fork_fn):
            try:
                if fork_fn():
                    return True
            except Exception:
                pass
        child_fn = getattr(self.ctx, "in_delegated_child", None)
        if callable(child_fn):
            try:
                if child_fn():
                    return True
            except Exception:
                pass
        return False

    def _evict_stale_unlocked(self, now: float) -> None:
        """Bound in-memory maps by TTL and max capacity (caller MUST hold ``self._lock``)."""
        cutoff = now - INFLIGHT_TTL_SECONDS
        stale_turns = [k for k, v in self._turns.items() if v.created_at < cutoff]
        for k in stale_turns:
            self._turns.pop(k, None)
        if len(self._turns) > MAX_INFLIGHT_TURNS:
            oldest = sorted(self._turns.items(), key=lambda kv: kv[1].created_at)
            for k, _ in oldest[: len(self._turns) - MAX_INFLIGHT_TURNS]:
                self._turns.pop(k, None)

        stale_snaps = [k for k, v in self._pending_review_snapshots.items() if v.created_at < cutoff]
        for k in stale_snaps:
            self._pending_review_snapshots.pop(k, None)
        if len(self._pending_review_snapshots) > MAX_PENDING_SNAPSHOTS:
            oldest_s = sorted(self._pending_review_snapshots.items(), key=lambda kv: kv[1].created_at)
            for k, _ in oldest_s[: len(self._pending_review_snapshots) - MAX_PENDING_SNAPSHOTS]:
                self._pending_review_snapshots.pop(k, None)

    def _get_or_create_turn(self, key: tuple[str, str]) -> _TurnAccumulator:
        now = time.monotonic()
        with self._lock:
            self._evict_stale_unlocked(now)
            acc = self._turns.get(key)
            if acc is None:
                acc = _TurnAccumulator(created_at=now)
                self._turns[key] = acc
            return acc

    @contextlib.contextmanager
    def _suppress_internal_lifecycle(self, data_dir: Path, skill_name: str) -> Iterator[None]:
        """Tag plugin-initiated ``skill_manage`` edits/rollbacks so ``on_skill_lifecycle`` doesn't self-pollute."""
        key = (str(data_dir), skill_name)
        with self._lock:
            self._internal_edits[key] = self._internal_edits.get(key, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                remaining = self._internal_edits.get(key, 1) - 1
                if remaining <= 0:
                    self._internal_edits.pop(key, None)
                else:
                    self._internal_edits[key] = remaining

    def _is_internal_edit(self, data_dir: Path, skill_name: str) -> bool:
        key = (str(data_dir), skill_name)
        with self._lock:
            return self._internal_edits.get(key, 0) > 0

    # --- Turn lifecycle hooks (narrow signatures avoid serializing unused heavy payloads over host IPC) ---

    def on_pre_llm_call(
        self,
        *,
        session_id: str = "",
        task_id: str = "",
        turn_id: str = "",
        user_message: Any = "",
        model: str = "",
        platform: str = "",
    ) -> None:
        if self._is_isolated_fork_or_child():
            return
        data_dir = self._data_dir()
        key = self._turn_key(data_dir, session_id, task_id, turn_id)
        now = time.monotonic()
        with self._lock:
            self._evict_stale_unlocked(now)
            self._turns[key] = _TurnAccumulator(
                created_at=now,
                user_message=_extract_user_text(user_message),
                model=str(model or ""),
                platform=str(platform or ""),
            )

    def on_post_tool_call(
        self,
        *,
        tool_name: str = "",
        args: Optional[dict[str, Any]] = None,
        result: str = "",
        status: Optional[str] = None,
        task_id: str = "",
        session_id: str = "",
        turn_id: str = "",
        duration_ms: int = 0,
    ) -> None:
        if self._is_isolated_fork_or_child():
            return
        data_dir = self._data_dir()
        key = self._turn_key(data_dir, session_id, task_id, turn_id)
        acc = self._get_or_create_turn(key)
        event = summarize_tool_event(tool_name, result, duration_ms, status=status, ctx=self.ctx)
        with self._lock:
            if len(acc.tool_trace) < MAX_TOOL_TRACE_ITEMS:
                acc.tool_trace.append(event)
            if tool_name == "skill_view" and not event["error"] and isinstance(args, dict):
                sname = str(args.get("name") or "").strip()
                if sname and sname not in acc.skills_loaded:
                    acc.skills_loaded.append(sname)

    def on_post_api_request(
        self,
        *,
        session_id: str = "",
        task_id: str = "",
        turn_id: str = "",
        usage: Optional[dict[str, Any]] = None,
        model: str = "",
    ) -> None:
        if self._is_isolated_fork_or_child():
            return
        data_dir = self._data_dir()
        key = self._turn_key(data_dir, session_id, task_id, turn_id)
        acc = self._get_or_create_turn(key)
        u = usage if isinstance(usage, dict) else {}
        with self._lock:
            acc.api_calls += 1
            uncached_in = int(u.get("input_tokens") or 0)
            cache_read = int(u.get("cache_read_tokens") or u.get("cache_read_input_tokens") or 0)
            cache_write = int(u.get("cache_write_tokens") or u.get("cache_creation_input_tokens") or 0)
            raw_prompt = int(u.get("prompt_tokens") or 0)
            # Hermes's turn_usage.py reports input_tokens as NON-cached prompt tokens while
            # prompt_tokens carries the full prompt (uncached + cache_read + cache_write).
            full_prompt = max(raw_prompt, uncached_in + cache_read + cache_write)
            acc.input_tokens += uncached_in
            acc.prompt_tokens += full_prompt
            acc.output_tokens += int(u.get("output_tokens") or u.get("completion_tokens") or 0)
            acc.cache_read_tokens += cache_read
            acc.cache_write_tokens += cache_write
            if model and not acc.model:
                acc.model = str(model)

    def on_post_llm_call(
        self,
        *,
        session_id: str = "",
        task_id: str = "",
        turn_id: str = "",
        user_message: Any = "",
        assistant_response: str = "",
        model: str = "",
        platform: str = "",
    ) -> None:
        if self._is_isolated_fork_or_child():
            return
        data_dir = self._data_dir()
        cfg = self._cfg(data_dir)
        key = self._turn_key(data_dir, session_id, task_id, turn_id)
        with self._lock:
            acc = self._turns.pop(key, None) or _TurnAccumulator()

        eff_user = acc.user_message or _extract_user_text(user_message)
        eff_model = str(model or acc.model or "")
        eff_platform = str(platform or acc.platform or "cli")
        tool_count = len(acc.tool_trace)
        skills_loaded = list(acc.skills_loaded)

        # Gate LLM checklist + Layer-2 self-review to non-trivial turns (tool calls or loaded skills).
        eligible_for_llm = (
            cfg.enable_llm_review
            and (tool_count >= cfg.checklist_min_tool_calls or bool(skills_loaded))
        )
        grade = grade_turn(
            user_message=eff_user,
            assistant_response=str(assistant_response or ""),
            tool_trace=acc.tool_trace,
            skills_loaded=skills_loaded,
            pre_checklist=acc.pre_checklist or None,
            failed=False,
            interrupted=False,
            llm=getattr(self.ctx, "llm", None) if eligible_for_llm else None,
            enable_llm=eligible_for_llm,
            ctx=self.ctx,
        )

        sim_store, telemetry, _, _ = self._stores(data_dir)
        w = cfg.attribution_window
        recent_turns = telemetry.read_events(event_type="turn_graded", limit=w * 2)
        all_turns = recent_turns + [grade.to_dict()]
        if len(all_turns) >= w * 2:
            prev_window = all_turns[-2 * w : -w]
            curr_window = all_turns[-w:]
        elif len(all_turns) >= 2:
            mid = len(all_turns) // 2
            prev_window = all_turns[:mid]
            curr_window = all_turns[mid:]
        else:
            prev_window = []
            curr_window = all_turns

        bundle = build_regret_bundle(
            current_turns=curr_window,
            previous_turns=prev_window,
            delta_con=cfg.delta_contrast,
        )

        prompt_total = max(acc.prompt_tokens, acc.input_tokens + acc.cache_read_tokens + acc.cache_write_tokens)
        total_tokens = prompt_total + acc.output_tokens
        cache_ratio = min(1.0, acc.cache_read_tokens / prompt_total) if prompt_total > 0 else None
        telemetry.append(
            "turn_graded",
            {
                "session_id": str(session_id or ""),
                "model": eff_model,
                "platform": eff_platform,
                "skills_loaded": skills_loaded,
                "tool_iterations": tool_count,
                "api_calls": acc.api_calls,
                "total_tokens": total_tokens if total_tokens > 0 else None,
                "prompt_tokens": prompt_total,
                "input_tokens": acc.input_tokens,
                "output_tokens": acc.output_tokens,
                "cache_read_tokens": acc.cache_read_tokens,
                "cache_write_tokens": acc.cache_write_tokens,
                "cache_read_ratio": round(cache_ratio, 4) if cache_ratio is not None else None,
                "mean_delta_hurt": round(bundle.mean_delta_hurt, 4),
                "mean_delta_gap": round(bundle.mean_delta_gap, 4),
                **grade.to_dict(),
            },
        )
        # Backfill SIM predicted outcomes from this live turn's checklist verdicts.
        sim_store.backfill_outcomes(
            skills_loaded=skills_loaded,
            passed_criteria=grade.passed_ids,
            failed_criteria=grade.failed_ids,
            model=eff_model,
            domain=eff_platform,
        )

    def on_session_end(
        self,
        *,
        session_id: str = "",
        task_id: str = "",
        turn_id: str = "",
        failed: bool = False,
        interrupted: bool = False,
        model: str = "",
        platform: str = "",
    ) -> None:
        if self._is_isolated_fork_or_child():
            return
        data_dir = self._data_dir()
        key = self._turn_key(data_dir, session_id, task_id, turn_id)
        with self._lock:
            acc = self._turns.pop(key, None)
        if acc is None or (not failed and not interrupted):
            return
        _, telemetry, _, _ = self._stores(data_dir)
        grade = grade_turn(
            user_message=acc.user_message,
            assistant_response="",
            tool_trace=acc.tool_trace,
            skills_loaded=acc.skills_loaded,
            failed=bool(failed),
            interrupted=bool(interrupted),
            llm=None,
            enable_llm=False,
            ctx=self.ctx,
        )
        prompt_total = max(acc.prompt_tokens, acc.input_tokens + acc.cache_read_tokens + acc.cache_write_tokens)
        total_tokens = prompt_total + acc.output_tokens
        cache_ratio = min(1.0, acc.cache_read_tokens / prompt_total) if prompt_total > 0 else None
        telemetry.append(
            "turn_graded",
            {
                "session_id": str(session_id or ""),
                "model": str(model or acc.model or ""),
                "platform": str(platform or acc.platform or "cli"),
                "skills_loaded": list(acc.skills_loaded),
                "tool_iterations": len(acc.tool_trace),
                "api_calls": acc.api_calls,
                "total_tokens": total_tokens if total_tokens > 0 else None,
                "prompt_tokens": prompt_total,
                "input_tokens": acc.input_tokens,
                "output_tokens": acc.output_tokens,
                "cache_read_tokens": acc.cache_read_tokens,
                "cache_write_tokens": acc.cache_write_tokens,
                "cache_read_ratio": round(cache_ratio, 4) if cache_ratio is not None else None,
                "failed": bool(failed),
                "interrupted": bool(interrupted),
                **grade.to_dict(),
            },
        )

    def on_skill_lifecycle(
        self,
        *,
        action: str = "",
        skill_name: str = "",
        provenance: str = "",
        use_count: Optional[int] = None,
        reused: Optional[bool] = None,
        reuse_after_patch: Optional[bool] = None,
        session_id: str = "",
    ) -> None:
        data_dir = self._data_dir()
        internal_edit = self._is_internal_edit(data_dir, skill_name) and action in {"edit", "edited", "patch", "patched"}
        _, telemetry, _, _ = self._stores(data_dir)
        telemetry.append(
            "skill_lifecycle",
            {
                "action": action,
                "skill_name": skill_name,
                "provenance": provenance,
                "use_count": use_count,
                "reused": reused,
                "reuse_after_patch": reuse_after_patch,
                "internal_rollback": internal_edit,
                "session_id": session_id,
            },
        )

    # --- Background review lifecycle hooks (SIM + GUARD) ----------------------

    def _compose_sim_guard_prompt_context(
        self,
        *,
        data_dir: Path,
        cfg: SimGuardConfig,
        model: str,
        provider: str,
        domain: str,
        skills_hint: Optional[list[str]] = None,
    ) -> tuple[str, str, list[dict[str, Any]]]:
        sim_store, telemetry, rejection_ledger, _ = self._stores(data_dir)
        turns = telemetry.read_events(event_type="turn_graded", limit=cfg.attribution_window * 2)
        if skills_hint:
            hint_set = set(skills_hint)
            scoped = [t for t in turns if set(t.get("skills_loaded") or []) & hint_set]
            if scoped:
                turns = scoped
        mid = max(1, len(turns) // 2) if len(turns) >= 2 else 0
        prev_turns = turns[:mid] if mid else []
        curr_turns = turns[mid:] if mid else turns

        bundle = build_regret_bundle(
            current_turns=curr_turns,
            previous_turns=prev_turns,
            delta_con=cfg.delta_contrast,
        )
        rejections = rejection_ledger.read_recent(limit=cfg.rejection_ledger_window)
        sim_block = (
            sim_store.render_for_prompt(
                current_model=model,
                current_provider=provider,
                current_domain=domain,
            )
            if cfg.sim_history_enabled
            else ""
        )
        regret_block = bundle.to_prompt_block(
            rejection_entries=rejections,
            playbook_max_chars=cfg.playbook_max_chars,
        )
        return sim_block, regret_block, curr_turns

    def on_pre_background_review(
        self,
        *,
        session_id: str = "",
        review_memory: bool = False,
        review_skills: bool = False,
        model: str = "",
        provider: str = "",
        skills_loaded: Optional[list[str]] = None,
    ) -> Optional[dict[str, Any]]:
        if not review_skills:
            return None

        data_dir = self._data_dir()
        cfg = self._cfg(data_dir)
        loaded = list(skills_loaded or [])
        sim_block, regret_block, recent_turns = self._compose_sim_guard_prompt_context(
            data_dir=data_dir, cfg=cfg, model=model, provider=provider, domain="background_review", skills_hint=loaded,
        )

        # Override mode: skip Hermes's built-in single-pass skill fork when memory review isn't
        # co-requested and run GUARD's full M>=2 ContrastEvolve + Soft-HURT pipeline instead.
        if cfg.mode == "override" and not review_memory and loaded:
            self._run_override_skill_pass(
                data_dir=data_dir,
                session_id=session_id,
                skills=loaded,
                model=model,
                provider=provider,
                sim_block=sim_block,
                regret_block=regret_block,
                episodes=recent_turns,
                cfg=cfg,
            )
            return {"action": "skip", "reason": "hermes-sim-guard override mode"}

        # Snapshot pre-edit skills ONLY for the augment+gate path that will run post_background_review.
        snapshots = _snapshot_local_skills(loaded)
        if snapshots:
            now = time.monotonic()
            rkey = self._review_key(data_dir, session_id)
            with self._lock:
                self._evict_stale_unlocked(now)
                self._pending_review_snapshots[rkey] = _ReviewSnapshot(created_at=now, skills=snapshots)

        sections = [s for s in (sim_block, regret_block) if s]
        sections.append(
            "SIM+GUARD output contract: whenever you patch or create a skill, wrap new narrow fixes "
            "in explicit [iff <precondition>] triggers, keep pinned Mastered invariants intact, and "
            "state the root cause and predicted criteria fixed in your final summary."
        )
        return {"append_prompt": "\n\n".join(sections)}

    def _run_override_skill_pass(
        self,
        *,
        session_id: str,
        skills: list[str],
        model: str,
        provider: str,
        sim_block: str,
        regret_block: str,
        episodes: list[dict[str, Any]],
        cfg: SimGuardConfig,
        data_dir: Optional[Path] = None,
    ) -> None:
        resolved_dir = data_dir if data_dir is not None else self._data_dir()
        sim_store, telemetry, rejection_ledger, strategy_pool = self._stores(resolved_dir)
        llm = getattr(self.ctx, "llm", None)

        for skill_name in skills[:MAX_OVERRIDE_SKILLS_PER_PASS]:
            incumbent = _read_skill_text(skill_name)
            if incumbent is None:
                continue
            next_round = int(sim_store.load().get("round", 0)) + 1
            outcome = run_override_evolution_round(
                llm=llm,
                skill_name=skill_name,
                incumbent_content=incumbent,
                regret_prompt_block=regret_block,
                sim_prompt_block=sim_block,
                episodes=episodes,
                strategy_pool=strategy_pool,
                rejection_ledger=rejection_ledger,
                cfg=cfg,
                round_num=next_round,
                ctx=self.ctx,
            )
            gate = outcome.get("gate")
            winner = outcome.get("winner")
            if gate is None or winner is None:
                continue

            # Apply FIRST so SIM/telemetry record the true disk outcome (never phantom promotions).
            effective_promoted = gate.promoted
            effective_reason = gate.reason
            final_content = str(outcome.get("final_content") or "")
            if gate.promoted and final_content:
                applied, apply_reason = self._apply_skill_edit(resolved_dir, skill_name, final_content)
                if not applied:
                    effective_promoted = False
                    effective_reason = apply_reason
                    logger.warning("sim_guard_override_apply_failed reason=%s", apply_reason)

            recorded = sim_store.record_attempt(
                root_cause=winner.root_cause,
                problem_id=winner.problem_id or None,
                what=outcome.get("final_what") or winner.what,
                skills=[skill_name],
                predicted=list(winner.predicted),
                accepted=effective_promoted,
                sample="override",
                domain="background_review",
                model=model,
                provider=provider,
                ctx=self.ctx,
            )
            telemetry.append(
                "gate_decision",
                {
                    "session_id": session_id,
                    "mode": "override",
                    "sim_history_enabled": cfg.sim_history_enabled,
                    "skill": skill_name,
                    "round": recorded["round"],
                    "promoted": effective_promoted,
                    "repaired": gate.repaired if effective_promoted else False,
                    "rolled_back": False,
                    "reason": effective_reason,
                    "net_gain": gate.net_gain,
                    "hurt_penalty": gate.hurt_penalty,
                    "helped_count": gate.helped_count,
                    "hurt_count": gate.hurt_count,
                },
            )
            if effective_promoted and final_content:
                telemetry.append(
                    "skill_edit_epoch",
                    {
                        "session_id": session_id,
                        "mode": "override",
                        "sim_history_enabled": cfg.sim_history_enabled,
                        "round": recorded["round"],
                        "problem_id": recorded["problem_id"],
                        "skills": [skill_name],
                        "skill_chars": len(final_content),
                        "model": model,
                        "provider": provider,
                    },
                )

    def _apply_skill_edit(self, data_dir: Path, skill_name: str, new_content: str) -> tuple[bool, str]:
        """Apply a gated skill rewrite via Hermes's public ``skill_manage`` tool."""
        try:
            with self._suppress_internal_lifecycle(data_dir, skill_name):
                raw = self.ctx.dispatch_tool(
                    "skill_manage",
                    {"action": "edit", "name": skill_name, "content": new_content},
                )
            data = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(data, dict):
                return False, "invalid_skill_manage_response"
            if data.get("staged"):
                return False, "edit_staged_for_approval"
            if data.get("success") is True:
                return True, "applied"
            return False, "skill_manage_rejected"
        except Exception as exc:
            logger.debug("sim_guard_apply_edit_failed err=%s", type(exc).__name__)
            return False, f"apply_error:{type(exc).__name__}"

    def on_post_background_review(
        self,
        *,
        session_id: str = "",
        review_skills: bool = False,
        outcome: str = "ok",
        skills_touched: Optional[list[str]] = None,
        actions: Optional[list[str]] = None,
        tool_calls: Optional[list[Any]] = None,
        model: str = "",
        provider: str = "",
    ) -> None:
        data_dir = self._data_dir()
        rkey = self._review_key(data_dir, session_id)
        with self._lock:
            snap_entry = self._pending_review_snapshots.pop(rkey, None)
        snapshots = snap_entry.skills if snap_entry is not None else {}
        if not review_skills or outcome != "ok" or not skills_touched:
            return

        cfg = self._cfg(data_dir)
        sim_store, telemetry, rejection_ledger, _ = self._stores(data_dir)
        recent_turns = telemetry.read_events(event_type="turn_graded", limit=cfg.attribution_window)
        llm = getattr(self.ctx, "llm", None)
        call_kinds = _classify_skill_tool_calls(tool_calls)

        for skill_name in skills_touched:
            kinds = call_kinds.get(skill_name, set())
            # Skip SKILL.md Soft-HURT gating for supporting-file-only ops where SKILL.md wasn't touched.
            if kinds and kinds == {"supporting_file"}:
                continue

            after_text = _read_skill_text(skill_name)
            if after_text is None:
                continue
            before_text = snapshots.get(skill_name)
            if before_text is None and "/" in skill_name:
                before_text = snapshots.get(skill_name.rsplit("/", 1)[-1])

            # If an existing skill's SKILL.md did not change, do not fabricate a regression/rollback.
            if before_text is not None and before_text.strip() == after_text.strip():
                continue

            is_new_skill = before_text is None or ("create" in kinds and "skill_md_edit" not in kinds)
            episodes = [t for t in recent_turns if skill_name in (t.get("skills_loaded") or [])] or recent_turns[-6:]
            inc_scores, cand_lists = critic_score_candidates(
                llm=llm,
                skill_name=skill_name,
                incumbent_content=before_text or "",
                candidate_contents=[after_text],
                episodes=episodes,
                cfg=cfg,
                ctx=self.ctx,
            )
            metrics = evaluate_candidate_metrics(
                incumbent_scores=inc_scores,
                candidate_scores=cand_lists[0],
                delta_noise=cfg.delta_noise,
                beta_hurt=cfg.beta_hurt,
                gamma_help=cfg.gamma_help,
            )
            gate = check_soft_hurt_gate(
                net_gain=metrics["net_gain"],
                hurt_penalty=metrics["hurt_penalty"],
                helped_count=len(metrics["helped"]),
                hurt_count=len(metrics["hurt"]),
                h_max=cfg.h_max,
                mu_min=cfg.mu_min,
                is_repair=False,
            )

            rolled_back = False
            if not gate.promoted and cfg.auto_rollback and not is_new_skill and before_text is not None:
                with self._suppress_internal_lifecycle(data_dir, skill_name):
                    ok_rb, rb_reason = rollback_skill_content(self.ctx, skill_name, before_text)
                rolled_back = bool(ok_rb)
                if not ok_rb:
                    logger.warning("sim_guard_rollback_failed reason=%s", rb_reason)

            what = redact_text("; ".join(actions or []) or f"background review update to {skill_name}", ctx=self.ctx)
            recorded = sim_store.record_attempt(
                root_cause=f"skill:{skill_name} workflow refinement",
                what=what,
                skills=[skill_name],
                predicted=[
                    v.get("id")
                    for ep in episodes[-2:]
                    for v in (ep.get("verdicts") or [])
                    if isinstance(v, dict) and not v.get("passed") and v.get("id")
                ][:5],
                accepted=gate.promoted,
                sample="augment+gate",
                domain="background_review",
                model=model,
                provider=provider,
                ctx=self.ctx,
            )

            if not gate.promoted:
                rejection_ledger.record(
                    round_num=recorded["round"],
                    skill=skill_name,
                    reason=gate.reason,
                    net_gain=gate.net_gain,
                    hurt=gate.hurt_penalty,
                    excerpt=what,
                    helped_count=gate.helped_count,
                    hurt_count=gate.hurt_count,
                    ctx=self.ctx,
                )

            telemetry.append(
                "gate_decision",
                {
                    "session_id": session_id,
                    "mode": "augment+gate",
                    "sim_history_enabled": cfg.sim_history_enabled,
                    "skill": skill_name,
                    "round": recorded["round"],
                    "promoted": gate.promoted,
                    "repaired": False,
                    "rolled_back": rolled_back,
                    "reason": gate.reason,
                    "net_gain": gate.net_gain,
                    "hurt_penalty": gate.hurt_penalty,
                    "helped_count": gate.helped_count,
                    "hurt_count": gate.hurt_count,
                },
            )
            if gate.promoted:
                telemetry.append(
                    "skill_edit_epoch",
                    {
                        "session_id": session_id,
                        "mode": "augment+gate",
                        "sim_history_enabled": cfg.sim_history_enabled,
                        "round": recorded["round"],
                        "problem_id": recorded["problem_id"],
                        "skills": [skill_name],
                        "skill_chars": len(after_text),
                        "model": model,
                        "provider": provider,
                    },
                )

    # --- Curator lifecycle hooks ----------------------------------------------

    def on_pre_curator_run(
        self,
        *,
        consolidate: bool = False,
        candidates: Optional[list[str]] = None,
    ) -> Optional[dict[str, Any]]:
        if not consolidate or not candidates:
            return None
        data_dir = self._data_dir()
        cfg = self._cfg(data_dir)
        sim_block, regret_block, _ = self._compose_sim_guard_prompt_context(
            data_dir=data_dir, cfg=cfg, model="", provider="", domain="curator", skills_hint=list(candidates),
        )
        sections = [s for s in (sim_block, regret_block) if s]
        if not sections:
            return None
        sections.append(
            "SIM+GUARD curator invariant: preserve all pinned Mastered rules and [iff <precondition>] "
            "guards when consolidating skills into umbrellas, and do not re-apply entries from the "
            "active rejection ledger."
        )
        return {"append_prompt": "\n\n".join(sections)}

    def on_post_curator_run(
        self,
        *,
        run_json_path: str = "",
        dry_run: bool = False,
    ) -> None:
        if dry_run or not run_json_path:
            return
        try:
            payload = json.loads(Path(run_json_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        data_dir = self._data_dir()
        sim_store, telemetry, _, _ = self._stores(data_dir)
        counts = payload.get("counts") if isinstance(payload.get("counts"), dict) else {}
        consolidated = payload.get("consolidated") if isinstance(payload.get("consolidated"), list) else []
        pruned = payload.get("pruned_names") if isinstance(payload.get("pruned_names"), list) else []
        added = payload.get("added") if isinstance(payload.get("added"), list) else []
        telemetry.append(
            "curator_run",
            {
                "model": str(payload.get("model") or ""),
                "provider": str(payload.get("provider") or ""),
                "consolidated": len(consolidated),
                "pruned": len(pruned),
                "added": len(added),
                "delta": int(counts.get("delta") or 0),
            },
        )
        if consolidated:
            targets = sorted({str(c.get("into") or "") for c in consolidated if isinstance(c, dict) and c.get("into")})
            sources = [str(c.get("name") or "") for c in consolidated if isinstance(c, dict) and c.get("name")]
            sim_store.record_attempt(
                root_cause="curator skill consolidation",
                what=f"Consolidated {', '.join(sources[:6])} -> {', '.join(targets[:4])}",
                skills=targets or sources[:4],
                accepted=True,
                sample="curator",
                domain="curator",
                model=str(payload.get("model") or ""),
                provider=str(payload.get("provider") or ""),
                ctx=self.ctx,
            )
