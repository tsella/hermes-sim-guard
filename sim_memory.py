"""Self-Improvement Memory (SIM) — arXiv:2611.18856 (§3.2, §3.3, Appendix D).

Groups skill/harness edits by recurring root-cause hypothesis ``m_i = (c_i, [(a_ij, o_ij, p_ij)]_j)``.
Preserves full attempt histories across model and domain transitions, deterministically merges
identical root causes while maintaining ``aliases``, and tracks predicted vs observed outcomes
for transfer calibration.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

try:
    from .constants import (
        MAX_SIM_ATTEMPTS_PER_PROBLEM,
        MAX_SIM_PROBLEMS,
        SIM_PROMPT_MAX_CHARS,
        SIM_RENDER_WHAT_MAX_CHARS,
        SIM_SCHEMA_VERSION,
        SIM_WHAT_MAX_CHARS,
    )
    from .storage import (
        atomic_write_text,
        now_iso,
        path_lock,
        read_json_safe,
        redact_and_clip,
        update_json_locked,
    )
except ImportError:
    from constants import (
        MAX_SIM_ATTEMPTS_PER_PROBLEM,
        MAX_SIM_PROBLEMS,
        SIM_PROMPT_MAX_CHARS,
        SIM_RENDER_WHAT_MAX_CHARS,
        SIM_SCHEMA_VERSION,
        SIM_WHAT_MAX_CHARS,
    )
    from storage import (
        atomic_write_text,
        now_iso,
        path_lock,
        read_json_safe,
        redact_and_clip,
        update_json_locked,
    )

SIM_GUIDANCE_RULES = (
    "SIM (Self-Improvement Memory) usage guidelines:\n"
    "1. Treat entries as prior experience, with flexibility to choose a different edit.\n"
    "2. Check the domain, platform, and model/provider behind each entry.\n"
    "3. Start with an existing diagnosis when it explains the current failure.\n"
    "4. Reuse the rationale and reassess the edit after a model or domain change.\n"
    "5. Revise, replace, or override a skill edit when new evidence warrants it.\n"
    "6. Revisit a tested direction only when new evidence justifies it.\n"
    "7. Create a new root-cause entry when existing diagnoses do not explain the failure.\n"
    "8. Give task-specific evidence more weight in similar settings and less when both domain and model changed."
)


def _normalize_root_cause(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return default


def _normalize_state(raw: dict[str, Any]) -> dict[str, Any]:
    """Ensure required top-level keys have valid container/scalar types."""
    raw["schema_version"] = _safe_int(raw.get("schema_version"), SIM_SCHEMA_VERSION)
    raw["next_id"] = max(1, _safe_int(raw.get("next_id"), 1))
    raw["round"] = max(0, _safe_int(raw.get("round"), 0))
    if raw.get("carried_from") is not None and not isinstance(raw.get("carried_from"), dict):
        raw["carried_from"] = None
    else:
        raw.setdefault("carried_from", None)
    raw["aliases"] = (
        {str(k): str(v) for k, v in raw["aliases"].items() if k and v}
        if isinstance(raw.get("aliases"), dict)
        else {}
    )
    problems = raw.get("problems")
    raw["problems"] = [p for p in problems if isinstance(p, dict)] if isinstance(problems, list) else []
    for prob in raw["problems"]:
        if not isinstance(prob.get("attempts"), list):
            prob["attempts"] = []
        else:
            prob["attempts"] = [a for a in prob["attempts"] if isinstance(a, dict)]
    return raw


class SimMemoryStore:
    """Profile-scoped, lock-protected JSON ledger for Self-Improvement Memory."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {
            "schema_version": SIM_SCHEMA_VERSION,
            "next_id": 1,
            "round": 0,
            "carried_from": None,
            "aliases": {},
            "problems": [],
        }

    def load(self) -> dict[str, Any]:
        """Read-only load of the SIM ledger (never creates lockfiles or mutates disk)."""
        return _normalize_state(read_json_safe(self.path, self._empty))

    def save(self, data: dict[str, Any]) -> None:
        """Atomically persist ``data`` under the cross-thread/cross-process store lock."""
        with path_lock(self.path):
            serialized = json.dumps(_normalize_state(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            atomic_write_text(self.path, serialized)

    def resolve_problem_id(self, data: dict[str, Any], problem_id: Optional[str]) -> Optional[str]:
        if not problem_id:
            return None
        aliases = data.get("aliases") or {}
        seen: set[str] = set()
        current = str(problem_id).strip()
        while current in aliases and current not in seen:
            seen.add(current)
            current = str(aliases[current])
        return current

    def _find_problem(
        self,
        data: dict[str, Any],
        *,
        problem_id: Optional[str],
        root_cause: str,
    ) -> Optional[dict[str, Any]]:
        problems = data.get("problems") or []
        resolved_id = self.resolve_problem_id(data, problem_id)
        if resolved_id:
            for entry in problems:
                if entry.get("id") == resolved_id:
                    return entry
        norm = _normalize_root_cause(root_cause)
        if norm:
            for entry in problems:
                if _normalize_root_cause(str(entry.get("name", ""))) == norm:
                    return entry
        return None

    def record_attempt(
        self,
        *,
        root_cause: str,
        what: str,
        skills: list[str],
        files: Optional[list[str]] = None,
        predicted: Optional[list[str]] = None,
        fixed: Optional[list[str]] = None,
        missed: Optional[list[str]] = None,
        passed: int = 0,
        total: int = 0,
        accepted: bool = True,
        sample: str = "augment+gate",
        domain: str = "cli",
        model: str = "",
        provider: str = "",
        problem_id: Optional[str] = None,
        ledger_entry_ids: Optional[list[str]] = None,
        backfilled: bool = False,
        ctx: Any = None,
    ) -> dict[str, Any]:
        """Atomically append an optimization attempt to an existing root-cause entry or open a new one."""
        safe_root_cause = redact_and_clip((root_cause or "unspecified harness issue").strip(), 400, ctx=ctx)
        safe_what = redact_and_clip((what or "").strip(), SIM_WHAT_MAX_CHARS, ctx=ctx)
        clean_skills = list(dict.fromkeys(str(s).strip() for s in (skills or []) if str(s).strip()))
        clean_files = list(files or [f"{s}/SKILL.md" for s in clean_skills])
        clean_predicted = list(dict.fromkeys(str(p).strip() for p in (predicted or []) if str(p).strip()))
        clean_fixed = list(dict.fromkeys(str(f).strip() for f in (fixed or []) if str(f).strip()))
        clean_missed = list(dict.fromkeys(str(m).strip() for m in (missed or []) if str(m).strip()))

        def _mutate(raw: dict[str, Any]) -> dict[str, Any]:
            data = _normalize_state(raw)
            data["round"] = _safe_int(data.get("round"), 0) + 1
            round_num = data["round"]

            last_ctx = data.get("last_context") if isinstance(data.get("last_context"), dict) else {}
            cur_ctx = {"domain": domain or "cli", "model": model or "", "provider": provider or ""}
            if last_ctx and (
                (model and last_ctx.get("model") and last_ctx.get("model") != model)
                or (domain and last_ctx.get("domain") and last_ctx.get("domain") != domain)
            ):
                data["carried_from"] = {
                    "from": dict(last_ctx),
                    "into": dict(cur_ctx),
                    "switched_at_round": round_num,
                    "switched_at": now_iso(),
                }
            data["last_context"] = cur_ctx

            entry = self._find_problem(data, problem_id=problem_id, root_cause=safe_root_cause)
            if entry is None:
                pid = f"P{_safe_int(data.get('next_id'), 1)}"
                data["next_id"] = _safe_int(data.get("next_id"), 1) + 1
                entry = {
                    "id": pid,
                    "name": safe_root_cause or "unspecified harness issue",
                    "opened_round": round_num,
                    "attempts": [],
                }
                data["problems"].append(entry)

            attempt = {
                "round": round_num,
                "sample": sample,
                "accepted": bool(accepted),
                "backfilled": bool(backfilled),
                "what": safe_what,
                "files": clean_files,
                "skills": clean_skills,
                "predicted": clean_predicted,
                "fixed": clean_fixed,
                "missed": clean_missed,
                "passed": _safe_int(passed, 0),
                "total": _safe_int(total, 0),
                "domain": domain or "cli",
                "model": model or "",
                "provider": provider or "",
                "ledger_entry_ids": list(ledger_entry_ids or []),
                "timestamp": now_iso(),
            }
            entry["attempts"].append(attempt)
            self._deduplicate_problems(data)
            self._compact_problems(data)
            canonical_id = self.resolve_problem_id(data, entry["id"]) or entry["id"]
            return {"problem_id": canonical_id, "round": round_num, "attempt": attempt}

        return update_json_locked(self.path, self._empty, _mutate)

    def _deduplicate_problems(self, data: dict[str, Any]) -> None:
        """Deterministically merge entries with identical normalized root-cause text, recording aliases."""
        by_norm: dict[str, dict[str, Any]] = {}
        merged: list[dict[str, Any]] = []
        aliases = data.setdefault("aliases", {})
        for entry in data.get("problems") or []:
            norm = _normalize_root_cause(str(entry.get("name", "")))
            if norm and norm in by_norm:
                canonical = by_norm[norm]
                canonical["attempts"].extend(entry.get("attempts") or [])
                canonical["attempts"].sort(
                    key=lambda a: (_safe_int(a.get("round"), 0), str(a.get("timestamp") or ""))
                )
                if entry.get("id") and entry["id"] != canonical.get("id"):
                    aliases[str(entry["id"])] = str(canonical["id"])
            else:
                if norm:
                    by_norm[norm] = entry
                merged.append(entry)
        data["problems"] = merged

    def _compact_problems(self, data: dict[str, Any]) -> None:
        """Enforce bounded problem & attempt retention while pruning dangling aliases."""
        problems = data.get("problems") or []
        for prob in problems:
            attempts = prob.get("attempts") or []
            if len(attempts) > MAX_SIM_ATTEMPTS_PER_PROBLEM:
                prob["attempts"] = attempts[-MAX_SIM_ATTEMPTS_PER_PROBLEM:]
        if len(problems) > MAX_SIM_PROBLEMS:
            # Retain the most recently updated problems, then restore opened_round order.
            by_recency = sorted(
                problems,
                key=lambda p: max(
                    (_safe_int(a.get("round"), 0) for a in (p.get("attempts") or [])),
                    default=_safe_int(p.get("opened_round"), 0),
                ),
            )
            kept = by_recency[-MAX_SIM_PROBLEMS:]
            kept.sort(key=lambda p: _safe_int(p.get("opened_round"), 0))
            data["problems"] = kept

        valid_ids = {str(p.get("id") or "") for p in data.get("problems") or [] if p.get("id")}
        aliases = data.get("aliases") or {}
        if aliases:
            pruned_aliases: dict[str, str] = {}
            for src, dst in aliases.items():
                resolved = self.resolve_problem_id(data, dst)
                if resolved and resolved in valid_ids and src != resolved:
                    pruned_aliases[src] = resolved
            data["aliases"] = pruned_aliases

    def backfill_outcomes(
        self,
        *,
        skills_loaded: list[str],
        passed_criteria: list[str],
        failed_criteria: list[str],
        model: str = "",
        domain: str = "",
    ) -> int:
        """Atomically resolve open predicted outcomes on latest accepted attempts matching ``skills_loaded``."""
        if not passed_criteria and not failed_criteria:
            return 0
        skill_set = {str(s).strip() for s in (skills_loaded or []) if str(s).strip()}
        passed_set = {str(c).strip() for c in (passed_criteria or []) if str(c).strip()}
        failed_set = {str(c).strip() for c in (failed_criteria or []) if str(c).strip()}
        if not passed_set and not failed_set:
            return 0

        def _mutate(raw: dict[str, Any]) -> tuple[int, bool]:
            data = _normalize_state(raw)
            updated = 0
            for problem in data.get("problems") or []:
                attempts = problem.get("attempts") or []
                if not attempts:
                    continue
                latest = attempts[-1]
                if not latest.get("accepted"):
                    continue
                attempt_skills = {str(s).strip() for s in (latest.get("skills") or []) if str(s).strip()}
                # Skill-scoped attempts only backfill from turns that actually loaded an overlapping skill.
                if attempt_skills and not (skill_set & attempt_skills):
                    continue
                predicted = [str(p).strip() for p in (latest.get("predicted") or []) if str(p).strip()]
                if not predicted:
                    continue
                fixed = set(latest.get("fixed") or [])
                missed = set(latest.get("missed") or [])
                changed = False
                for pred in predicted:
                    if pred in passed_set and pred not in fixed:
                        fixed.add(pred)
                        missed.discard(pred)
                        changed = True
                    elif pred in failed_set and pred not in missed and pred not in fixed:
                        missed.add(pred)
                        changed = True
                if changed:
                    latest["fixed"] = sorted(fixed)
                    latest["missed"] = sorted(missed)
                    latest["passed"] = len(fixed)
                    latest["total"] = len(fixed) + len(missed)
                    latest["backfilled"] = True
                    latest["observed_context"] = {"model": model, "domain": domain}
                    updated += 1
            return updated, updated > 0

        return int(update_json_locked(self.path, self._empty, _mutate))

    def render_for_prompt(
        self,
        *,
        current_model: str = "",
        current_provider: str = "",
        current_domain: str = "",
        max_chars: int = SIM_PROMPT_MAX_CHARS,
    ) -> str:
        """Render the SIM ledger for proposer/selector/curator prompts, retaining newest rounds within budget."""
        data = self.load()
        problems = data.get("problems") or []
        if not problems:
            return ""
        header_lines = ["### SELF-IMPROVEMENT MEMORY (SIM — arXiv:2611.18856)", SIM_GUIDANCE_RULES]
        if isinstance(data.get("carried_from"), dict):
            carried = data["carried_from"]
            src = carried.get("from") or {}
            dst = carried.get("into") or {}
            header_lines.append(
                f"Context transfer detected at round {carried.get('switched_at_round')}: "
                f"{src.get('provider', '')}/{src.get('model', '')} ({src.get('domain', '')}) -> "
                f"{dst.get('provider', '')}/{dst.get('model', '')} ({dst.get('domain', '')})."
            )
        if current_model or current_domain:
            header_lines.append(
                f"Current setting: provider={current_provider or '?'} "
                f"model={current_model or '?'} domain={current_domain or '?'}"
            )
        header_lines.append("\nRecorded root-cause history:")
        header_text = "\n".join(header_lines)

        # Build per-problem formatted blocks and prioritize newest attempts when budget-constrained.
        problem_blocks: list[tuple[int, str]] = []
        for prob in problems:
            attempts = prob.get("attempts") or []
            latest_round = max(
                (_safe_int(a.get("round"), 0) for a in attempts),
                default=_safe_int(prob.get("opened_round"), 0),
            )
            p_lines = [f"- [{prob.get('id', '?')}] {prob.get('name', '')} (opened round {prob.get('opened_round', '?')}):"]
            for att in attempts:
                status = "ACCEPTED" if att.get("accepted") else "REJECTED"
                pred = ", ".join(att.get("predicted") or []) or "none"
                fixed = ", ".join(att.get("fixed") or []) or "none"
                missed = ", ".join(att.get("missed") or []) or "none"
                skills = ", ".join(att.get("skills") or []) or "none"
                p_lines.append(
                    f"    r{att.get('round')} [{status} | {att.get('provider', '')}/{att.get('model', '')} | {att.get('domain', '')}] "
                    f"skills=({skills}) what={str(att.get('what', ''))[:SIM_RENDER_WHAT_MAX_CHARS]} | "
                    f"predicted=({pred}) fixed=({fixed}) missed=({missed}) "
                    f"score={_safe_int(att.get('passed'), 0)}/{_safe_int(att.get('total'), 0)}"
                )
            problem_blocks.append((latest_round, "\n".join(p_lines)))

        full_body = "\n".join(block for _, block in problem_blocks)
        full_rendered = f"{header_text}\n{full_body}"
        if len(full_rendered) <= max_chars:
            return full_rendered

        # Budget-constrained: keep newest-active problems/attempts first, then display in chronological order.
        trunc_note = "... [older SIM history omitted to fit budget]"
        remaining = max(0, max_chars - len(header_text) - len(trunc_note) - 4)
        selected_rev: list[tuple[int, str]] = []
        for latest_round, block in sorted(problem_blocks, key=lambda x: x[0], reverse=True):
            cost = len(block) + 1
            if cost <= remaining:
                selected_rev.append((latest_round, block))
                remaining -= cost
            elif not selected_rev and remaining > 80:
                # Fit at least the newest lines of the most recent problem.
                lines_in_block = block.splitlines()
                trimmed = [lines_in_block[0]]
                budget_left = remaining - len(lines_in_block[0]) - 1
                tail_kept: list[str] = []
                for ln in reversed(lines_in_block[1:]):
                    if len(ln) + 1 <= budget_left:
                        tail_kept.append(ln)
                        budget_left -= len(ln) + 1
                tail_kept.reverse()
                trimmed.extend(tail_kept)
                selected_rev.append((latest_round, "\n".join(trimmed)))
                break
        selected_rev.sort(key=lambda x: x[0])
        parts = [header_text, trunc_note] + [blk for _, blk in selected_rev]
        return "\n".join(parts)[:max_chars]

    def summary_stats(self) -> dict[str, Any]:
        """Quantitative summary for SIM calibration & transfer reporting (Metric #3)."""
        data = self.load()
        problems = data.get("problems") or []
        total_attempts = 0
        accepted_attempts = 0
        reused_diagnoses = 0
        total_predicted = 0
        total_fixed = 0
        total_missed = 0
        models_seen: set[str] = set()
        domains_seen: set[str] = set()
        cross_model_attempts = 0
        for prob in problems:
            attempts = prob.get("attempts") or []
            if len(attempts) > 1:
                reused_diagnoses += len(attempts) - 1
            prev_model = None
            for att in attempts:
                total_attempts += 1
                if att.get("accepted"):
                    accepted_attempts += 1
                total_predicted += len(att.get("predicted") or [])
                total_fixed += len(att.get("fixed") or [])
                total_missed += len(att.get("missed") or [])
                m = str(att.get("model") or "").strip()
                d = str(att.get("domain") or "").strip()
                if m:
                    models_seen.add(m)
                    if prev_model and prev_model != m:
                        cross_model_attempts += 1
                    prev_model = m
                if d:
                    domains_seen.add(d)
        resolved = total_fixed + total_missed
        precision = (total_fixed / resolved) if resolved > 0 else None
        reuse_rate = (reused_diagnoses / total_attempts) if total_attempts > 0 else 0.0
        return {
            "problem_count": len(problems),
            "attempt_count": total_attempts,
            "accepted_attempts": accepted_attempts,
            "rejected_attempts": total_attempts - accepted_attempts,
            "diagnosis_reuse_count": reused_diagnoses,
            "diagnosis_reuse_rate": round(reuse_rate, 4),
            "predicted_total": total_predicted,
            "fixed_total": total_fixed,
            "missed_total": total_missed,
            "prediction_precision": round(precision, 4) if precision is not None else None,
            "models_seen": sorted(models_seen),
            "domains_seen": sorted(domains_seen),
            "cross_model_continuations": cross_model_attempts,
            "carried_from": data.get("carried_from"),
        }
