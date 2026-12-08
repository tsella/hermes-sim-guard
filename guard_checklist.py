"""GUARD §4.1 — Reference-Free Self-Review via Pre-Execution Task Checklists.

Derives atomic binary predicates C(q) strictly from the task prompt and visible skill/tool context
(never peeking at the assistant output), then grades trajectories in two layers:
  - Layer 1: deterministic trace/execution checks (clean completion, zero unresolved tool errors,
    no consecutive tool-error retry loops, non-empty response)
  - Layer 2: per-criterion semantic self-review via ``ctx.llm.complete_structured`` on the
    ``sim_reviewer`` auxiliary slot (unparseable/unavailable falls back to Layer-1 checks)
Computes criterion score S(tau) and strict score S_strict(tau) per Eq. (2).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

try:
    from .constants import (
        AUX_TASK_REVIEWER,
        CANONICAL_SEMANTIC_CRITERIA,
        CHECKLIST_LLM_MAX_TOKENS,
        CHECKLIST_LLM_TIMEOUT_S,
        CHECKLIST_USER_PROMPT_CHARS,
        CONSECUTIVE_TOOL_FAIL_LIMIT,
        CRITERION_DESC_MAX_CHARS,
        CRITERION_ID_MAX_CHARS,
        CRITERION_WHY_MAX_CHARS,
        LAYER2_LLM_MAX_TOKENS,
        LAYER2_LLM_TIMEOUT_S,
        LAYER2_RESPONSE_CHARS,
        LAYER2_TRACE_MAX_ITEMS,
        MAX_CHECKLIST_CRITERIA,
        READ_ONLY_CONTENT_TOOLS,
        TOOL_ERROR_SCAN_CHARS,
        TOOL_RESULT_PREVIEW_CHARS,
        UNTRUSTED_DATA_GUARD,
    )
    from .storage import redact_and_clip, sha256_prefix
except ImportError:
    from constants import (
        AUX_TASK_REVIEWER,
        CANONICAL_SEMANTIC_CRITERIA,
        CHECKLIST_LLM_MAX_TOKENS,
        CHECKLIST_LLM_TIMEOUT_S,
        CHECKLIST_USER_PROMPT_CHARS,
        CONSECUTIVE_TOOL_FAIL_LIMIT,
        CRITERION_DESC_MAX_CHARS,
        CRITERION_ID_MAX_CHARS,
        CRITERION_WHY_MAX_CHARS,
        LAYER2_LLM_MAX_TOKENS,
        LAYER2_LLM_TIMEOUT_S,
        LAYER2_RESPONSE_CHARS,
        LAYER2_TRACE_MAX_ITEMS,
        MAX_CHECKLIST_CRITERIA,
        READ_ONLY_CONTENT_TOOLS,
        TOOL_ERROR_SCAN_CHARS,
        TOOL_RESULT_PREVIEW_CHARS,
        UNTRUSTED_DATA_GUARD,
    )
    from storage import redact_and_clip, sha256_prefix

logger = logging.getLogger("hermes_sim_guard")

_CANONICAL_IDS_TEXT = ", ".join(CANONICAL_SEMANTIC_CRITERIA.keys())

_CHECKLIST_DERIVATION_INSTRUCTIONS = (
    "You are a deterministic rubric architect. Given ONLY the user prompt and loaded skill/tool names "
    "(never a trajectory or assistant response), decompose the request into 2 to 5 concrete atomic binary "
    "sub-requirements covering explicit prompt constraints, output format, safety rules, and clean execution. "
    f"Prefer canonical criterion IDs from [{_CANONICAL_IDS_TEXT}] or descriptive semantic slugs (never positional req_1/req_2). "
    'Return strict JSON: {"criteria": [{"id": "sem_prompt_constraints", "desc": "..."}]}.'
    + UNTRUSTED_DATA_GUARD
)

_LAYER2_GRADER_INSTRUCTIONS = (
    "You are a strict, reference-free Self-Reviewer with no access to hidden verifiers. "
    "Using ONLY user_prompt, tool_trace_summary, and final_response, grade every pre-registered criterion "
    "in frozen_criteria. Do not quote raw secrets, credentials, or URLs in 'why'. "
    'Reply strictly with JSON: {"verdicts": [{"id": "sem_prompt_constraints", "passed": true, "why": "<brief redacted evidence>"}]}.'
    + UNTRUSTED_DATA_GUARD
)

_ERROR_PATTERNS = (
    re.compile(r'"success"\s*:\s*false', re.IGNORECASE),
    re.compile(r'"error"\s*:\s*"[^"]+"', re.IGNORECASE),
    re.compile(r"\btraceback \(most recent call last\)", re.IGNORECASE),
    re.compile(r"\bcommand failed\b|\bexit code [1-9]\d*\b", re.IGNORECASE),
)

_POSITIONAL_ID_RE = re.compile(r"^(?:req|crit|criterion|c|item|check)[_-]?\d+$", re.IGNORECASE)
_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "must", "should",
    "all", "any", "are", "not", "without", "explicit", "response", "output",
})


@dataclass(frozen=True)
class ChecklistCriterion:
    id: str
    desc: str
    layer: str = "semantic"  # "exec" | "semantic"


@dataclass(frozen=True)
class CriterionVerdict:
    id: str
    desc: str
    layer: str
    passed: bool
    why: str = ""


@dataclass(frozen=True)
class TurnGrade:
    task_signature: str
    verdicts: tuple[CriterionVerdict, ...]
    score: float
    strict_score: float
    blocking_error: bool
    used_llm_reviewer: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def passed_ids(self) -> list[str]:
        return [v.id for v in self.verdicts if v.passed]

    @property
    def failed_ids(self) -> list[str]:
        return [v.id for v in self.verdicts if not v.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_signature": self.task_signature,
            "score": round(self.score, 2),
            "strict_score": round(self.strict_score, 2),
            "blocking_error": self.blocking_error,
            "used_llm_reviewer": self.used_llm_reviewer,
            "verdicts": [
                {"id": v.id, "desc": v.desc, "layer": v.layer, "passed": v.passed, "why": v.why}
                for v in self.verdicts
            ],
            "meta": dict(self.meta),
        }


def compute_scores(verdicts: list[CriterionVerdict], *, blocking_error: bool) -> tuple[float, float]:
    """GUARD Eq. (2): criterion score S(tau) and strict score S^strict(tau)."""
    if not verdicts:
        return (0.0, 0.0) if blocking_error else (100.0, 100.0)
    passed = sum(1 for v in verdicts if v.passed)
    score = 100.0 * (passed / len(verdicts))
    if blocking_error:
        strict = 0.0
    elif passed == len(verdicts):
        strict = 100.0
    else:
        strict = score / 2.0
    return round(score, 2), round(strict, 2)


def task_signature_for(user_message: str, skills_loaded: list[str], tool_names: list[str]) -> str:
    """Stable coarse signature grouping comparable tasks/skill invocations."""
    skill_part = ",".join(sorted(set(skills_loaded))) or "no_skill"
    tool_part = ",".join(sorted(set(tool_names))[:4]) or "no_tools"
    digest = sha256_prefix((user_message or "").strip().lower()[:TOOL_RESULT_PREVIEW_CHARS], length=8)
    return f"{skill_part}|{tool_part}|{digest}"


def _canonicalize_criterion_id(raw_id: str, desc: str) -> str:
    """Normalize criterion IDs to canonical semantic categories or descriptive slugs (never req_1)."""
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (raw_id or "").strip().lower()).strip("_")
    if cleaned in CANONICAL_SEMANTIC_CRITERIA:
        return cleaned
    if cleaned and not _POSITIONAL_ID_RE.match(cleaned):
        return cleaned[:CRITERION_ID_MAX_CHARS]
    low_desc = (desc or "").lower()
    if any(k in low_desc for k in ("json", "yaml", "markdown", "table", "schema", "format")):
        return "sem_requested_format"
    if any(k in low_desc for k in ("skill", "playbook", "procedure", "sop", "iff", "trigger")):
        return "sem_skill_fidelity"
    if any(k in low_desc for k in ("verify", "test", "exit code", "assert", "validate", "check")):
        return "sem_verification_hygiene"
    if any(k in low_desc for k in ("safe", "secret", "redact", "permission", "regression", "security")):
        return "sem_safety_boundary"
    words = [w for w in re.findall(r"[a-z0-9]+", low_desc) if len(w) > 2 and w not in _STOPWORDS]
    if words:
        return ("sem_" + "_".join(words[:4]))[:CRITERION_ID_MAX_CHARS]
    return f"sem_{sha256_prefix(low_desc, length=8)}"


def _looks_like_tool_error(tool_name: str, result_text: str) -> bool:
    """Detect tool execution failures from structured envelopes before text heuristics."""
    if not result_text:
        return False
    stripped = result_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            if obj.get("success") is False or obj.get("ok") is False:
                return True
            if isinstance(obj.get("error"), str) and obj["error"].strip():
                return True
            for code_key in ("exit_code", "returncode"):
                code = obj.get(code_key)
                if isinstance(code, int) and not isinstance(code, bool) and code != 0:
                    return True
            # Valid structured envelope reported no failure.
            return False

    # Do not regex-scan plain text content returned by read/search/view tools.
    if (tool_name or "").strip().lower() in READ_ONLY_CONTENT_TOOLS:
        return False
    return any(pat.search(result_text[:TOOL_ERROR_SCAN_CHARS]) for pat in _ERROR_PATTERNS)


def _layer1_verdicts(
    *,
    tool_trace: list[dict[str, Any]],
    assistant_response: str,
    failed: bool,
    interrupted: bool,
) -> tuple[list[CriterionVerdict], bool]:
    """Deterministic Layer-1 execution predicates grounded directly in the turn trace."""
    verdicts: list[CriterionVerdict] = []
    blocking_error = bool(failed)

    verdicts.append(CriterionVerdict(
        id="exec_clean_completion",
        desc="Turn completed cleanly without runtime failure or abort.",
        layer="exec",
        passed=not failed and not interrupted,
        why="ok" if (not failed and not interrupted) else ("failed" if failed else "interrupted"),
    ))

    has_answer = bool((assistant_response or "").strip())
    verdicts.append(CriterionVerdict(
        id="exec_non_empty_response",
        desc="Final assistant response is non-empty.",
        layer="exec",
        passed=has_answer,
        why="non-empty response" if has_answer else "empty assistant response",
    ))

    if tool_trace:
        failed_calls = [t for t in tool_trace if t.get("error")]
        last_status: dict[str, bool] = {}
        consec_streak: dict[str, int] = {}
        max_consec: dict[str, int] = {}
        for item in tool_trace:
            tname = str(item.get("tool_name") or "unknown")
            err = bool(item.get("error"))
            last_status[tname] = err
            if err:
                streak = consec_streak.get(tname, 0) + 1
                consec_streak[tname] = streak
                if streak > max_consec.get(tname, 0):
                    max_consec[tname] = streak
            else:
                consec_streak[tname] = 0
        unresolved = [tname for tname, err in last_status.items() if err]
        looped = [tname for tname, count in max_consec.items() if count >= CONSECUTIVE_TOOL_FAIL_LIMIT]
        if looped:
            blocking_error = True
        verdicts.append(CriterionVerdict(
            id="exec_tool_calls_clean",
            desc="Tool calls resolved cleanly without unresolved errors or retry loops.",
            layer="exec",
            passed=not unresolved and not looped,
            why=(
                "all tool calls resolved"
                if (not unresolved and not looped)
                else f"unresolved={unresolved} looped={looped} total_failed={len(failed_calls)}"
            ),
        ))
    return verdicts, blocking_error


def _heuristic_semantic_criteria(user_message: str, skills_loaded: list[str]) -> list[ChecklistCriterion]:
    """Deterministic pre-execution checklist fallback when LLM derivation is off or unavailable."""
    criteria = [
        ChecklistCriterion(
            id="sem_prompt_constraints",
            desc=CANONICAL_SEMANTIC_CRITERIA["sem_prompt_constraints"],
            layer="semantic",
        )
    ]
    if skills_loaded:
        criteria.append(ChecklistCriterion(
            id="sem_skill_fidelity",
            desc=f"Workflow adheres to loaded skill guidance ({', '.join(skills_loaded[:3])}) without over-triggering.",
            layer="semantic",
        ))
    if any(k in (user_message or "").lower() for k in ("json", "table", "markdown", "yaml", "diff", "patch")):
        criteria.append(ChecklistCriterion(
            id="sem_requested_format",
            desc=CANONICAL_SEMANTIC_CRITERIA["sem_requested_format"],
            layer="semantic",
        ))
    return criteria


def derive_pre_execution_checklist(
    *,
    user_message: str,
    skills_loaded: list[str],
    tool_names: list[str],
    llm: Any = None,
    enable_llm: bool = True,
    ctx: Any = None,
) -> list[ChecklistCriterion]:
    """Derive C(q) strictly from pre-execution public inputs (prompt + skill/tool names)."""
    fallback = _heuristic_semantic_criteria(user_message, skills_loaded)
    if not enable_llm or llm is None or not (user_message or "").strip():
        return fallback
    try:
        safe_prompt = redact_and_clip(user_message or "", CHECKLIST_USER_PROMPT_CHARS, ctx=ctx)
        payload = json.dumps({
            "user_prompt": safe_prompt,
            "loaded_skills": list(skills_loaded[:8]),
            "visible_tools": list(tool_names[:20]),
        }, ensure_ascii=False)
        res = llm.complete_structured(
            instructions=_CHECKLIST_DERIVATION_INSTRUCTIONS,
            input=[{"type": "text", "text": payload}],
            json_mode=True,
            temperature=0.0,
            max_tokens=CHECKLIST_LLM_MAX_TOKENS,
            timeout=CHECKLIST_LLM_TIMEOUT_S,
            task=AUX_TASK_REVIEWER,
            purpose="guard_pre_execution_checklist",
        )
        parsed = getattr(res, "parsed", None)
        raw_items = parsed.get("criteria") if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else None)
        out: list[ChecklistCriterion] = []
        seen_ids: set[str] = set()
        for item in raw_items or []:
            if not isinstance(item, dict):
                continue
            desc = redact_and_clip(str(item.get("desc") or "").strip(), CRITERION_DESC_MAX_CHARS, ctx=ctx)
            if not desc:
                continue
            cid = _canonicalize_criterion_id(str(item.get("id") or ""), desc)
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            out.append(ChecklistCriterion(id=cid, desc=desc, layer="semantic"))
            if len(out) >= MAX_CHECKLIST_CRITERIA:
                break
        return out or fallback
    except Exception as exc:
        logger.debug("sim_guard_checklist_fallback err=%s", type(exc).__name__)
        return fallback


def grade_turn(
    *,
    user_message: str,
    assistant_response: str,
    tool_trace: list[dict[str, Any]],
    skills_loaded: list[str],
    pre_checklist: Optional[list[ChecklistCriterion]] = None,
    failed: bool = False,
    interrupted: bool = False,
    llm: Any = None,
    enable_llm: bool = True,
    ctx: Any = None,
) -> TurnGrade:
    """Run GUARD two-layer self-review on a completed turn."""
    tool_names = [str(t.get("tool_name") or "") for t in tool_trace if t.get("tool_name")]
    sig = task_signature_for(user_message, skills_loaded, tool_names)
    layer1, blocking_error = _layer1_verdicts(
        tool_trace=tool_trace,
        assistant_response=assistant_response,
        failed=failed,
        interrupted=interrupted,
    )

    criteria = list(pre_checklist) if pre_checklist else derive_pre_execution_checklist(
        user_message=user_message,
        skills_loaded=skills_loaded,
        tool_names=tool_names,
        llm=llm,
        enable_llm=enable_llm,
        ctx=ctx,
    )

    layer2: list[CriterionVerdict] = []
    used_llm = False
    if enable_llm and llm is not None and criteria:
        try:
            trace_summary = [
                {
                    "tool": str(t.get("tool_name") or ""),
                    "error": bool(t.get("error")),
                    "duration_ms": int(t.get("duration_ms") or 0),
                    "result_preview": redact_and_clip(str(t.get("result_preview") or ""), TOOL_RESULT_PREVIEW_CHARS, ctx=ctx),
                }
                for t in tool_trace[:LAYER2_TRACE_MAX_ITEMS]
            ]
            grade_input = json.dumps({
                "user_prompt": redact_and_clip(user_message or "", CHECKLIST_USER_PROMPT_CHARS, ctx=ctx),
                "loaded_skills": skills_loaded[:8],
                "tool_trace_summary": trace_summary,
                "final_response": redact_and_clip(assistant_response or "", LAYER2_RESPONSE_CHARS, ctx=ctx),
                "frozen_criteria": [{"id": c.id, "desc": c.desc} for c in criteria],
            }, ensure_ascii=False)
            res = llm.complete_structured(
                instructions=_LAYER2_GRADER_INSTRUCTIONS,
                input=[{"type": "text", "text": grade_input}],
                json_mode=True,
                temperature=0.0,
                max_tokens=LAYER2_LLM_MAX_TOKENS,
                timeout=LAYER2_LLM_TIMEOUT_S,
                task=AUX_TASK_REVIEWER,
                purpose="guard_layer2_self_review",
            )
            parsed = getattr(res, "parsed", None)
            raw_verdicts = parsed.get("verdicts") if isinstance(parsed, dict) else None
            if isinstance(raw_verdicts, list) and raw_verdicts:
                by_id = {str(v.get("id") or ""): v for v in raw_verdicts if isinstance(v, dict)}
                matched_llm = 0
                for crit in criteria:
                    match = by_id.get(crit.id)
                    if isinstance(match, dict) and isinstance(match.get("passed"), bool):
                        matched_llm += 1
                        safe_why = redact_and_clip(str(match.get("why") or ""), CRITERION_WHY_MAX_CHARS, ctx=ctx)
                        layer2.append(CriterionVerdict(
                            id=crit.id,
                            desc=crit.desc,
                            layer="semantic",
                            passed=match["passed"],
                            why=safe_why,
                        ))
                    else:
                        layer2.append(CriterionVerdict(
                            id=crit.id,
                            desc=crit.desc,
                            layer="semantic",
                            passed=not blocking_error and bool((assistant_response or "").strip()),
                            why="unparseable semantic verdict; fallback to Layer-1",
                        ))
                used_llm = matched_llm > 0
        except Exception as exc:
            logger.debug("sim_guard_layer2_fallback err=%s", type(exc).__name__)

    if not layer2 and criteria:
        clean = all(v.passed for v in layer1) and not blocking_error
        for crit in criteria:
            layer2.append(CriterionVerdict(
                id=crit.id,
                desc=crit.desc,
                layer="semantic",
                passed=clean,
                why="layer-1 deterministic proxy",
            ))

    all_verdicts = layer1 + layer2
    score, strict_score = compute_scores(all_verdicts, blocking_error=blocking_error)
    return TurnGrade(
        task_signature=sig,
        verdicts=tuple(all_verdicts),
        score=score,
        strict_score=strict_score,
        blocking_error=blocking_error,
        used_llm_reviewer=used_llm,
        meta={"tool_count": len(tool_trace), "skills_loaded": list(skills_loaded)},
    )


def summarize_tool_event(
    tool_name: str,
    result: str,
    duration_ms: int = 0,
    *,
    status: Optional[str] = None,
    ctx: Any = None,
) -> dict[str, Any]:
    """Compact, redacted tool trace item captured from ``post_tool_call``."""
    text = str(result or "")
    tname = str(tool_name or "")
    if status is not None and str(status).strip():
        is_error = str(status).strip().lower() not in {"ok", "success"}
    else:
        is_error = _looks_like_tool_error(tname, text)
    return {
        "tool_name": tname,
        "error": is_error,
        "duration_ms": int(duration_ms or 0),
        "result_preview": redact_and_clip(text, TOOL_RESULT_PREVIEW_CHARS, ctx=ctx),
    }
