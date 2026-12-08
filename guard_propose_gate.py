"""GUARD §4.3–4.4 — Group-Relative Candidate Pooling, ContrastEvolve, Soft-HURT Gate & Rejection Ledger.

Implements:
  - Uniform strategy prompt pool P_{t,g} seeded with s_0 (SHARED_SEED_PROMPT, Box B.3)
  - M >= 2 candidate distillation via ``sim_evolver`` auxiliary slot
  - PAST-Bench four-criterion joint critic scoring (Box B.1c) + Eq. (7)-(8) fitness R_m & A^_m
  - ContrastEvolve (Eq. (9)-(10), Box B.2b) with task/session ID scrubbing -> (s+_{t+1}, s-_{t+1})
  - Soft-HURT promotion gate (Eq. (11)-(13)) + at most one in-round [iff] scope-guard repair
  - Bounded deduplicated JSONL rejection ledger L_g + public ``skill_manage`` rollback
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    from .config import AUX_TASK_EVOLVER, AUX_TASK_REVIEWER, SimGuardConfig
    from .constants import (
        CONTRAST_EVOLVE_EXCERPT_CHARS,
        CONTRAST_EVOLVE_LLM_MAX_TOKENS,
        CONTRAST_EVOLVE_LLM_TIMEOUT_S,
        CONTRAST_EVOLVE_MIN_FITNESS_SPREAD,
        CONTRAST_EVOLVE_TEMP,
        CRITIC_LLM_MAX_TOKENS,
        CRITIC_LLM_TIMEOUT_S,
        CRITIC_MAX_EPISODES,
        CRITIC_MAX_PREVIEW_CHARS,
        CRITIC_PREVIEW_MARGIN_CHARS,
        CRITIC_VERDICTS_PER_EPISODE,
        DISTILL_LLM_MAX_TOKENS,
        DISTILL_LLM_TIMEOUT_S,
        DISTILL_OVERFLOW_TOLERANCE_CHARS,
        DISTILL_TEMP_DIVERSE,
        DISTILL_TEMP_PRIMARY,
        FALLBACK_BASELINE_SCORE,
        FALLBACK_BASELINE_STRICT,
        FALLBACK_BUDGET_OK_BONUS,
        FALLBACK_BUDGET_OVER_PENALTY,
        FALLBACK_SATURATION_CAP,
        FALLBACK_SCOPED_BONUS,
        FALLBACK_UNSCOPED_PENALTY,
        IFF_REPAIR_CANDIDATE_MARGIN_CHARS,
        IFF_REPAIR_LLM_MAX_TOKENS,
        IFF_REPAIR_LLM_TIMEOUT_S,
        IFF_REPAIR_TEMP,
        INCUMBENT_SIZE_CEILING_FACTOR,
        KEEP_REJECTION_LEDGER_LINES,
        MAX_REJECTION_LEDGER_LINES,
        MAX_STRATEGY_LEARNING_CHARS,
        MAX_STRATEGY_LEARNINGS,
        MAX_STRATEGY_POOL_GROUPS,
        MAX_STRATEGY_PROMPT_CHARS,
        REJECTION_DEDUP_SCAN_LIMIT,
        REJECTION_EXCERPT_MAX_CHARS,
        REJECTION_FINGERPRINT_CHARS,
        UNTRUSTED_DATA_GUARD,
    )
    from .storage import (
        append_jsonl_locked,
        atomic_write_text,
        now_iso,
        path_lock,
        read_json_safe,
        read_jsonl_tail,
        redact_and_clip,
        redact_text,
        safe_finite_float,
        scrub_ids,
        sha256_prefix,
        update_json_locked,
    )
except ImportError:
    from config import AUX_TASK_EVOLVER, AUX_TASK_REVIEWER, SimGuardConfig
    from constants import (
        CONTRAST_EVOLVE_EXCERPT_CHARS,
        CONTRAST_EVOLVE_LLM_MAX_TOKENS,
        CONTRAST_EVOLVE_LLM_TIMEOUT_S,
        CONTRAST_EVOLVE_MIN_FITNESS_SPREAD,
        CONTRAST_EVOLVE_TEMP,
        CRITIC_LLM_MAX_TOKENS,
        CRITIC_LLM_TIMEOUT_S,
        CRITIC_MAX_EPISODES,
        CRITIC_MAX_PREVIEW_CHARS,
        CRITIC_PREVIEW_MARGIN_CHARS,
        CRITIC_VERDICTS_PER_EPISODE,
        DISTILL_LLM_MAX_TOKENS,
        DISTILL_LLM_TIMEOUT_S,
        DISTILL_OVERFLOW_TOLERANCE_CHARS,
        DISTILL_TEMP_DIVERSE,
        DISTILL_TEMP_PRIMARY,
        FALLBACK_BASELINE_SCORE,
        FALLBACK_BASELINE_STRICT,
        FALLBACK_BUDGET_OK_BONUS,
        FALLBACK_BUDGET_OVER_PENALTY,
        FALLBACK_SATURATION_CAP,
        FALLBACK_SCOPED_BONUS,
        FALLBACK_UNSCOPED_PENALTY,
        IFF_REPAIR_CANDIDATE_MARGIN_CHARS,
        IFF_REPAIR_LLM_MAX_TOKENS,
        IFF_REPAIR_LLM_TIMEOUT_S,
        IFF_REPAIR_TEMP,
        INCUMBENT_SIZE_CEILING_FACTOR,
        KEEP_REJECTION_LEDGER_LINES,
        MAX_REJECTION_LEDGER_LINES,
        MAX_STRATEGY_LEARNING_CHARS,
        MAX_STRATEGY_LEARNINGS,
        MAX_STRATEGY_POOL_GROUPS,
        MAX_STRATEGY_PROMPT_CHARS,
        REJECTION_DEDUP_SCAN_LIMIT,
        REJECTION_EXCERPT_MAX_CHARS,
        REJECTION_FINGERPRINT_CHARS,
        UNTRUSTED_DATA_GUARD,
    )
    from storage import (
        append_jsonl_locked,
        atomic_write_text,
        now_iso,
        path_lock,
        read_json_safe,
        read_jsonl_tail,
        redact_and_clip,
        redact_text,
        safe_finite_float,
        scrub_ids,
        sha256_prefix,
        update_json_locked,
    )

logger = logging.getLogger("hermes_sim_guard")

# Box B.3 (GUARD Appendix B.4) — domain-agnostic uniform seed prompt s_0.
SHARED_SEED_PROMPT = (
    "Diagnose the incumbent skill's dominant behavioral failure mode from its execution traces and "
    "regret bundle before designing anything. Then propose exactly ONE narrow, high-leverage skill "
    "refinement (SKILL.md rule or procedure patch) that directly removes that failure mode. "
    "Guard the rule with an explicit [iff <precondition>] trigger scope so it cannot fire on tasks "
    "the incumbent already solves, and preserve every pinned Mastered invariant."
)

_DISTILL_INSTRUCTIONS = (
    "You are a GUARD Harness Distiller. Given the strategy prompt, incumbent SKILL.md content, "
    "SIM root-cause history, and GUARD Regret & Contrast Bundle, produce a single improved SKILL.md "
    "candidate within the character budget. Return strict JSON: "
    '{"root_cause": "<hypothesis>", "problem_id": "<existing P# or empty>", '
    '"what": "<concise edit rationale>", "predicted": ["<criterion_id>"], "skill_content": "<full SKILL.md>"}.'
    + UNTRUSTED_DATA_GUARD
)

_CRITIC_INSTRUCTIONS = (
    "You are a strict GUARD Four-Criterion Critic (arXiv:2611.23476 Box B.1c). "
    "Compare the INCUMBENT skill against each CANDIDATE skill over the recent episode summaries across "
    "four criteria: (1) grounding in real session history without hallucinated preferences, "
    "(2) exact procedure/SOP step fidelity, (3) explicit [iff <precondition>] scope boundaries avoiding "
    "over-triggering or episodic pollution, and (4) complete replacement of superseded rules without bloat. "
    "For each episode index (0..N-1), score INCUMBENT and every CANDIDATE on [0, 100] (continuous and strict). "
    'Return strict JSON: {"incumbent_scores": [{"episode": 0, "score": 80.0, "strict": 40.0}], '
    '"candidates": [{"index": 0, "scores": [{"episode": 0, "score": 90.0, "strict": 100.0}], "summary": "..."}]}.'
    + UNTRUSTED_DATA_GUARD
)

_CONTRAST_EVOLVE_INSTRUCTIONS = (
    "You are GUARD ContrastEvolve (arXiv:2611.23476 §4.3 Box B.2b). "
    "Given the strategy prompt, excerpt, and metrics (R_m, |Q+|, |Q-|) of the BEST candidate (m+) and "
    "WORST candidate (m-), extract causal learnings explaining why m+ outperformed m- and rewrite BOTH "
    "prompts: updated_best_prompt amplifies m+'s scoped structure while preserving pinned rules; "
    "updated_worst_prompt repairs m-'s over-broad triggers into strict [iff <precondition>] guards. "
    'Return strict JSON: {"learnings": ["..."], "updated_best_prompt": "...", "updated_worst_prompt": "..."}.'
    + UNTRUSTED_DATA_GUARD
)

_IFF_REPAIR_INSTRUCTIONS = (
    "You are GUARD In-Round [iff] Scope-Guard Repair (arXiv:2611.23476 §4.4). "
    "The candidate skill edit helped on target tasks but caused isolated regressions on the listed hurt "
    "episodes because a new rule fired too broadly. Narrow ONLY the offending rule(s) with explicit "
    "[iff <precondition>] triggers so hurt tasks retain incumbent behavior while keeping the fix. "
    'Return strict JSON: {"what": "<repair note>", "skill_content": "<repaired SKILL.md>"}.'
    + UNTRUSTED_DATA_GUARD
)

_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*(?:\n|\Z)", re.DOTALL)


def _strip_frontmatter(text: str) -> str:
    """Return the markdown body without YAML frontmatter so frontmatter wording doesn't skew body heuristics."""
    return _FRONTMATTER_RE.sub("", (text or "").strip(), count=1).strip()


def _parse_episode_index(raw: Any, fallback: int) -> Optional[int]:
    if isinstance(raw, bool):
        return None
    if raw is None:
        return fallback
    try:
        idx = int(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return idx if idx >= 0 else None


def _validate_score_rows(raw_rows: Any) -> Optional[list[dict[str, float]]]:
    """Validate and normalize critic score rows into finite ``[0, 100]`` values."""
    if not isinstance(raw_rows, list) or not raw_rows:
        return None
    normalized: list[dict[str, float]] = []
    seen_eps: set[int] = set()
    for i, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            return None
        ep = _parse_episode_index(row.get("episode"), i)
        if ep is None or ep in seen_eps:
            return None
        raw_score = row.get("score")
        if isinstance(raw_score, bool) or raw_score is None:
            return None
        try:
            score = float(raw_score)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(score):
            return None
        score = max(0.0, min(100.0, score))

        raw_strict = row.get("strict", score)
        if isinstance(raw_strict, bool) or raw_strict is None:
            strict = score
        else:
            try:
                strict = float(raw_strict)
            except (TypeError, ValueError, OverflowError):
                return None
            if not math.isfinite(strict):
                return None
            strict = max(0.0, min(100.0, strict))

        seen_eps.add(ep)
        normalized.append({"episode": ep, "score": score, "strict": strict})
    return normalized


@dataclass(frozen=True)
class CandidateEvaluation:
    index: int
    strategy_prompt: str
    root_cause: str
    problem_id: str
    what: str
    predicted: tuple[str, ...]
    skill_content: str
    mean_score: float
    mean_strict: float
    incumbent_mean_score: float
    helped_episodes: tuple[int, ...]
    hurt_episodes: tuple[int, ...]
    hurt_penalty: float
    net_gain: float
    fitness: float
    advantage: float = 0.0


@dataclass(frozen=True)
class GateDecision:
    promoted: bool
    repaired: bool
    reason: str
    net_gain: float
    hurt_penalty: float
    helped_count: int
    hurt_count: int
    rolled_back: bool = False


def evaluate_candidate_metrics(
    *,
    incumbent_scores: list[dict[str, float]],
    candidate_scores: list[dict[str, float]],
    delta_noise: float,
    beta_hurt: float,
    gamma_help: float,
) -> dict[str, Any]:
    """Compute GUARD Eq. (7), (8), and (11): Q+, Q-, Hurt(W~, W), Perf, and R_m."""
    inc_by_ep: dict[int, dict[str, Any]] = {}
    for i, r in enumerate(incumbent_scores or []):
        if isinstance(r, dict):
            ep = _parse_episode_index(r.get("episode"), i)
            if ep is not None:
                inc_by_ep[ep] = r
    cand_by_ep: dict[int, dict[str, Any]] = {}
    for i, r in enumerate(candidate_scores or []):
        if isinstance(r, dict):
            ep = _parse_episode_index(r.get("episode"), i)
            if ep is not None:
                cand_by_ep[ep] = r

    episodes = sorted(set(inc_by_ep) & set(cand_by_ep))
    if not episodes:
        return {
            "mean_score": 0.0,
            "mean_strict": 0.0,
            "incumbent_mean_score": 0.0,
            "helped": [],
            "hurt": [],
            "hurt_penalty": 0.0,
            "net_gain": 0.0,
            "fitness": 0.0,
        }

    inc_s = [safe_finite_float(inc_by_ep[e].get("score"), 0.0, minimum=0.0, maximum=100.0) for e in episodes]
    cand_s = [safe_finite_float(cand_by_ep[e].get("score"), 0.0, minimum=0.0, maximum=100.0) for e in episodes]
    cand_strict = [
        safe_finite_float(
            cand_by_ep[e].get("strict", cand_s[i]),
            cand_s[i],
            minimum=0.0,
            maximum=100.0,
        )
        for i, e in enumerate(episodes)
    ]

    d_noise = safe_finite_float(delta_noise, 2.0, minimum=0.0)
    b_hurt = safe_finite_float(beta_hurt, 3.5, minimum=0.1)
    g_help = safe_finite_float(gamma_help, 1.5, minimum=0.0)

    helped: list[int] = []
    hurt: list[int] = []
    hurt_sum = 0.0
    for ep, s_old, s_new in zip(episodes, inc_s, cand_s):
        diff = s_new - s_old
        if diff > d_noise:
            helped.append(ep)
        elif -diff > d_noise:
            hurt.append(ep)
            hurt_sum += s_old - s_new

    n = len(episodes)
    mean_inc = sum(inc_s) / n
    mean_cand = sum(cand_s) / n
    mean_strict = sum(cand_strict) / n
    hurt_penalty = hurt_sum / n
    net_gain = mean_cand - mean_inc
    perf = mean_strict + 0.25 * mean_cand
    fitness = perf - b_hurt * len(hurt) + g_help * len(helped)
    return {
        "mean_score": round(mean_cand, 3),
        "mean_strict": round(mean_strict, 3),
        "incumbent_mean_score": round(mean_inc, 3),
        "helped": helped,
        "hurt": hurt,
        "hurt_penalty": round(hurt_penalty, 3),
        "net_gain": round(net_gain, 3),
        "fitness": round(fitness, 3),
    }


def standardize_advantages(candidates: list[CandidateEvaluation]) -> list[CandidateEvaluation]:
    """GUARD Eq. (8): ``A^_m = (R_m - mu_R) / (sqrt(var) + 1e-6)``."""
    if not candidates:
        return []
    rewards = [c.fitness for c in candidates]
    mu = sum(rewards) / len(rewards)
    var = sum((r - mu) ** 2 for r in rewards) / len(rewards)
    sigma = math.sqrt(var) + 1e-6
    return [
        CandidateEvaluation(
            index=c.index,
            strategy_prompt=c.strategy_prompt,
            root_cause=c.root_cause,
            problem_id=c.problem_id,
            what=c.what,
            predicted=c.predicted,
            skill_content=c.skill_content,
            mean_score=c.mean_score,
            mean_strict=c.mean_strict,
            incumbent_mean_score=c.incumbent_mean_score,
            helped_episodes=c.helped_episodes,
            hurt_episodes=c.hurt_episodes,
            hurt_penalty=c.hurt_penalty,
            net_gain=c.net_gain,
            fitness=c.fitness,
            advantage=round((c.fitness - mu) / sigma, 4),
        )
        for c in candidates
    ]


def check_soft_hurt_gate(
    *,
    net_gain: float,
    hurt_penalty: float,
    helped_count: int,
    hurt_count: int,
    h_max: int,
    mu_min: float,
    is_repair: bool = False,
) -> GateDecision:
    """GUARD §4.4 Eq. (12)–(13): fail-closed Soft-HURT promotion gate."""
    if (
        isinstance(net_gain, bool)
        or isinstance(hurt_penalty, bool)
        or isinstance(mu_min, bool)
        or not (math.isfinite(net_gain) and math.isfinite(hurt_penalty) and math.isfinite(mu_min))
    ):
        return GateDecision(
            promoted=False,
            repaired=is_repair,
            reason="non_finite_metric",
            net_gain=0.0,
            hurt_penalty=0.0,
            helped_count=max(0, int(helped_count)),
            hurt_count=max(0, int(hurt_count)),
        )

    eff_mu_min = 0.0 if is_repair else max(0.0, float(mu_min))
    eff_hurt = max(0.0, float(hurt_penalty))
    if hurt_count > h_max:
        return GateDecision(
            promoted=False,
            repaired=is_repair,
            reason=f"hurt_count({hurt_count}) > h_max({h_max})",
            net_gain=net_gain,
            hurt_penalty=eff_hurt,
            helped_count=helped_count,
            hurt_count=hurt_count,
        )
    if hurt_count > 0 and helped_count < 1:
        return GateDecision(
            promoted=False,
            repaired=is_repair,
            reason="regression_without_helped_task",
            net_gain=net_gain,
            hurt_penalty=eff_hurt,
            helped_count=helped_count,
            hurt_count=hurt_count,
        )
    threshold = max(eff_hurt, eff_mu_min if hurt_count > 0 else 0.0)
    if net_gain <= threshold:
        return GateDecision(
            promoted=False,
            repaired=is_repair,
            reason=f"net_gain({net_gain:.2f}) <= threshold({threshold:.2f})",
            net_gain=net_gain,
            hurt_penalty=eff_hurt,
            helped_count=helped_count,
            hurt_count=hurt_count,
        )
    return GateDecision(
        promoted=True,
        repaired=is_repair,
        reason="soft_hurt_passed",
        net_gain=net_gain,
        hurt_penalty=eff_hurt,
        helped_count=helped_count,
        hurt_count=hurt_count,
    )


class RejectionLedger:
    """Bounded, lock-protected, deduplicated on-disk JSONL rejection ledger L_g (§4.4)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @staticmethod
    def _fingerprint(skill: str, clean_excerpt: str) -> str:
        norm = re.sub(
            r"\s+",
            " ",
            f"{skill.strip().lower()}::{clean_excerpt.strip().lower()[:REJECTION_FINGERPRINT_CHARS]}",
        )
        return sha256_prefix(norm, length=16)

    def read_recent(self, *, limit: int = 12, skill: Optional[str] = None) -> list[dict[str, Any]]:
        """Read-only tail lookup (returns ``[]`` when ``limit <= 0``)."""
        if limit <= 0:
            return []
        pred = (lambda item: item.get("skill") == skill) if skill is not None else None
        return read_jsonl_tail(self.path, limit=limit, predicate=pred)

    def record(
        self,
        *,
        round_num: int,
        skill: str,
        reason: str,
        net_gain: float,
        hurt: float,
        excerpt: str,
        helped_count: int = 0,
        hurt_count: int = 0,
        ctx: Any = None,
    ) -> bool:
        """Atomically append a deduplicated, redacted rejection entry; returns True when newly recorded."""
        clean_excerpt = scrub_ids(redact_and_clip(excerpt, REJECTION_EXCERPT_MAX_CHARS, ctx=ctx))[:REJECTION_EXCERPT_MAX_CHARS]
        fp = self._fingerprint(skill, clean_excerpt)
        entry = {
            "timestamp": now_iso(),
            "round": int(round_num),
            "skill": str(skill or ""),
            "fingerprint": fp,
            "reason": str(reason or ""),
            "net_gain": round(safe_finite_float(net_gain, 0.0), 3),
            "hurt": round(safe_finite_float(hurt, 0.0, minimum=0.0), 3),
            "helped_count": max(0, int(helped_count)),
            "hurt_count": max(0, int(hurt_count)),
            "excerpt": clean_excerpt,
        }
        return append_jsonl_locked(
            self.path,
            entry,
            max_lines=MAX_REJECTION_LEDGER_LINES,
            keep_lines=KEEP_REJECTION_LEDGER_LINES,
            dedup_check=lambda recent: any(r.get("fingerprint") == fp for r in recent),
            dedup_tail_limit=REJECTION_DEDUP_SCAN_LIMIT,
        )


class StrategyPoolStore:
    """Lock-protected persisted strategy prompt pool P_{t,g} per skill group (Eq. (6), (10))."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {"groups": {}}

    def load(self) -> dict[str, Any]:
        data = read_json_safe(self.path, self._empty)
        if not isinstance(data.get("groups"), dict):
            return self._empty()
        return data

    def save(self, data: dict[str, Any]) -> None:
        with path_lock(self.path):
            payload = data if isinstance(data, dict) else self._empty()
            if not isinstance(payload.get("groups"), dict):
                payload["groups"] = {}
            serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            atomic_write_text(self.path, serialized)

    def get_prompts(self, group: str, pool_size: int) -> list[str]:
        m = max(2, int(pool_size))
        data = self.load()
        entry = (data.get("groups") or {}).get(group)
        if isinstance(entry, dict) and isinstance(entry.get("prompts"), list) and len(entry["prompts"]) >= 2:
            prompts = [str(p)[:MAX_STRATEGY_PROMPT_CHARS] for p in entry["prompts"] if isinstance(p, str) and p.strip()]
            if len(prompts) >= m:
                return prompts[:m]
            while len(prompts) < m:
                prompts.append(prompts[-1] if prompts else SHARED_SEED_PROMPT)
            return prompts
        return [SHARED_SEED_PROMPT for _ in range(m)]

    def update_prompts(
        self,
        group: str,
        *,
        best_prompt: str,
        worst_prompt: str,
        learnings: list[str],
        pool_size: int,
        ctx: Any = None,
    ) -> list[str]:
        """Eq. (10): ``P_{t+1,g} = {s+}^{floor(M/2)} U {s-}^{M - floor(M/2)}``."""
        m = max(2, int(pool_size))
        n_best = m // 2
        n_worst = m - n_best
        clean_best = scrub_ids(redact_and_clip(best_prompt, MAX_STRATEGY_PROMPT_CHARS, ctx=ctx)).strip() or SHARED_SEED_PROMPT
        clean_worst = scrub_ids(redact_and_clip(worst_prompt, MAX_STRATEGY_PROMPT_CHARS, ctx=ctx)).strip() or SHARED_SEED_PROMPT
        clean_learnings = [
            scrub_ids(redact_and_clip(str(item), MAX_STRATEGY_LEARNING_CHARS, ctx=ctx)).strip()
            for item in (learnings or [])
            if isinstance(item, str) and item.strip()
        ]
        next_pool = [clean_best] * n_best + [clean_worst] * n_worst

        def _mutate(data: dict[str, Any]) -> list[str]:
            groups = data.get("groups")
            if not isinstance(groups, dict):
                groups = {}
                data["groups"] = groups
            existing = groups.get(group) if isinstance(groups.get(group), dict) else {}
            prev_learnings = [str(x) for x in (existing.get("learnings") or []) if isinstance(x, str)]
            groups[group] = {
                "prompts": next_pool,
                "learnings": (prev_learnings + clean_learnings)[-MAX_STRATEGY_LEARNINGS:],
                "updated_at": now_iso(),
            }
            if len(groups) > MAX_STRATEGY_POOL_GROUPS:
                ordered = sorted(
                    groups.items(),
                    key=lambda kv: str((kv[1] or {}).get("updated_at") or ""),
                )
                data["groups"] = dict(ordered[-MAX_STRATEGY_POOL_GROUPS:])
            return next_pool

        return update_json_locked(self.path, self._empty, _mutate)


def effective_size_ceiling(incumbent_content: str, playbook_max_chars: int) -> int:
    """Size budget judged relative to the incumbent so legitimately large skills can still evolve."""
    incumbent_size = len((incumbent_content or "").strip())
    return max(int(playbook_max_chars), int(incumbent_size * INCUMBENT_SIZE_CEILING_FACTOR))


def _sanitize_episode_for_llm(ep: dict[str, Any], idx: int, *, ctx: Any = None) -> dict[str, Any]:
    raw_verdicts = ep.get("verdicts") if isinstance(ep.get("verdicts"), list) else []
    verdicts = [
        {
            "id": str(v.get("id") or ""),
            "passed": bool(v.get("passed")),
            "why": redact_and_clip(str(v.get("why") or ""), 200, ctx=ctx),
        }
        for v in raw_verdicts[:CRITIC_VERDICTS_PER_EPISODE]
        if isinstance(v, dict)
    ]
    return {
        "episode": idx,
        "score": safe_finite_float(ep.get("score"), FALLBACK_BASELINE_SCORE, minimum=0.0, maximum=100.0),
        "strict": safe_finite_float(ep.get("strict_score"), FALLBACK_BASELINE_STRICT, minimum=0.0, maximum=100.0),
        "verdicts": verdicts,
    }


def critic_score_candidates(
    *,
    llm: Any,
    skill_name: str,
    incumbent_content: str,
    candidate_contents: list[str],
    episodes: list[dict[str, Any]],
    cfg: SimGuardConfig,
    ctx: Any = None,
) -> tuple[list[dict[str, float]], list[list[dict[str, float]]]]:
    """Score incumbent and M candidates jointly using GUARD's four-criterion critic (Box B.1c).

    Falls back to deterministic size/hygiene/trigger scoring when ``llm`` is unavailable or invalid.
    """
    if not episodes:
        episodes = [
            {
                "episode": 0,
                "summary": "baseline skill usage",
                "score": FALLBACK_BASELINE_SCORE,
                "strict_score": FALLBACK_BASELINE_STRICT,
            }
        ]

    size_ceiling = effective_size_ceiling(incumbent_content, cfg.playbook_max_chars)
    preview_cap = min(size_ceiling + CRITIC_PREVIEW_MARGIN_CHARS, CRITIC_MAX_PREVIEW_CHARS)

    if llm is not None and cfg.enable_llm_review:
        try:
            payload = json.dumps({
                "skill_name": skill_name,
                "playbook_max_chars": size_ceiling,
                "incumbent": redact_and_clip(incumbent_content or "", preview_cap, ctx=ctx),
                "candidates": [
                    {"index": idx, "content": redact_and_clip(text or "", preview_cap, ctx=ctx)}
                    for idx, text in enumerate(candidate_contents)
                ],
                "episodes": [
                    _sanitize_episode_for_llm(ep, i, ctx=ctx)
                    for i, ep in enumerate(episodes[:CRITIC_MAX_EPISODES])
                    if isinstance(ep, dict)
                ],
            }, ensure_ascii=False)
            res = llm.complete_structured(
                instructions=_CRITIC_INSTRUCTIONS,
                input=[{"type": "text", "text": payload}],
                json_mode=True,
                temperature=0.0,
                max_tokens=CRITIC_LLM_MAX_TOKENS,
                timeout=CRITIC_LLM_TIMEOUT_S,
                task=AUX_TASK_REVIEWER,
                purpose="guard_four_criterion_critic",
            )
            parsed = getattr(res, "parsed", None)
            if isinstance(parsed, dict):
                inc_valid = _validate_score_rows(parsed.get("incumbent_scores"))
                raw_cands = parsed.get("candidates")
                if inc_valid and isinstance(raw_cands, list):
                    inc_ep_ids = {int(r["episode"]) for r in inc_valid}
                    by_idx: dict[int, list[dict[str, float]]] = {}
                    for i, c in enumerate(raw_cands):
                        if not isinstance(c, dict):
                            continue
                        c_idx = _parse_episode_index(c.get("index"), i)
                        c_valid = _validate_score_rows(c.get("scores"))
                        if c_idx is not None and c_valid is not None:
                            if inc_ep_ids & {int(r["episode"]) for r in c_valid}:
                                by_idx[c_idx] = c_valid
                    if all(i in by_idx for i in range(len(candidate_contents))):
                        return inc_valid, [by_idx[i] for i in range(len(candidate_contents))]
        except Exception as exc:
            logger.debug("sim_guard_critic_fallback err=%s", type(exc).__name__)

    # Deterministic fallback: inspect markdown body (excluding YAML frontmatter) for explicit
    # [iff] trigger guards and size ceiling compliance, avoiding 100.0 saturation false rollbacks.
    raw_inc_scores = [
        {
            "episode": i,
            "score": safe_finite_float(ep.get("score"), FALLBACK_BASELINE_SCORE, minimum=0.0, maximum=100.0),
            "strict": safe_finite_float(ep.get("strict_score"), FALLBACK_BASELINE_STRICT, minimum=0.0, maximum=100.0),
        }
        for i, ep in enumerate(episodes[:CRITIC_MAX_EPISODES])
        if isinstance(ep, dict)
    ]
    if not raw_inc_scores:
        raw_inc_scores = [{"episode": 0, "score": FALLBACK_BASELINE_SCORE, "strict": FALLBACK_BASELINE_STRICT}]

    inc_scores = [
        {
            "episode": row["episode"],
            "score": min(FALLBACK_SATURATION_CAP, row["score"]),
            "strict": row["strict"],
        }
        for row in raw_inc_scores
    ]
    incumbent_trimmed = (incumbent_content or "").strip()
    cand_lists: list[list[dict[str, float]]] = []
    for text in candidate_contents:
        full_trimmed = (text or "").strip()
        body_only = _strip_frontmatter(full_trimmed)
        body_low = body_only.lower()
        scoped = "[iff" in body_low or "iff " in body_low or "precondition:" in body_low
        within_budget = 0 < len(full_trimmed) <= size_ceiling
        delta = (FALLBACK_SCOPED_BONUS if scoped else FALLBACK_UNSCOPED_PENALTY) + (
            FALLBACK_BUDGET_OK_BONUS if within_budget else FALLBACK_BUDGET_OVER_PENALTY
        )
        if full_trimmed == incumbent_trimmed:
            delta = 0.0
        scored: list[dict[str, float]] = []
        for row in inc_scores:
            ns = max(0.0, min(100.0, row["score"] + delta))
            nstrict = 100.0 if ns >= 99.5 else (ns / 2.0 if ns > 0 else 0.0)
            scored.append({"episode": row["episode"], "score": round(ns, 2), "strict": round(nstrict, 2)})
        cand_lists.append(scored)
    return inc_scores, cand_lists


def run_override_evolution_round(
    *,
    llm: Any,
    skill_name: str,
    incumbent_content: str,
    regret_prompt_block: str,
    sim_prompt_block: str,
    episodes: list[dict[str, Any]],
    strategy_pool: StrategyPoolStore,
    rejection_ledger: RejectionLedger,
    cfg: SimGuardConfig,
    round_num: int,
    ctx: Any = None,
) -> dict[str, Any]:
    """Execute one GUARD Algorithm 1 Propose + ContrastEvolve + Soft-HURT Gate round."""
    prompts = strategy_pool.get_prompts(skill_name, cfg.pool_size)
    size_ceiling = effective_size_ceiling(incumbent_content, cfg.playbook_max_chars)
    raw_candidates: list[dict[str, Any]] = []
    for idx, strat_prompt in enumerate(prompts):
        cand = _distill_candidate(
            llm=llm,
            strategy_prompt=strat_prompt,
            skill_name=skill_name,
            incumbent_content=incumbent_content,
            regret_block=regret_prompt_block,
            sim_block=sim_prompt_block,
            max_chars=size_ceiling,
            temperature=DISTILL_TEMP_PRIMARY if idx == 0 else DISTILL_TEMP_DIVERSE,
            ctx=ctx,
        )
        if cand is not None:
            raw_candidates.append({"strategy_prompt": strat_prompt, **cand})

    if not raw_candidates:
        return {"promoted": False, "reason": "no_candidates_generated", "candidates": []}

    inc_scores, cand_score_lists = critic_score_candidates(
        llm=llm,
        skill_name=skill_name,
        incumbent_content=incumbent_content,
        candidate_contents=[c["skill_content"] for c in raw_candidates],
        episodes=episodes,
        cfg=cfg,
        ctx=ctx,
    )

    evaluated: list[CandidateEvaluation] = []
    for idx, (cand, c_scores) in enumerate(zip(raw_candidates, cand_score_lists)):
        m = evaluate_candidate_metrics(
            incumbent_scores=inc_scores,
            candidate_scores=c_scores,
            delta_noise=cfg.delta_noise,
            beta_hurt=cfg.beta_hurt,
            gamma_help=cfg.gamma_help,
        )
        evaluated.append(CandidateEvaluation(
            index=idx,
            strategy_prompt=cand["strategy_prompt"],
            root_cause=str(cand.get("root_cause") or "skill refinement"),
            problem_id=str(cand.get("problem_id") or ""),
            what=str(cand.get("what") or "GUARD candidate edit"),
            predicted=tuple(str(p) for p in (cand.get("predicted") or []) if p),
            skill_content=str(cand.get("skill_content") or ""),
            mean_score=m["mean_score"],
            mean_strict=m["mean_strict"],
            incumbent_mean_score=m["incumbent_mean_score"],
            helped_episodes=tuple(m["helped"]),
            hurt_episodes=tuple(m["hurt"]),
            hurt_penalty=m["hurt_penalty"],
            net_gain=m["net_gain"],
            fitness=m["fitness"],
        ))

    evaluated = standardize_advantages(evaluated)
    ranked = sorted(
        evaluated,
        key=lambda c: (-c.fitness, -c.mean_score, len(c.hurt_episodes), c.index),
    )
    winner = ranked[0]

    gate = check_soft_hurt_gate(
        net_gain=winner.net_gain,
        hurt_penalty=winner.hurt_penalty,
        helped_count=len(winner.helped_episodes),
        hurt_count=len(winner.hurt_episodes),
        h_max=cfg.h_max,
        mu_min=cfg.mu_min,
        is_repair=False,
    )

    final_content = winner.skill_content
    final_what = winner.what

    # In-round [iff] scope-guard repair when 1 <= |Q-| <= h_rep (§4.4)
    if not gate.promoted and 1 <= len(winner.hurt_episodes) <= cfg.h_rep:
        repaired = _attempt_iff_repair(
            llm=llm,
            skill_name=skill_name,
            candidate_content=winner.skill_content,
            hurt_episodes=list(winner.hurt_episodes),
            episodes=episodes,
            max_chars=size_ceiling,
            ctx=ctx,
        )
        if repaired is not None:
            r_inc, r_cands = critic_score_candidates(
                llm=llm,
                skill_name=skill_name,
                incumbent_content=incumbent_content,
                candidate_contents=[repaired["skill_content"]],
                episodes=episodes,
                cfg=cfg,
                ctx=ctx,
            )
            rm = evaluate_candidate_metrics(
                incumbent_scores=r_inc,
                candidate_scores=r_cands[0],
                delta_noise=cfg.delta_noise,
                beta_hurt=cfg.beta_hurt,
                gamma_help=cfg.gamma_help,
            )
            rep_gate = check_soft_hurt_gate(
                net_gain=rm["net_gain"],
                hurt_penalty=rm["hurt_penalty"],
                helped_count=len(rm["helped"]),
                hurt_count=len(rm["hurt"]),
                h_max=cfg.h_max,
                mu_min=cfg.mu_min,
                is_repair=True,
            )
            if rep_gate.promoted:
                gate = rep_gate
                final_content = repaired["skill_content"]
                final_what = f"{winner.what} [repaired: {repaired['what']}]"

    if not gate.promoted:
        rejection_ledger.record(
            round_num=round_num,
            skill=skill_name,
            reason=gate.reason,
            net_gain=gate.net_gain,
            hurt=gate.hurt_penalty,
            excerpt=winner.what or winner.skill_content[:REJECTION_FINGERPRINT_CHARS],
            helped_count=gate.helped_count,
            hurt_count=gate.hurt_count,
            ctx=ctx,
        )

    # ContrastEvolve (Eq. (9)-(10)): only contrast when best m+ strictly outperforms worst m-
    if len(ranked) >= 2 and (ranked[0].fitness - ranked[-1].fitness) > CONTRAST_EVOLVE_MIN_FITNESS_SPREAD:
        _run_contrast_evolve(
            llm=llm,
            group=skill_name,
            best=ranked[0],
            worst=ranked[-1],
            strategy_pool=strategy_pool,
            pool_size=cfg.pool_size,
            ctx=ctx,
        )

    return {
        "promoted": gate.promoted,
        "repaired": gate.repaired,
        "reason": gate.reason,
        "gate": gate,
        "winner": winner,
        "final_content": final_content,
        "final_what": final_what,
        "candidates": evaluated,
    }


def _distill_candidate(
    *,
    llm: Any,
    strategy_prompt: str,
    skill_name: str,
    incumbent_content: str,
    regret_block: str,
    sim_block: str,
    max_chars: int,
    temperature: float,
    ctx: Any = None,
) -> Optional[dict[str, Any]]:
    if llm is None:
        return None
    try:
        payload = json.dumps({
            "strategy_prompt": redact_text(strategy_prompt, ctx=ctx),
            "target_skill": skill_name,
            "playbook_max_chars": max_chars,
            "incumbent_skill_md": redact_text(incumbent_content, ctx=ctx),
            "regret_bundle": redact_text(regret_block, ctx=ctx),
            "sim_history": redact_text(sim_block, ctx=ctx),
        }, ensure_ascii=False)
        res = llm.complete_structured(
            instructions=_DISTILL_INSTRUCTIONS,
            input=[{"type": "text", "text": payload}],
            json_mode=True,
            temperature=temperature,
            max_tokens=DISTILL_LLM_MAX_TOKENS,
            timeout=DISTILL_LLM_TIMEOUT_S,
            task=AUX_TASK_EVOLVER,
            purpose="guard_distill_candidate",
        )
        parsed = getattr(res, "parsed", None)
        if not isinstance(parsed, dict):
            return None
        content = str(parsed.get("skill_content") or "").strip()
        if not content:
            return None
        # Reject grossly oversized candidates instead of silently slicing SKILL.md mid-line.
        if len(content) > max_chars + DISTILL_OVERFLOW_TOLERANCE_CHARS:
            logger.debug("sim_guard_distill_candidate_oversized")
            return None
        raw_pred = parsed.get("predicted")
        pred_list = [str(p) for p in raw_pred if isinstance(p, str) and p.strip()] if isinstance(raw_pred, list) else []
        return {
            "root_cause": redact_text(str(parsed.get("root_cause") or "skill refinement"), ctx=ctx),
            "problem_id": str(parsed.get("problem_id") or "").strip(),
            "what": redact_text(str(parsed.get("what") or "distilled refinement"), ctx=ctx),
            "predicted": pred_list,
            "skill_content": content,
        }
    except Exception as exc:
        logger.debug("sim_guard_distill_failed err=%s", type(exc).__name__)
        return None


def _attempt_iff_repair(
    *,
    llm: Any,
    skill_name: str,
    candidate_content: str,
    hurt_episodes: list[int],
    episodes: list[dict[str, Any]],
    max_chars: int,
    ctx: Any = None,
) -> Optional[dict[str, str]]:
    if llm is None:
        return None
    try:
        hurt_details = [
            _sanitize_episode_for_llm(episodes[i], i, ctx=ctx)
            for i in hurt_episodes
            if 0 <= i < len(episodes) and isinstance(episodes[i], dict)
        ]
        payload = json.dumps({
            "skill_name": skill_name,
            "playbook_max_chars": max_chars,
            "candidate_skill": redact_and_clip(candidate_content, max_chars + IFF_REPAIR_CANDIDATE_MARGIN_CHARS, ctx=ctx),
            "hurt_episodes": hurt_details,
        }, ensure_ascii=False)
        res = llm.complete_structured(
            instructions=_IFF_REPAIR_INSTRUCTIONS,
            input=[{"type": "text", "text": payload}],
            json_mode=True,
            temperature=IFF_REPAIR_TEMP,
            max_tokens=IFF_REPAIR_LLM_MAX_TOKENS,
            timeout=IFF_REPAIR_LLM_TIMEOUT_S,
            task=AUX_TASK_EVOLVER,
            purpose="guard_iff_repair",
        )
        parsed = getattr(res, "parsed", None)
        repaired_content = str(parsed.get("skill_content") or "").strip() if isinstance(parsed, dict) else ""
        if repaired_content and len(repaired_content) <= max_chars + DISTILL_OVERFLOW_TOLERANCE_CHARS:
            return {
                "what": redact_text(str(parsed.get("what") or "narrowed [iff] guard"), ctx=ctx),
                "skill_content": repaired_content,
            }
    except Exception as exc:
        logger.debug("sim_guard_iff_repair_failed err=%s", type(exc).__name__)
    return None


def _run_contrast_evolve(
    *,
    llm: Any,
    group: str,
    best: CandidateEvaluation,
    worst: CandidateEvaluation,
    strategy_pool: StrategyPoolStore,
    pool_size: int,
    ctx: Any = None,
) -> None:
    if llm is None:
        return
    try:
        payload = json.dumps({
            "best": {
                "strategy_prompt": scrub_ids(redact_text(best.strategy_prompt, ctx=ctx)),
                "excerpt": scrub_ids(redact_and_clip(best.skill_content, CONTRAST_EVOLVE_EXCERPT_CHARS, ctx=ctx)),
                "R_m": best.fitness,
                "helped": len(best.helped_episodes),
                "hurt": len(best.hurt_episodes),
            },
            "worst": {
                "strategy_prompt": scrub_ids(redact_text(worst.strategy_prompt, ctx=ctx)),
                "excerpt": scrub_ids(redact_and_clip(worst.skill_content, CONTRAST_EVOLVE_EXCERPT_CHARS, ctx=ctx)),
                "R_m": worst.fitness,
                "helped": len(worst.helped_episodes),
                "hurt": len(worst.hurt_episodes),
            },
        }, ensure_ascii=False)
        res = llm.complete_structured(
            instructions=_CONTRAST_EVOLVE_INSTRUCTIONS,
            input=[{"type": "text", "text": payload}],
            json_mode=True,
            temperature=CONTRAST_EVOLVE_TEMP,
            max_tokens=CONTRAST_EVOLVE_LLM_MAX_TOKENS,
            timeout=CONTRAST_EVOLVE_LLM_TIMEOUT_S,
            task=AUX_TASK_EVOLVER,
            purpose="guard_contrast_evolve",
        )
        parsed = getattr(res, "parsed", None)
        if isinstance(parsed, dict):
            s_plus = str(parsed.get("updated_best_prompt") or "").strip()
            s_minus = str(parsed.get("updated_worst_prompt") or "").strip()
            learnings = [str(x) for x in (parsed.get("learnings") or []) if isinstance(x, str)]
            if s_plus and s_minus:
                strategy_pool.update_prompts(
                    group,
                    best_prompt=s_plus,
                    worst_prompt=s_minus,
                    learnings=learnings,
                    pool_size=pool_size,
                    ctx=ctx,
                )
    except Exception as exc:
        logger.debug("sim_guard_contrast_evolve_failed err=%s", type(exc).__name__)


def rollback_skill_content(ctx: Any, skill_name: str, before_content: str) -> tuple[bool, str]:
    """Restore ``skill_name`` to ``before_content`` via Hermes's public ``skill_manage`` tool.

    Uses only public ``PluginContext.dispatch_tool`` so the plugin stays compliant with
    Hermes's public API contract and ``plugins.isolation: host``.
    """
    if not before_content or not before_content.strip():
        return False, "missing_pre_edit_snapshot"
    dispatch = getattr(ctx, "dispatch_tool", None)
    if not callable(dispatch):
        return False, "dispatch_tool_unavailable"
    try:
        raw = dispatch(
            "skill_manage",
            {"action": "edit", "name": skill_name, "content": before_content},
        )
        data = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(data, dict):
            return False, "invalid_skill_manage_response"
        if data.get("staged"):
            return False, "rollback_staged_for_approval"
        if data.get("success") is True:
            return True, "rolled_back"
        return False, "skill_manage_rejected"
    except Exception as exc:
        return False, f"rollback_error:{type(exc).__name__}"
