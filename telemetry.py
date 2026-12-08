"""Rolling Pre/Post Attribution Engine & Lock-Protected Telemetry Store.

Persists typed JSONL events under ``<plugin_data_dir>/telemetry.jsonl`` and computes
rolling Pre/Post attribution across the **5 core quantitative metrics** for any rolling
window size ``W`` (default 20 eligible turns before/after each promoted skill edit):

  1. Checklist Obedience & Strict Pass Rate (Delta S_bar, Delta S_strict_bar)
  2. Directional Regret & Soft-HURT Gate Health (mean Delta_hurt, hurt/help ratio,
     accept / repair / reject / rollback rates)
  3. SIM Prediction Calibration & Transfer Retention (predicted->fixed precision,
     diagnosis reuse rate, cross-model/cross-domain retention delta)
  4. Execution Efficiency Delta (Pre vs Post tokens/turn, cache-read ratio, tool iters/turn)
  5. Skill Hygiene & Reuse (reuse_after_patch rate, skill byte-size vs B_W compliance,
     churn/rollback ratio)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

try:
    from .constants import (
        DEFAULT_ATTRIBUTION_WINDOW,
        DEFAULT_PLAYBOOK_MAX_CHARS,
        KEEP_TELEMETRY_EVENTS,
        MAX_PRESERVED_EPOCH_EVENTS,
        MAX_TELEMETRY_EVENTS,
        PRESERVED_TELEMETRY_EVENT_TYPES,
        REPORT_MAX_EPOCHS,
        TRANSFER_CONTIGUOUS_WINDOW,
    )
    from .storage import append_jsonl_locked, now_iso, read_jsonl_tail, safe_finite_float
except ImportError:
    from constants import (
        DEFAULT_ATTRIBUTION_WINDOW,
        DEFAULT_PLAYBOOK_MAX_CHARS,
        KEEP_TELEMETRY_EVENTS,
        MAX_PRESERVED_EPOCH_EVENTS,
        MAX_TELEMETRY_EVENTS,
        PRESERVED_TELEMETRY_EVENT_TYPES,
        REPORT_MAX_EPOCHS,
        TRANSFER_CONTIGUOUS_WINDOW,
    )
    from storage import append_jsonl_locked, now_iso, read_jsonl_tail, safe_finite_float


def _safe_mean(values: list[float]) -> Optional[float]:
    return round(sum(values) / len(values), 3) if values else None


def _delta(post: Optional[float], pre: Optional[float]) -> Optional[float]:
    if post is None or pre is None:
        return None
    return round(post - pre, 3)


def _pct_delta(post: Optional[float], pre: Optional[float]) -> Optional[float]:
    if post is None or pre is None or pre == 0:
        return None
    return round(100.0 * (post - pre) / pre, 2)


class TelemetryStore:
    """Process- and thread-safe bounded JSONL telemetry store with O(limit) tail reads."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        record = {
            "ts": now_iso(),
            "event": event_type,
            **payload,
        }
        append_jsonl_locked(
            self.path,
            record,
            max_lines=MAX_TELEMETRY_EVENTS,
            keep_lines=KEEP_TELEMETRY_EVENTS,
            preserve_predicate=lambda obj: obj.get("event") in PRESERVED_TELEMETRY_EVENT_TYPES,
            max_preserved=MAX_PRESERVED_EPOCH_EVENTS,
        )
        return record

    def read_events(
        self,
        *,
        event_type: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Read events (read-only; uses O(limit) reverse chunk scanning when ``limit`` is set)."""
        if limit is not None and limit <= 0:
            return []
        pred = (lambda obj: obj.get("event") == event_type) if event_type is not None else None
        return read_jsonl_tail(self.path, limit=limit, predicate=pred)


def compute_rolling_attribution(
    events: list[dict[str, Any]],
    *,
    sim_stats: Optional[dict[str, Any]] = None,
    window: int = DEFAULT_ATTRIBUTION_WINDOW,
    skill_filter: Optional[str] = None,
    playbook_max_chars: int = DEFAULT_PLAYBOOK_MAX_CHARS,
) -> dict[str, Any]:
    """Compute rolling Pre vs Post attribution across all 5 core quantitative metrics."""
    window = max(1, int(window))

    turns: list[tuple[int, dict[str, Any]]] = []
    epochs: list[tuple[int, dict[str, Any]]] = []
    gates: list[dict[str, Any]] = []
    skill_events: list[dict[str, Any]] = []
    curator_runs: list[dict[str, Any]] = []

    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            continue
        etype = ev.get("event")
        if etype == "turn_graded":
            if skill_filter:
                loaded = set(ev.get("skills_loaded") or [])
                if skill_filter not in loaded:
                    continue
            turns.append((idx, ev))
        elif etype == "skill_edit_epoch":
            if skill_filter:
                touched = set(ev.get("skills") or [])
                if skill_filter not in touched:
                    continue
            epochs.append((idx, ev))
        elif etype == "gate_decision":
            if skill_filter and ev.get("skill") != skill_filter:
                continue
            gates.append(ev)
        elif etype == "skill_lifecycle":
            if skill_filter and ev.get("skill_name") != skill_filter:
                continue
            skill_events.append(ev)
        elif etype == "curator_run":
            curator_runs.append(ev)

    # Per-epoch Pre/Post slices bounded against adjacent epochs on overlapping skills.
    # Only paired epochs (both pre_n > 0 and post_n > 0) contribute to aggregate Pre vs Post deltas.
    epoch_attributions: list[dict[str, Any]] = []
    all_pre_scores: list[float] = []
    all_post_scores: list[float] = []
    all_pre_strict: list[float] = []
    all_post_strict: list[float] = []
    all_pre_tokens: list[float] = []
    all_post_tokens: list[float] = []
    all_pre_iters: list[float] = []
    all_post_iters: list[float] = []
    all_pre_cache: list[float] = []
    all_post_cache: list[float] = []

    for ep_pos, (ep_idx, ep) in enumerate(epochs):
        ep_skills = set(ep.get("skills") or [])
        if ep_skills:
            scoped_turns = [
                (t_idx, t)
                for t_idx, t in turns
                if bool(set(t.get("skills_loaded") or []) & ep_skills)
            ]
        else:
            scoped_turns = turns

        # Prevent adjacent edit epochs on the same skill from double-counting overlapping turns.
        prev_bound = -1
        for prev_idx, prev_ep in reversed(epochs[:ep_pos]):
            prev_skills = set(prev_ep.get("skills") or [])
            if not ep_skills or not prev_skills or (ep_skills & prev_skills):
                prev_bound = prev_idx
                break
        next_bound: Optional[int] = None
        for next_idx, next_ep in epochs[ep_pos + 1 :]:
            next_skills = set(next_ep.get("skills") or [])
            if not ep_skills or not next_skills or (ep_skills & next_skills):
                next_bound = next_idx
                break

        pre_slice = [t for t_idx, t in scoped_turns if prev_bound < t_idx < ep_idx][-window:]
        post_slice = [
            t for t_idx, t in scoped_turns
            if t_idx > ep_idx and (next_bound is None or t_idx < next_bound)
        ][:window]

        pre_s = [safe_finite_float(t.get("score"), 0.0) for t in pre_slice]
        post_s = [safe_finite_float(t.get("score"), 0.0) for t in post_slice]
        pre_st = [safe_finite_float(t.get("strict_score"), 0.0) for t in pre_slice]
        post_st = [safe_finite_float(t.get("strict_score"), 0.0) for t in post_slice]
        pre_tok = [safe_finite_float(t.get("total_tokens"), 0.0) for t in pre_slice if t.get("total_tokens") is not None]
        post_tok = [safe_finite_float(t.get("total_tokens"), 0.0) for t in post_slice if t.get("total_tokens") is not None]
        pre_it = [safe_finite_float(t.get("tool_iterations"), 0.0) for t in pre_slice]
        post_it = [safe_finite_float(t.get("tool_iterations"), 0.0) for t in post_slice]
        pre_cr = [safe_finite_float(t["cache_read_ratio"], 0.0) for t in pre_slice if t.get("cache_read_ratio") is not None]
        post_cr = [safe_finite_float(t["cache_read_ratio"], 0.0) for t in post_slice if t.get("cache_read_ratio") is not None]

        if pre_slice and post_slice:
            all_pre_scores.extend(pre_s)
            all_post_scores.extend(post_s)
            all_pre_strict.extend(pre_st)
            all_post_strict.extend(post_st)
            all_pre_tokens.extend(pre_tok)
            all_post_tokens.extend(post_tok)
            all_pre_iters.extend(pre_it)
            all_post_iters.extend(post_it)
            all_pre_cache.extend(pre_cr)
            all_post_cache.extend(post_cr)

        epoch_attributions.append({
            "ts": ep.get("ts"),
            "round": ep.get("round"),
            "skills": list(ep.get("skills") or []),
            "mode": ep.get("mode", ""),
            "problem_id": ep.get("problem_id", ""),
            "pre_n": len(pre_slice),
            "post_n": len(post_slice),
            "pre_score": _safe_mean(pre_s),
            "post_score": _safe_mean(post_s),
            "delta_score": _delta(_safe_mean(post_s), _safe_mean(pre_s)),
            "pre_strict": _safe_mean(pre_st),
            "post_strict": _safe_mean(post_st),
            "delta_strict": _delta(_safe_mean(post_st), _safe_mean(pre_st)),
            "delta_tokens_pct": _pct_delta(_safe_mean(post_tok), _safe_mean(pre_tok)),
            "delta_iters": _delta(_safe_mean(post_it), _safe_mean(pre_it)),
        })

    # If no edit epochs yet, compare first half vs second half of the rolling window as baseline trend.
    if not epochs and len(turns) >= 2:
        recent = [t for _, t in turns[-2 * window :]]
        mid = len(recent) // 2
        pre_half, post_half = recent[:mid], recent[mid:]
        all_pre_scores = [safe_finite_float(t.get("score"), 0.0) for t in pre_half]
        all_post_scores = [safe_finite_float(t.get("score"), 0.0) for t in post_half]
        all_pre_strict = [safe_finite_float(t.get("strict_score"), 0.0) for t in pre_half]
        all_post_strict = [safe_finite_float(t.get("strict_score"), 0.0) for t in post_half]
        all_pre_tokens = [safe_finite_float(t.get("total_tokens"), 0.0) for t in pre_half if t.get("total_tokens") is not None]
        all_post_tokens = [safe_finite_float(t.get("total_tokens"), 0.0) for t in post_half if t.get("total_tokens") is not None]
        all_pre_iters = [safe_finite_float(t.get("tool_iterations"), 0.0) for t in pre_half]
        all_post_iters = [safe_finite_float(t.get("tool_iterations"), 0.0) for t in post_half]
        all_pre_cache = [safe_finite_float(t["cache_read_ratio"], 0.0) for t in pre_half if t.get("cache_read_ratio") is not None]
        all_post_cache = [safe_finite_float(t["cache_read_ratio"], 0.0) for t in post_half if t.get("cache_read_ratio") is not None]

    # --- Metric 1: Checklist Obedience & Strict Pass Rate ---
    overall_scores = [safe_finite_float(t.get("score"), 0.0) for _, t in turns]
    overall_strict = [safe_finite_float(t.get("strict_score"), 0.0) for _, t in turns]
    pre_s_mean, post_s_mean = _safe_mean(all_pre_scores), _safe_mean(all_post_scores)
    pre_st_mean, post_st_mean = _safe_mean(all_pre_strict), _safe_mean(all_post_strict)
    metric_1 = {
        "name": "Checklist Obedience & Strict Pass Rate",
        "turns_graded": len(turns),
        "overall_score": _safe_mean(overall_scores),
        "overall_strict": _safe_mean(overall_strict),
        "pre_score": pre_s_mean,
        "post_score": post_s_mean,
        "delta_score": _delta(post_s_mean, pre_s_mean),
        "pre_strict": pre_st_mean,
        "post_strict": post_st_mean,
        "delta_strict": _delta(post_st_mean, pre_st_mean),
    }

    # --- Metric 2: Directional Regret & Soft-HURT Gate Health ---
    gate_total = len(gates)
    gate_promoted = sum(1 for g in gates if g.get("promoted"))
    gate_repaired = sum(1 for g in gates if g.get("repaired"))
    gate_rejected = gate_total - gate_promoted
    gate_rollbacks = sum(1 for g in gates if g.get("rolled_back"))
    total_hurt_ep = sum(max(0, int(g.get("hurt_count") or 0)) for g in gates)
    total_help_ep = sum(max(0, int(g.get("helped_count") or 0)) for g in gates)
    hurt_penalties = [safe_finite_float(g.get("hurt_penalty"), 0.0, minimum=0.0) for g in gates]
    delta_hurts = [
        safe_finite_float(t["mean_delta_hurt"], 0.0, minimum=0.0)
        for _, t in turns
        if t.get("mean_delta_hurt") is not None
    ]
    if total_help_ep > 0:
        hurt_to_help_ratio: Optional[float] = round(total_hurt_ep / total_help_ep, 4)
    elif total_hurt_ep == 0:
        hurt_to_help_ratio = 0.0
    else:
        hurt_to_help_ratio = None

    metric_2 = {
        "name": "Directional Regret & Soft-HURT Gate Health",
        "gate_evaluations": gate_total,
        "promoted": gate_promoted,
        "repaired": gate_repaired,
        "rejected": gate_rejected,
        "rollbacks": gate_rollbacks,
        "accept_rate": round(gate_promoted / gate_total, 4) if gate_total else None,
        "rollback_rate": round(gate_rollbacks / gate_total, 4) if gate_total else None,
        "mean_hurt_penalty": _safe_mean(hurt_penalties),
        "mean_delta_hurt": _safe_mean(delta_hurts),
        "hurt_to_help_ratio": hurt_to_help_ratio,
        "total_hurt_episodes": total_hurt_ep,
        "total_helped_episodes": total_help_ep,
    }

    # --- Metric 3: SIM Prediction Calibration & Transfer Retention ---
    cross_model_delta = _compute_transfer_retention_delta([t for _, t in turns], key="model")
    cross_domain_delta = _compute_transfer_retention_delta([t for _, t in turns], key="platform")
    sim_data = dict(sim_stats or {})
    metric_3 = {
        "name": "SIM Prediction Calibration & Transfer Retention",
        "problem_count": sim_data.get("problem_count", 0),
        "attempt_count": sim_data.get("attempt_count", 0),
        "prediction_precision": sim_data.get("prediction_precision"),
        "diagnosis_reuse_rate": sim_data.get("diagnosis_reuse_rate", 0.0),
        "cross_model_continuations": sim_data.get("cross_model_continuations", 0),
        "cross_model_retention_delta": cross_model_delta,
        "cross_domain_retention_delta": cross_domain_delta,
        "models_seen": sim_data.get("models_seen", []),
    }

    # --- Metric 4: Execution Efficiency Delta ---
    pre_tok_mean, post_tok_mean = _safe_mean(all_pre_tokens), _safe_mean(all_post_tokens)
    pre_it_mean, post_it_mean = _safe_mean(all_pre_iters), _safe_mean(all_post_iters)
    pre_cr_mean, post_cr_mean = _safe_mean(all_pre_cache), _safe_mean(all_post_cache)
    metric_4 = {
        "name": "Execution Efficiency Delta",
        "pre_tokens_per_turn": pre_tok_mean,
        "post_tokens_per_turn": post_tok_mean,
        "delta_tokens_pct": _pct_delta(post_tok_mean, pre_tok_mean),
        "pre_cache_read_ratio": pre_cr_mean,
        "post_cache_read_ratio": post_cr_mean,
        "delta_cache_read_ratio": _delta(post_cr_mean, pre_cr_mean),
        "pre_tool_iters": pre_it_mean,
        "post_tool_iters": post_it_mean,
        "delta_tool_iters": _delta(post_it_mean, pre_it_mean),
    }

    # --- Metric 5: Skill Hygiene & Reuse ---
    loaded_events = [e for e in skill_events if e.get("action") == "loaded"]
    reuse_after_patch_hits = sum(1 for e in loaded_events if e.get("reuse_after_patch"))
    patch_events = [
        e
        for e in skill_events
        if e.get("action") in {"patched", "patch", "created", "create", "edited", "edit"}
        and not e.get("internal_rollback")
    ]
    sizes = [
        int(ep["skill_chars"])
        for _, ep in epochs
        if isinstance(ep.get("skill_chars"), int) and not isinstance(ep.get("skill_chars"), bool)
    ]
    within_budget = sum(1 for sz in sizes if sz <= playbook_max_chars)
    total_mutations = max(len(epochs) + gate_rollbacks, len(patch_events), gate_total)
    metric_5 = {
        "name": "Skill Hygiene & Reuse",
        "skill_loads": len(loaded_events),
        "reuse_after_patch_hits": reuse_after_patch_hits,
        "reuse_after_patch_rate": round(reuse_after_patch_hits / len(loaded_events), 4) if loaded_events else None,
        "edit_epochs": len(epochs),
        "mean_skill_chars": _safe_mean([float(s) for s in sizes]),
        "budget_compliance_rate": round(within_budget / len(sizes), 4) if sizes else None,
        "playbook_max_chars": playbook_max_chars,
        "churn_rollback_ratio": round(gate_rollbacks / total_mutations, 4) if total_mutations > 0 else 0.0,
        "curator_runs_observed": len(curator_runs),
    }

    return {
        "generated_at": now_iso(),
        "window": window,
        "skill_filter": skill_filter,
        "event_count": len(events),
        "metrics": {
            "1_checklist_obedience": metric_1,
            "2_directional_regret_gate": metric_2,
            "3_sim_calibration_transfer": metric_3,
            "4_execution_efficiency": metric_4,
            "5_skill_hygiene_reuse": metric_5,
        },
        "epochs": epoch_attributions[-REPORT_MAX_EPOCHS:],
    }


def _compute_transfer_retention_delta(turns: list[dict[str, Any]], *, key: str) -> Optional[float]:
    """Mean score delta across contiguous runs where ``key`` (model or platform) changed."""
    deltas: list[float] = []
    prev_val: Optional[str] = None
    prev_scores: list[float] = []
    for idx, t in enumerate(turns):
        val = str(t.get(key) or "").strip()
        if not val:
            continue
        score = safe_finite_float(t.get("score"), 0.0)
        if prev_val is None:
            prev_val = val
            prev_scores = [score]
            continue
        if val != prev_val and prev_scores:
            next_scores: list[float] = []
            for nxt in turns[idx : idx + TRANSFER_CONTIGUOUS_WINDOW]:
                nxt_val = str(nxt.get(key) or "").strip()
                if nxt_val != val:
                    break
                next_scores.append(safe_finite_float(nxt.get("score"), 0.0))
            if next_scores:
                prev_tail = prev_scores[-TRANSFER_CONTIGUOUS_WINDOW:]
                deltas.append((sum(next_scores) / len(next_scores)) - (sum(prev_tail) / len(prev_tail)))
            prev_val = val
            prev_scores = [score]
        else:
            prev_scores.append(score)
    return _safe_mean(deltas)
