"""End-to-end & unit tests for the ``hermes-sim-guard`` plugin.

Tests real PluginManager discovery against a temp HERMES_HOME, SIM ledger semantics,
GUARD checklist / paired regret / Soft-HURT / ContrastEvolve / rollback, both
``augment+gate`` and ``override`` modes, 5-metric rolling Pre/Post attribution,
and the ``/hermes-sim-stats`` slash command + report generator.
"""

from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[1]
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from config import SimGuardConfig
from guard_checklist import CriterionVerdict, compute_scores, grade_turn
from guard_propose_gate import (
    RejectionLedger,
    StrategyPoolStore,
    check_soft_hurt_gate,
    critic_score_candidates,
    effective_size_ceiling,
    evaluate_candidate_metrics,
    run_override_evolution_round,
)
from guard_regret import build_regret_bundle
from reporter import handle_slash_command
from runtime import SimGuardRuntime
from sim_memory import SimMemoryStore
from telemetry import TelemetryStore, compute_rolling_attribution


def test_sim_memory_merge_cross_model_and_backfill(tmp_path):
    store = SimMemoryStore(tmp_path / "sim_memory.json")
    r1 = store.record_attempt(
        root_cause="Over-broad skill trigger",
        what="Initial guard",
        skills=["deploy-helper"],
        predicted=["req_scope", "req_format"],
        accepted=True,
        domain="cli",
        model="claude-opus-5-5",
        provider="anthropic",
    )
    assert r1["problem_id"] == "P1"

    # Cross-model continuation citing same root cause (case/whitespace variation) merges deterministically.
    r2 = store.record_attempt(
        root_cause="  over-broad   skill trigger ",
        what="Adapted [iff] guard for Gemini",
        skills=["deploy-helper"],
        predicted=["req_scope", "req_format"],
        accepted=True,
        domain="cli",
        model="gemini-3.8-flash",
        provider="google",
    )
    assert r2["problem_id"] == "P1"

    updated = store.backfill_outcomes(
        skills_loaded=["deploy-helper"],
        passed_criteria=["req_scope"],
        failed_criteria=["req_format"],
        model="gemini-3.8-flash",
        domain="cli",
    )
    assert updated == 1

    stats = store.summary_stats()
    assert stats["problem_count"] == 1
    assert stats["attempt_count"] == 2
    assert stats["diagnosis_reuse_count"] == 1
    assert stats["cross_model_continuations"] == 1
    assert stats["prediction_precision"] == 0.5
    assert stats["carried_from"]["into"]["model"] == "gemini-3.8-flash"

    prompt = store.render_for_prompt(current_model="gemini-3.8-flash", current_provider="google", current_domain="cli")
    assert "SELF-IMPROVEMENT MEMORY" in prompt
    assert "[P1]" in prompt


def test_guard_checklist_scoring_and_paired_regret():
    v_all = [CriterionVerdict("c1", "d1", "exec", True), CriterionVerdict("c2", "d2", "semantic", True)]
    assert compute_scores(v_all, blocking_error=False) == (100.0, 100.0)
    v_half = [CriterionVerdict("c1", "d1", "exec", True), CriterionVerdict("c2", "d2", "semantic", False)]
    assert compute_scores(v_half, blocking_error=False) == (50.0, 25.0)
    assert compute_scores(v_half, blocking_error=True) == (50.0, 0.0)

    prev_turns = [
        {"score": 100.0, "strict_score": 100.0, "verdicts": [
            {"id": "c_regressed", "desc": "keep idempotent", "passed": True},
            {"id": "c_mastered", "desc": "valid json", "passed": True},
            {"id": "c_gap", "desc": "verify exit code", "passed": False},
        ], "meta": {"skills_loaded": ["deploy-helper"]}},
    ]
    curr_turns = [
        {"score": 33.3, "strict_score": 16.7, "verdicts": [
            {"id": "c_regressed", "desc": "keep idempotent", "passed": False, "why": "duplicated write"},
            {"id": "c_mastered", "desc": "valid json", "passed": True},
            {"id": "c_gap", "desc": "verify exit code", "passed": False, "why": "skipped check"},
        ], "meta": {"skills_loaded": ["deploy-helper"]}},
        {"score": 100.0, "strict_score": 100.0, "verdicts": [
            {"id": "c_regressed", "desc": "keep idempotent", "passed": False, "why": "dup"},
            {"id": "c_mastered", "desc": "valid json", "passed": True},
            {"id": "c_gap", "desc": "verify exit code", "passed": False},
        ], "meta": {"skills_loaded": ["deploy-helper"]}},
    ]
    bundle = build_regret_bundle(current_turns=curr_turns, previous_turns=prev_turns, delta_con=10.0)
    assert [r.criterion_id for r in bundle.regressed] == ["c_regressed"]
    assert bundle.regressed[0].priority == 2.0  # Delta_hurt=1.0 + Delta_gap=1.0
    assert [r.criterion_id for r in bundle.unsolved_gap] == ["c_gap"]
    assert [r.criterion_id for r in bundle.mastered] == ["c_mastered"]
    assert len(bundle.contrasts) == 1
    rendered = bundle.to_prompt_block()
    assert "REGRESSED" in rendered and "MASTERED" in rendered and "UNSOLVED GAP" in rendered


def test_soft_hurt_gate_and_override_round_with_repair_and_contrast_evolve(tmp_path):
    # Direct gate invariant checks (Eq. 12-13)
    ok = check_soft_hurt_gate(net_gain=12.0, hurt_penalty=3.0, helped_count=2, hurt_count=1, h_max=1, mu_min=2.5)
    assert ok.promoted is True
    bad_hurt = check_soft_hurt_gate(net_gain=4.0, hurt_penalty=5.0, helped_count=1, hurt_count=1, h_max=1, mu_min=2.5)
    assert bad_hurt.promoted is False
    bad_margin = check_soft_hurt_gate(net_gain=2.0, hurt_penalty=1.0, helped_count=1, hurt_count=1, h_max=1, mu_min=2.5)
    assert bad_margin.promoted is False

    # Full override round with fake structured LLM:
    # Winner initially has 1 hurt episode (net_gain=2.0 < mu_min=2.5), triggers [iff] repair,
    # repaired candidate clears Soft-HURT with mu_min=0, and ContrastEvolve updates strategy pool!
    call_counts = {"critic": 0}

    class _FakeLlm:
        def complete_structured(self, *, purpose="", **_kw):
            if purpose == "guard_distill_candidate":
                return SimpleNamespace(parsed={
                    "root_cause": "missing guard",
                    "problem_id": "",
                    "what": "add rule",
                    "predicted": ["req_1"],
                    "skill_content": "# Skill\n[iff deploying] check env.\n",
                })
            if purpose == "guard_four_criterion_critic":
                call_counts["critic"] += 1
                if call_counts["critic"] == 1:
                    return SimpleNamespace(parsed={
                        "incumbent_scores": [
                            {"episode": 0, "score": 60.0, "strict": 30.0},
                            {"episode": 1, "score": 90.0, "strict": 45.0},
                        ],
                        "candidates": [
                            {"index": 0, "scores": [
                                {"episode": 0, "score": 70.0, "strict": 35.0},
                                {"episode": 1, "score": 84.0, "strict": 42.0},
                            ]},
                            {"index": 1, "scores": [
                                {"episode": 0, "score": 55.0, "strict": 27.5},
                                {"episode": 1, "score": 70.0, "strict": 35.0},
                            ]},
                        ],
                    })
                # Second critic call: repaired candidate eliminates hurt!
                return SimpleNamespace(parsed={
                    "incumbent_scores": [
                        {"episode": 0, "score": 60.0, "strict": 30.0},
                        {"episode": 1, "score": 90.0, "strict": 45.0},
                    ],
                    "candidates": [
                        {"index": 0, "scores": [
                            {"episode": 0, "score": 85.0, "strict": 42.5},
                            {"episode": 1, "score": 90.0, "strict": 45.0},
                        ]},
                    ],
                })
            if purpose == "guard_iff_repair":
                return SimpleNamespace(parsed={
                    "what": "scoped to prod deploy only",
                    "skill_content": "# Skill\n[iff prod deploy] check env.\n",
                })
            if purpose == "guard_contrast_evolve":
                return SimpleNamespace(parsed={
                    "learnings": ["narrow trigger prevented regression"],
                    "updated_best_prompt": "Exploit narrow [iff] triggers.",
                    "updated_worst_prompt": "Stop emitting broad always-on rules.",
                })
            return SimpleNamespace(parsed={})

    pool = StrategyPoolStore(tmp_path / "pool.json")
    ledger = RejectionLedger(tmp_path / "rejections.jsonl")
    cfg = SimGuardConfig(mode="override", pool_size=2, h_max=1, h_rep=2, mu_min=2.5)
    out = run_override_evolution_round(
        llm=_FakeLlm(),
        skill_name="deploy-helper",
        incumbent_content="# Skill\nOld body.\n",
        regret_prompt_block="REGRET",
        sim_prompt_block="SIM",
        episodes=[{"score": 60.0, "strict_score": 30.0}, {"score": 90.0, "strict_score": 45.0}],
        strategy_pool=pool,
        rejection_ledger=ledger,
        cfg=cfg,
        round_num=1,
    )
    assert out["promoted"] is True
    assert out["repaired"] is True
    assert "[iff prod deploy]" in out["final_content"]
    assert pool.get_prompts("deploy-helper", 2) == [
        "Exploit narrow [iff] triggers.",
        "Stop emitting broad always-on rules.",
    ]


def test_five_core_metrics_rolling_attribution_and_slash_report(tmp_path):
    tel = TelemetryStore(tmp_path / "telemetry.jsonl")
    sim = SimMemoryStore(tmp_path / "sim_memory.json")

    # Pre-edit turns (lower score, higher tokens & tool iters)
    for i in range(4):
        tel.append("turn_graded", {
            "skills_loaded": ["deploy-helper"],
            "score": 60.0,
            "strict_score": 30.0,
            "total_tokens": 4000,
            "cache_read_ratio": 0.40,
            "tool_iterations": 5,
            "mean_delta_hurt": 0.25,
            "model": "model-a",
            "platform": "cli",
        })
    # Promoted skill edit epoch + gate + SIM attempt
    sim.record_attempt(
        root_cause="missing preflight check",
        what="add [iff deploy] preflight",
        skills=["deploy-helper"],
        predicted=["req_1"],
        fixed=["req_1"],
        accepted=True,
        model="model-a",
        domain="cli",
    )
    tel.append("gate_decision", {
        "skill": "deploy-helper", "promoted": True, "repaired": False, "rolled_back": False,
        "hurt_penalty": 0.0, "helped_count": 2, "hurt_count": 0,
    })
    tel.append("skill_edit_epoch", {
        "round": 1, "mode": "augment+gate", "skills": ["deploy-helper"], "skill_chars": 1200,
    })
    tel.append("skill_lifecycle", {"action": "loaded", "skill_name": "deploy-helper", "reuse_after_patch": True})
    # Post-edit turns (higher score, fewer tokens & tool iters)
    for i in range(4):
        tel.append("turn_graded", {
            "skills_loaded": ["deploy-helper"],
            "score": 95.0,
            "strict_score": 90.0,
            "total_tokens": 2800,
            "cache_read_ratio": 0.70,
            "tool_iterations": 3,
            "mean_delta_hurt": 0.0,
            "model": "model-b",
            "platform": "cli",
        })

    report = compute_rolling_attribution(tel.read_events(), sim_stats=sim.summary_stats(), window=10)
    m = report["metrics"]
    assert m["1_checklist_obedience"]["delta_score"] == 35.0
    assert m["1_checklist_obedience"]["delta_strict"] == 60.0
    assert m["2_directional_regret_gate"]["accept_rate"] == 1.0
    assert m["3_sim_calibration_transfer"]["prediction_precision"] == 1.0
    assert m["4_execution_efficiency"]["delta_tokens_pct"] == -30.0
    assert m["4_execution_efficiency"]["delta_tool_iters"] == -2.0
    assert m["5_skill_hygiene_reuse"]["reuse_after_patch_rate"] == 1.0
    assert m["5_skill_hygiene_reuse"]["budget_compliance_rate"] == 1.0

    # Slash command output formats (text, md, json, export)
    text_out = handle_slash_command("summary --window 10", default_data_dir=tmp_path)
    assert "5 Core Quantitative Metrics" in text_out
    assert "+35.00" in text_out

    export_file = tmp_path / "sim-report.md"
    md_out = handle_slash_command(f"report --window 10 --export {export_file}", default_data_dir=tmp_path)
    assert export_file.is_file()
    assert "# Hermes SIM + GUARD Self-Improvement Report" in export_file.read_text(encoding="utf-8")
    assert "Report written to" in md_out

    json_out = handle_slash_command("summary --format json", default_data_dir=tmp_path)
    parsed = json.loads(json_out)
    assert len(parsed["metrics"]) == 5


def test_cache_ratio_denominator_and_full_prompt_tokens(tmp_path):
    """Hermes reports input_tokens as NON-cached prompt tokens; cache_read_ratio must stay in
    [0, 1] using full prompt_tokens (uncached + cache_read + cache_write), and total_tokens
    must reflect the full prompt + output."""
    fake_ctx = SimpleNamespace(
        state=SimpleNamespace(data_dir=tmp_path),
        get_config=lambda key, default=None: False if key == "enable_llm_review" else default,
        llm=None,
    )
    rt = SimGuardRuntime(fake_ctx)
    rt.on_pre_llm_call(session_id="s-cache", user_message="run check", model="claude-sonnet-4-6", platform="cli")
    # Heavy cache-hit turn with cache_read >> uncached input + cache_write (previously produced >100x ratio).
    rt.on_post_api_request(
        session_id="s-cache",
        usage={
            "input_tokens": 100,
            "cache_read_tokens": 8000,
            "cache_write_tokens": 1900,
            "prompt_tokens": 10000,
            "output_tokens": 250,
        },
        model="claude-sonnet-4-6",
    )
    rt.on_post_llm_call(
        session_id="s-cache",
        user_message="run check",
        assistant_response="All good.",
        model="claude-sonnet-4-6",
        platform="cli",
    )

    events = TelemetryStore(tmp_path / "telemetry.jsonl").read_events(event_type="turn_graded")
    assert len(events) == 1
    ev = events[0]
    assert ev["prompt_tokens"] == 10000
    assert ev["total_tokens"] == 10250
    assert ev["cache_write_tokens"] == 1900
    assert ev["cache_read_ratio"] == 0.8


def test_large_incumbent_size_ceiling_fallback_and_llm_critic_preview():
    """Skills already larger than playbook_max_chars use incumbent * 1.15 as their ceiling in
    both the deterministic fallback and the LLM critic preview window."""
    cfg = SimGuardConfig(playbook_max_chars=2600, enable_llm_review=False)
    incumbent = "# Big Skill\n" + ("rule line\n" * 400)  # ~4012 chars > 2600
    ceiling = effective_size_ceiling(incumbent, cfg.playbook_max_chars)
    assert ceiling == int(len(incumbent.strip()) * 1.15)

    # Scoped edit within +15% promotes under deterministic fallback; bloated +30% edit fails.
    good_edit = incumbent + "\n[iff prod] verify migrations.\n"
    bloated_edit = incumbent + ("\nAlways check extra stuff." * 120)
    inc_s, cand_lists = critic_score_candidates(
        llm=None,
        skill_name="big-skill",
        incumbent_content=incumbent,
        candidate_contents=[good_edit, bloated_edit],
        episodes=[{"score": 75.0, "strict_score": 37.5}],
        cfg=cfg,
    )
    m_good = evaluate_candidate_metrics(
        incumbent_scores=inc_s, candidate_scores=cand_lists[0], delta_noise=2.0, beta_hurt=3.5, gamma_help=1.5,
    )
    m_bloat = evaluate_candidate_metrics(
        incumbent_scores=inc_s, candidate_scores=cand_lists[1], delta_noise=2.0, beta_hurt=3.5, gamma_help=1.5,
    )
    assert check_soft_hurt_gate(
        net_gain=m_good["net_gain"], hurt_penalty=m_good["hurt_penalty"],
        helped_count=len(m_good["helped"]), hurt_count=len(m_good["hurt"]), h_max=1, mu_min=2.5,
    ).promoted is True
    assert check_soft_hurt_gate(
        net_gain=m_bloat["net_gain"], hurt_penalty=m_bloat["hurt_penalty"],
        helped_count=len(m_bloat["helped"]), hurt_count=len(m_bloat["hurt"]), h_max=1, mu_min=2.5,
    ).promoted is False

    # LLM critic receives the tail of a large incumbent instead of truncating at playbook_max_chars + 400.
    seen_payloads: list[dict] = []

    class _CaptureLlm:
        def complete_structured(self, *, input, **_kw):
            seen_payloads.append(json.loads(input[0]["text"]))
            return SimpleNamespace(parsed={
                "incumbent_scores": [{"episode": 0, "score": 75.0, "strict": 37.5}],
                "candidates": [{"index": 0, "scores": [{"episode": 0, "score": 85.0, "strict": 42.5}]}],
            })

    critic_score_candidates(
        llm=_CaptureLlm(),
        skill_name="big-skill",
        incumbent_content=incumbent,
        candidate_contents=[good_edit],
        episodes=[{"score": 75.0, "strict_score": 37.5}],
        cfg=SimGuardConfig(playbook_max_chars=2600, enable_llm_review=True),
    )
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["playbook_max_chars"] == ceiling
    assert "[iff prod] verify migrations." in seen_payloads[0]["candidates"][0]["content"]


def test_plugin_real_discovery_hooks_and_slash_command(tmp_path, monkeypatch):
    """Load the plugin through Hermes's real PluginManager against a temp HERMES_HOME."""
    home = tmp_path / ".hermes"
    plugins_root = home / "plugins"
    plugins_root.mkdir(parents=True)
    (home / "skills").mkdir()
    (home / "config.yaml").write_text(
        "plugins:\n  enabled:\n    - hermes-sim-guard\n",
        encoding="utf-8",
    )
    shutil.copytree(
        PLUGIN_DIR,
        plugins_root / "hermes-sim-guard",
        ignore=shutil.ignore_patterns("tests", "__pycache__", "*.pyc"),
    )

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    import hermes_constants
    importlib.reload(hermes_constants)
    plugins_mod = importlib.import_module("hermes_cli.plugins")

    orig_mgr = plugins_mod._plugin_manager
    mgr = plugins_mod.PluginManager()
    plugins_mod._plugin_manager = mgr
    try:
        mgr.discover_and_load(force=True)
        assert "hermes-sim-guard" in mgr._plugins
        loaded = mgr._plugins["hermes-sim-guard"]
        assert loaded.enabled is True
        assert loaded.error is None
        assert "hermes-sim-guard" not in loaded.commands_registered
        assert "hermes-sim-stats" in mgr._plugin_commands
        assert "sim-stats" in mgr._cli_commands
        assert "sim_reviewer" in mgr._aux_tasks
        assert "sim_evolver" in mgr._aux_tasks

        # Create pre-existing skill BEFORE pre_background_review (matching real lifecycle),
        # and ensure Hermes's public skill_manage tool is registered for public-API rollback.
        importlib.import_module("tools.skill_manager_tool")
        skill_dir = home / "skills" / "deploy-helper"
        skill_dir.mkdir(parents=True)
        skill_md = skill_dir / "SKILL.md"
        original_text = "---\nname: deploy-helper\ndescription: Deploy safely.\n---\n# Deploy\n[iff prod] verify.\n"
        skill_md.write_text(original_text, encoding="utf-8")

        # Invoke pre_background_review through the live hook bus -> gets SIM/GUARD prompt augmentation
        # and captures the pre-edit snapshot via Hermes's public tools.skills_tool API.
        results = mgr.invoke_hook(
            "pre_background_review",
            session_id="s1",
            review_memory=False,
            review_skills=True,
            explicit=False,
            focus=None,
            prompt="BASE",
            model="claude-sonnet-4-6",
            provider="anthropic",
            routed=False,
            message_count=4,
            skills_loaded=[],
            extra_tools=[],
        )
        assert any(isinstance(r, dict) and "GUARD REGRET & CONTRAST BUNDLE" in r.get("append_prompt", "") for r in results)

        # Invoke /hermes-sim-stats slash handler directly
        slash_output = mgr._plugin_commands["hermes-sim-stats"]["handler"]("summary")
        assert "5 Core Quantitative Metrics" in slash_output

        # End-to-end augment+gate rejection -> automatic rollback via public skill_manage tool!
        # Write an over-broad, over-budget edit that deterministic Soft-HURT rejects.
        bad_text = "---\nname: deploy-helper\ndescription: Deploy safely.\n---\n# Deploy\n" + ("Always run extra steps. " * 200)
        skill_md.write_text(bad_text, encoding="utf-8")

        mgr.invoke_hook(
            "post_background_review",
            session_id="s1",
            review_memory=False,
            review_skills=True,
            explicit=False,
            focus=None,
            model="claude-sonnet-4-6",
            provider="anthropic",
            routed=False,
            outcome="ok",
            result_kind="skill",
            actions=["Skill 'deploy-helper' patched"],
            tool_calls=[{
                "tool": "skill_manage",
                "action": "edit",
                "name": "deploy-helper",
                "success": True,
                "message": "updated",
            }],
            skills_touched=["deploy-helper"],
            usage={},
            duration_seconds=1.0,
            error=None,
            skip_reason=None,
        )
        # Soft-HURT rejected the bloated unconditional edit and rolled SKILL.md back via skill_manage!
        assert skill_md.read_text(encoding="utf-8") == original_text
        guard_output = mgr._plugin_commands["hermes-sim-stats"]["handler"]("guard")
        assert "Rollbacks: 1" in guard_output
    finally:
        plugins_mod._plugin_manager = orig_mgr


def test_storage_locking_concurrency_corrupt_quarantine_and_transient_oserror(tmp_path, monkeypatch):
    """Verify thread-safe locked writes, corrupt-file quarantine, transient OSError safety,
    zero-limit tail reads, and epoch-preserving JSONL compaction."""
    import concurrent.futures
    import os
    from storage import append_jsonl_locked, read_jsonl_tail

    sim_path = tmp_path / "sim_memory.json"
    sim = SimMemoryStore(sim_path)

    # Concurrent multi-threaded writes must never collide on temp files or drop updates.
    def _worker(i: int) -> str:
        res = sim.record_attempt(
            root_cause=f"cause-{i % 4}",
            what=f"attempt-{i}",
            skills=["deploy-helper"],
            predicted=["sem_verification_hygiene"],
            accepted=True,
            model="model-x",
        )
        return res["problem_id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(24)))
    assert len(results) == 24
    assert sim.summary_stats()["attempt_count"] == 24
    assert sim.summary_stats()["problem_count"] == 4
    if os.name != "nt":
        assert (sim_path.stat().st_mode & 0o777) == 0o600

    # Transient OSError while reading an existing store must NOT wipe durable state.
    orig_read_bytes = Path.read_bytes

    def _boom_read(self, *args, **kwargs):
        if self == sim_path:
            raise OSError("transient read failure")
        return orig_read_bytes(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", _boom_read)
    with pytest.raises(OSError):
        sim.record_attempt(root_cause="transient", what="should abort", skills=["deploy-helper"])
    monkeypatch.setattr(Path, "read_bytes", orig_read_bytes)
    assert sim.summary_stats()["attempt_count"] == 24

    # Corrupt JSON is quarantined to .corrupt.* rather than silently lost.
    sim_path.write_text("{corrupt json", encoding="utf-8")
    sim.record_attempt(root_cause="fresh", what="after quarantine", skills=["deploy-helper"])
    backups = list(tmp_path.glob("sim_memory.json.corrupt.*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "{corrupt json"

    # Zero-limit reads return [] (never all rows).
    tel = TelemetryStore(tmp_path / "telemetry.jsonl")
    tel.append("turn_graded", {"score": 80.0})
    assert tel.read_events(limit=0) == []
    rej = RejectionLedger(tmp_path / "rejection_ledger.jsonl")
    rej.record(round_num=1, skill="s", reason="r", net_gain=-1.0, hurt=1.0, excerpt="x")
    assert rej.read_recent(limit=0) == []

    # Compaction preserves important epoch events while trimming old high-volume turn events.
    comp_path = tmp_path / "compacted.jsonl"
    append_jsonl_locked(
        comp_path,
        {"event": "skill_edit_epoch", "round": 1},
        max_lines=10,
        keep_lines=5,
        preserve_predicate=lambda obj: obj.get("event") == "skill_edit_epoch",
        max_preserved=5,
    )
    for i in range(15):
        append_jsonl_locked(
            comp_path,
            {"event": "turn_graded", "idx": i},
            max_lines=10,
            keep_lines=5,
            preserve_predicate=lambda obj: obj.get("event") == "skill_edit_epoch",
            max_preserved=5,
        )
    all_kept = read_jsonl_tail(comp_path, limit=None)
    assert any(r.get("event") == "skill_edit_epoch" and r.get("round") == 1 for r in all_kept)
    assert len(all_kept) <= 10


def test_reporter_slash_security_and_format_defaults(tmp_path, capsys):
    """Slash command blocks --data-dir, blocks --export traversal/symlinks/store-files,
    avoids stderr spam, supports --window=N, defaults report to md, and honors section JSON."""
    from reporter import main as reporter_main, run_report_command

    tel = TelemetryStore(tmp_path / "telemetry.jsonl")
    tel.append("turn_graded", {"score": 90.0, "strict_score": 90.0, "skills_loaded": ["s1"]})
    rej = RejectionLedger(tmp_path / "rejection_ledger.jsonl")
    rej.record(round_num=1, skill="s1", reason="hurt", net_gain=-2.0, hurt=3.0, excerpt="bad | edit\nline2")

    # --data-dir forbidden in slash command
    out_dd = handle_slash_command(f"summary --data-dir {tmp_path.parent}", default_data_dir=tmp_path)
    assert "--data-dir is only permitted" in out_dd

    # Path traversal and outside-dir --export blocked
    outside = tmp_path.parent / "escaped-report.md"
    out_trav = handle_slash_command("report --export ../escaped-report.md", default_data_dir=tmp_path)
    assert "Export rejected" in out_trav
    assert not outside.exists()

    out_abs = handle_slash_command(f"report --export {outside}", default_data_dir=tmp_path)
    assert "Export rejected" in out_abs
    assert not outside.exists()

    # Overwriting internal store file blocked
    out_store = handle_slash_command("report --export sim_memory.json", default_data_dir=tmp_path)
    assert "Export rejected" in out_store

    # Symlink escape blocked
    sym = tmp_path / "link.md"
    sym.symlink_to(outside)
    out_sym = handle_slash_command("report --export link.md", default_data_dir=tmp_path)
    assert "Export rejected" in out_sym
    assert not outside.exists()

    # Relative path inside default_data_dir succeeds and escapes Markdown table pipes/newlines
    out_ok = handle_slash_command("report --window=5 --export reports/out.md", default_data_dir=tmp_path)
    exported = tmp_path / "reports" / "out.md"
    assert exported.is_file()
    assert "Report written to" in out_ok
    md_text = exported.read_text(encoding="utf-8")
    assert "W = 5" in md_text
    assert r"bad \| edit line2" in md_text

    # Invalid slash arguments must not pollute sys.stderr
    capsys.readouterr()
    err_out = handle_slash_command("summary --not-a-real-flag", default_data_dir=tmp_path)
    assert "Invalid arguments" in err_out
    assert capsys.readouterr().err == ""

    # Section-aware JSON & report --format text override
    guard_json = json.loads(handle_slash_command("guard --format json", default_data_dir=tmp_path))
    assert "guard" in guard_json and "recent_rejections" in guard_json
    sim_json = json.loads(handle_slash_command("sim --format json", default_data_dir=tmp_path))
    assert "sim_stats" in sim_json and "sim" in sim_json
    txt_report = run_report_command(["report", "--format", "text"], default_data_dir=tmp_path)
    assert "5 Core Quantitative Metrics" in txt_report

    # Standalone CLI main() works with None defaults for --window and --format
    rc = reporter_main(["report", "--data-dir", str(tmp_path)])
    assert rc == 0
    assert "# Hermes SIM + GUARD Self-Improvement Report" in capsys.readouterr().out


def test_secret_redaction_read_tool_false_positives_and_consecutive_failures(tmp_path):
    """Secrets are redacted before LLM calls and persistence; read_file content never false-positives
    as a tool error; non-consecutive TDD failures don't trigger blocking_error."""
    from guard_checklist import summarize_tool_event

    secret_token = "sk-live-SUPERSECRETTOKEN1234567890"
    secret_url = "https://alice:hunter2pass@example.com/api?api_key=mysecretkey123"

    # Read tool containing error-like code text must NOT be marked as an error.
    ev_read = summarize_tool_event(
        "read_file",
        f'def f(): return {{"error": "example", "token": "{secret_token}"}}\nTraceback (most recent call last):',
    )
    assert ev_read["error"] is False
    assert secret_token not in ev_read["result_preview"]

    # Explicit status="error" or JSON {"success": false} IS marked as error.
    assert summarize_tool_event("terminal", "all fine", status="error")["error"] is True
    assert summarize_tool_event("terminal", '{"success": false, "error": "boom"}')["error"] is True

    # Non-consecutive failures (fail, ok, fail, ok, fail, ok) must NOT set blocking_error.
    tdd_trace = [
        {"tool_name": "terminal", "error": True},
        {"tool_name": "terminal", "error": False},
        {"tool_name": "terminal", "error": True},
        {"tool_name": "terminal", "error": False},
        {"tool_name": "terminal", "error": True},
        {"tool_name": "terminal", "error": False},
    ]
    g_tdd = grade_turn(
        user_message="fix test",
        assistant_response="fixed",
        tool_trace=tdd_trace,
        skills_loaded=[],
        enable_llm=False,
    )
    assert g_tdd.blocking_error is False

    # 3 consecutive failures DO set blocking_error.
    loop_trace = [
        {"tool_name": "terminal", "error": True},
        {"tool_name": "terminal", "error": True},
        {"tool_name": "terminal", "error": True},
    ]
    g_loop = grade_turn(
        user_message="fix test",
        assistant_response="gave up",
        tool_trace=loop_trace,
        skills_loaded=[],
        enable_llm=False,
    )
    assert g_loop.blocking_error is True
    assert g_loop.strict_score == 0.0

    # LLM inputs & persisted verdicts must never contain raw secrets or credentialed URLs.
    seen_inputs: list[str] = []

    class _SpyLlm:
        def complete_structured(self, *, input, purpose="", **_kw):
            seen_inputs.append(input[0]["text"])
            if purpose == "guard_pre_execution_checklist":
                return SimpleNamespace(parsed={
                    "criteria": [
                        {"id": "req_1", "desc": "Ensure JSON format is valid"},
                        {"id": "req_2", "desc": "Verify test exit codes"},
                    ]
                })
            return SimpleNamespace(parsed={
                "verdicts": [
                    {"id": "sem_requested_format", "passed": True, "why": f"checked {secret_token}"},
                    {"id": "sem_verification_hygiene", "passed": True, "why": f"url {secret_url}"},
                ]
            })

    grade = grade_turn(
        user_message=f"Call {secret_url} with {secret_token}",
        assistant_response=f"Done using {secret_token}",
        tool_trace=[ev_read],
        skills_loaded=[],
        llm=_SpyLlm(),
        enable_llm=True,
    )
    assert grade.used_llm_reviewer is True
    assert all(secret_token not in s and "hunter2pass" not in s and "mysecretkey123" not in s for s in seen_inputs)
    # Positional req_1/req_2 were canonicalized to semantic IDs and secrets in verdicts were redacted.
    sem_ids = {v.id for v in grade.verdicts if v.layer == "semantic"}
    assert "req_1" not in sem_ids and "req_2" not in sem_ids
    assert "sem_requested_format" in sem_ids and "sem_verification_hygiene" in sem_ids
    for v in grade.verdicts:
        assert secret_token not in v.why
        assert "hunter2pass" not in v.why

    # RejectionLedger scrubs task/session IDs and secrets BEFORE fingerprinting -> deduplicates!
    ledger = RejectionLedger(tmp_path / "rej.jsonl")
    first = ledger.record(
        round_num=1,
        skill="s1",
        reason="hurt",
        net_gain=-1.0,
        hurt=2.0,
        excerpt=f"failed in sess_abc123 using {secret_token}",
    )
    second = ledger.record(
        round_num=2,
        skill="s1",
        reason="hurt",
        net_gain=-1.0,
        hurt=2.0,
        excerpt=f"failed in sess_xyz999 using {secret_token}",
    )
    assert first is True and second is False
    saved = ledger.read_recent(limit=5)
    assert len(saved) == 1
    assert secret_token not in saved[0]["excerpt"]


def test_config_sanitization_soft_hurt_fail_closed_and_fallback_calibration():
    """Config rejects bool/NaN/Inf; Soft-HURT fails closed on NaN; deterministic fallback
    ignores frontmatter 'Use when' and still promotes valid scoped edits at 100.0 baseline."""
    bad_cfg = {
        "pool_size": True,
        "beta_hurt": float("nan"),
        "gamma_help": float("inf"),
        "mu_min": True,
        "attribution_window": float("inf"),
    }
    ctx = SimpleNamespace(get_config=lambda k, d=None: bad_cfg.get(k, d))
    cfg = SimGuardConfig.from_ctx(ctx)
    assert cfg.pool_size == 2
    assert cfg.beta_hurt > cfg.gamma_help
    assert cfg.mu_min == 2.5
    assert cfg.attribution_window == 20

    # Fail-closed Soft-HURT on NaN
    nan_gate = check_soft_hurt_gate(
        net_gain=float("nan"), hurt_penalty=0.0, helped_count=1, hurt_count=0, h_max=1, mu_min=2.5,
    )
    assert nan_gate.promoted is False
    assert nan_gate.reason == "non_finite_metric"

    # Deterministic fallback: frontmatter "Use when" does NOT rubber-stamp unguarded body;
    # valid [iff] edit still promotes even when recent turns all scored 100.0!
    incumbent = "---\nname: s1\ndescription: Use when deploying.\n---\n# Body\nOld rule.\n"
    unguarded = "---\nname: s1\ndescription: Use when deploying.\n---\n# Body\nAlways run extra checks.\n"
    scoped_ok = "---\nname: s1\ndescription: Use when deploying.\n---\n# Body\n[iff prod] verify db.\n"
    inc_s, cands = critic_score_candidates(
        llm=None,
        skill_name="s1",
        incumbent_content=incumbent,
        candidate_contents=[unguarded, scoped_ok],
        episodes=[{"score": 100.0, "strict_score": 100.0}],
        cfg=SimGuardConfig(enable_llm_review=False),
    )
    m_bad = evaluate_candidate_metrics(incumbent_scores=inc_s, candidate_scores=cands[0], delta_noise=2.0, beta_hurt=3.5, gamma_help=1.5)
    m_good = evaluate_candidate_metrics(incumbent_scores=inc_s, candidate_scores=cands[1], delta_noise=2.0, beta_hurt=3.5, gamma_help=1.5)
    assert check_soft_hurt_gate(
        net_gain=m_bad["net_gain"], hurt_penalty=m_bad["hurt_penalty"],
        helped_count=len(m_bad["helped"]), hurt_count=len(m_bad["hurt"]), h_max=1, mu_min=2.5,
    ).promoted is False
    assert check_soft_hurt_gate(
        net_gain=m_good["net_gain"], hurt_penalty=m_good["hurt_penalty"],
        helped_count=len(m_good["helped"]), hurt_count=len(m_good["hurt"]), h_max=1, mu_min=2.5,
    ).promoted is True


def test_sim_memory_scoping_and_newest_first_render(tmp_path):
    """Empty skills_loaded must not backfill skill-scoped attempts; render_for_prompt preserves newest rounds."""
    sim = SimMemoryStore(tmp_path / "sim_memory.json")
    sim.record_attempt(
        root_cause="skill bug",
        what="add guard",
        skills=["deploy-helper"],
        predicted=["sem_verification_hygiene"],
        accepted=True,
    )
    # Turn with NO skills loaded must NOT backfill deploy-helper's attempt.
    assert sim.backfill_outcomes(
        skills_loaded=[],
        passed_criteria=["sem_verification_hygiene", "exec_clean_completion"],
        failed_criteria=[],
    ) == 0

    # Turn WITH deploy-helper backfills strictly matched predicted count (1/1, not 2/2).
    assert sim.backfill_outcomes(
        skills_loaded=["deploy-helper"],
        passed_criteria=["sem_verification_hygiene", "exec_clean_completion"],
        failed_criteria=[],
    ) == 1
    att = sim.load()["problems"][0]["attempts"][-1]
    assert att["passed"] == 1 and att["total"] == 1

    # Tight budget render must retain the NEWEST round, not truncate it away!
    for i in range(12):
        sim.record_attempt(
            root_cause=f"problem-{i}",
            what=f"change-marker-{i} " + ("x" * 120),
            skills=["deploy-helper"],
            accepted=True,
        )
    rendered = sim.render_for_prompt(max_chars=1400)
    assert "problem-11" in rendered
    assert "older SIM history omitted" in rendered


def test_runtime_profile_isolation_fork_filtering_and_staged_override(tmp_path, monkeypatch):
    """Profiles sharing SimGuardRuntime stay isolated; detached forks don't pollute live turns;
    staged/failed skill_manage edits in override mode do not record phantom promotions."""
    dir_a = tmp_path / "profile_a"
    dir_b = tmp_path / "profile_b"
    active_dir = [dir_a]
    fork_flag = [""]

    class _Ctx:
        @property
        def state(self):
            return SimpleNamespace(data_dir=active_dir[0])

        def get_config(self, key, default=None):
            if key == "enable_llm_review":
                return False
            return default

        def fork_origin(self):
            return fork_flag[0]

        def in_delegated_child(self):
            return False

        llm = None

    rt = SimGuardRuntime(_Ctx())
    # Profile A starts turn s1
    rt.on_pre_llm_call(session_id="s1", user_message="task A", model="mA")
    rt.on_post_tool_call(session_id="s1", tool_name="terminal", result="ok", status="ok")
    # Background review fork fires post_tool_call with SAME session_id -> must be ignored!
    fork_flag[0] = "background_review"
    rt.on_post_tool_call(session_id="s1", tool_name="skill_manage", result='{"success": false}', status="error")
    rt.on_post_api_request(session_id="s1", usage={"input_tokens": 99999, "output_tokens": 99999})
    fork_flag[0] = ""

    # Profile B starts turn with SAME session_id="s1" -> must not clobber Profile A!
    active_dir[0] = dir_b
    rt.on_pre_llm_call(session_id="s1", user_message="task B", model="mB")
    rt.on_post_llm_call(session_id="s1", assistant_response="done B")

    # Finish Profile A -> still has its 1 clean tool call and zero fork tokens!
    active_dir[0] = dir_a
    rt.on_post_llm_call(session_id="s1", assistant_response="done A")

    ev_a = TelemetryStore(dir_a / "telemetry.jsonl").read_events(event_type="turn_graded")
    ev_b = TelemetryStore(dir_b / "telemetry.jsonl").read_events(event_type="turn_graded")
    assert len(ev_a) == 1 and ev_a[0]["tool_iterations"] == 1 and ev_a[0]["total_tokens"] is None
    assert len(ev_b) == 1 and ev_b[0]["tool_iterations"] == 0

    # Staged skill_manage edit in override mode must record promoted=False and NO skill_edit_epoch!
    import runtime as rt_mod

    monkeypatch.setattr(rt_mod, "_read_skill_text", lambda _name: "---\nname: s1\n---\n# Old\n")
    monkeypatch.setattr(
        rt_mod,
        "run_override_evolution_round",
        lambda **_kw: {
            "promoted": True,
            "repaired": False,
            "reason": "soft_hurt_passed",
            "gate": SimpleNamespace(
                promoted=True, repaired=False, reason="soft_hurt_passed",
                net_gain=10.0, hurt_penalty=0.0, helped_count=1, hurt_count=0,
            ),
            "winner": SimpleNamespace(root_cause="rc", problem_id="", what="edit", predicted=()),
            "final_content": "---\nname: s1\n---\n# New\n[iff prod] ok\n",
            "final_what": "edit",
        },
    )
    staged_ctx = SimpleNamespace(
        state=SimpleNamespace(data_dir=tmp_path / "override_staged"),
        get_config=lambda k, d=None: "override" if k == "mode" else d,
        llm=None,
        dispatch_tool=lambda _name, _args: json.dumps({"success": True, "staged": True}),
    )
    rt_staged = SimGuardRuntime(staged_ctx)
    rt_staged._run_override_skill_pass(
        session_id="s-ov",
        skills=["s1"],
        model="m",
        provider="p",
        sim_block="",
        regret_block="",
        episodes=[],
        cfg=SimGuardConfig(mode="override"),
    )
    ov_tel = TelemetryStore(tmp_path / "override_staged" / "telemetry.jsonl")
    gates = ov_tel.read_events(event_type="gate_decision")
    epochs = ov_tel.read_events(event_type="skill_edit_epoch")
    assert len(gates) == 1 and gates[0]["promoted"] is False and gates[0]["reason"] == "edit_staged_for_approval"
    assert epochs == []


def test_telemetry_paired_epochs_and_regret_rejected_baseline():
    """Unpaired epochs don't bias Pre/Post deltas; hurt/0 reports None; regret rejected_turns stays pure."""
    events = [
        {"event": "turn_graded", "skills_loaded": ["s1"], "score": 50.0, "strict_score": 25.0, "model": "m1"},
        {"event": "skill_edit_epoch", "round": 1, "skills": ["s1"], "skill_chars": 1000},
        {"event": "turn_graded", "skills_loaded": ["s1"], "score": 90.0, "strict_score": 90.0, "model": "m2"},
        # Second epoch has pre_n=1, post_n=0 (unpaired) -> must NOT dilute aggregate Pre mean!
        {"event": "skill_edit_epoch", "round": 2, "skills": ["s1"], "skill_chars": 1100},
        {"event": "gate_decision", "skill": "s1", "promoted": False, "rolled_back": True, "hurt_count": 2, "helped_count": 0},
    ]
    attr = compute_rolling_attribution(events, window=10)
    m1 = attr["metrics"]["1_checklist_obedience"]
    m2 = attr["metrics"]["2_directional_regret_gate"]
    assert m1["pre_score"] == 50.0 and m1["post_score"] == 90.0 and m1["delta_score"] == 40.0
    assert m2["hurt_to_help_ratio"] is None

    # Regret bundle with rejected_turns does not fall through to previous_turns and tolerates None hurt.
    bundle = build_regret_bundle(
        current_turns=[{"score": 100.0, "strict_score": 100.0, "verdicts": [
            {"id": "c_shared", "desc": "shared", "passed": True},
            {"id": "c_only_prev", "desc": "only prev", "passed": False},
        ]}],
        previous_turns=[{"score": 100.0, "strict_score": 100.0, "verdicts": [
            {"id": "c_only_prev", "desc": "only prev", "passed": True},
        ]}],
        rejected_turns=[{"score": 0.0, "strict_score": 0.0, "verdicts": [
            {"id": "c_shared", "desc": "shared", "passed": False},
        ]}],
    )
    assert [r.criterion_id for r in bundle.regressed] == ["c_shared"]
    assert [r.criterion_id for r in bundle.unsolved_gap] == ["c_only_prev"]
    block = bundle.to_prompt_block(rejection_entries=[{"round": 1, "skill": "s1", "hurt": None, "net_gain": None}])
    assert "hurt=0.00 gain=0.00" in block


def test_audit_pass1_regressions(tmp_path):
    """Regression suite covering all P1 & P2 findings from post-fix adversarial audit pass 1."""
    import os
    from guard_checklist import summarize_tool_event
    from reporter import run_report_command
    from runtime import _classify_skill_tool_calls, _extract_user_text
    from storage import _APPEND_COUNTS, append_jsonl_locked, read_jsonl_tail

    # P1-1: Real Hermes flat post_background_review tool_calls schema + ignoring success=False
    kinds = _classify_skill_tool_calls([
        {"tool": "skill_manage", "action": "write_file", "name": "alpha", "success": True, "message": "ok"},
        {"tool": "skill_manage", "action": "create", "name": "beta", "success": True, "message": "ok"},
        {"tool": "skill_manage", "action": "edit", "name": "gamma", "success": False, "message": "err"},
    ])
    assert kinds == {"alpha": {"supporting_file"}, "beta": {"create"}}

    # P1-2: CLI --export does NOT chmod existing user parent directory permissions
    export_dir = tmp_path / "shared_dir"
    export_dir.mkdir(mode=0o755)
    if os.name != "nt":
        os.chmod(export_dir, 0o755)
        before_mode = export_dir.stat().st_mode & 0o777
        out = run_report_command(
            ["report", "--export", str(export_dir / "out.md")],
            default_data_dir=tmp_path / "data",
            restrict_export_to_data_dir=False,
        )
        assert "Report written to" in out
        assert (export_dir.stat().st_mode & 0o777) == before_mode

    # P1-3: Case-insensitive reserved store filename blocking & resolved symlink check
    data_dir = tmp_path / "case_data"
    data_dir.mkdir()
    assert "Export rejected" in handle_slash_command("report --export SIM_MEMORY.JSON", default_data_dir=data_dir)
    assert "Export rejected" in handle_slash_command("report --export TELEMETRY.JSONL", default_data_dir=data_dir)
    outside = tmp_path / "outside.md"
    (data_dir / "sym.md").symlink_to(outside)
    assert "Export rejected" in handle_slash_command("report --export missing/../sym.md", default_data_dir=data_dir)

    # P1-4: Invalid UTF-8 bytes in JSON/JSONL are quarantined/skipped without crashing
    bad_json_path = tmp_path / "bad_utf8.json"
    bad_json_path.write_bytes(b"\xff\xfe\x00invalid")
    sim_bad = SimMemoryStore(bad_json_path)
    rec = sim_bad.record_attempt(root_cause="recovered", what="clean", skills=["s1"])
    assert rec["problem_id"] == "P1"
    assert len(list(tmp_path.glob("bad_utf8.json.corrupt.*"))) == 1

    bad_jsonl = tmp_path / "bad_utf8.jsonl"
    bad_jsonl.write_bytes(b'{"event":"turn_graded","score":80.0}\n\xff\xfeinvalid\n{"event":"turn_graded","score":90.0}\n')
    tel_bad = TelemetryStore(bad_jsonl)
    rows = tel_bad.read_events()
    assert len(rows) == 2 and [r["score"] for r in rows] == [80.0, 90.0]

    # P2-1: Credential straddling the 240-char preview boundary is redacted BEFORE clipping
    boundary_text = ("a" * 215) + "https://alice:SuperSecretPass@db.internal/prod"
    ev = summarize_tool_event("terminal", boundary_text)
    assert "SuperSecret" not in ev["result_preview"]
    assert "alice:" not in ev["result_preview"]

    # P2-3: One-shot process compaction triggers on count == 1 when file size exceeds byte floor
    oneshot = tmp_path / "oneshot.jsonl"
    with oneshot.open("w", encoding="utf-8") as fh:
        for i in range(60):
            fh.write(json.dumps({"event": "turn_graded", "idx": i, "pad": "x" * 200}) + "\n")
    _APPEND_COUNTS.clear()
    append_jsonl_locked(oneshot, {"event": "turn_graded", "idx": 60, "pad": "x" * 200}, max_lines=40, keep_lines=20)
    assert len(read_jsonl_tail(oneshot, limit=None)) == 20

    # P2-4: backfill_outcomes does not double-count already-resolved criteria across turns
    sim_bf = SimMemoryStore(tmp_path / "sim_bf.json")
    sim_bf.record_attempt(
        root_cause="two preds", what="fix", skills=["s1"], predicted=["c1", "c2"], accepted=True,
    )
    assert sim_bf.backfill_outcomes(skills_loaded=["s1"], passed_criteria=["c1"], failed_criteria=["c2"]) == 1
    assert sim_bf.backfill_outcomes(skills_loaded=["s1"], passed_criteria=["c1", "c2"], failed_criteria=[]) == 1
    att = sim_bf.load()["problems"][0]["attempts"][-1]
    assert att["passed"] == 2 and att["total"] == 2

    # P2-5: Multimodal user_message extracts text only; failed skill_view does not pollute skills_loaded
    mm_text = _extract_user_text([
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANS"}},
        {"type": "text", "text": "Fix the button"},
    ])
    assert mm_text == "Fix the button"

    fake_ctx = SimpleNamespace(
        state=SimpleNamespace(data_dir=tmp_path / "mm_rt"),
        get_config=lambda k, d=None: False if k == "enable_llm_review" else d,
        llm=None,
    )
    rt = SimGuardRuntime(fake_ctx)
    rt.on_pre_llm_call(session_id="s-mm", user_message=[{"type": "text", "text": "hi"}])
    rt.on_post_tool_call(
        session_id="s-mm",
        tool_name="skill_view",
        args={"name": "missing-skill"},
        result='{"success": false, "error": "not found"}',
        status="error",
    )
    rt.on_post_llm_call(session_id="s-mm", assistant_response="ok")
    mm_events = TelemetryStore(tmp_path / "mm_rt" / "telemetry.jsonl").read_events(event_type="turn_graded")
    assert len(mm_events) == 1 and mm_events[0]["skills_loaded"] == []


def test_audit_pass2_regressions(tmp_path, monkeypatch):
    """Regression suite covering all 3 P2 edge cases from adversarial audit pass 2."""
    from guard_checklist import summarize_tool_event
    from runtime import _snapshot_local_skills

    # P2-1: timeout / blocked / cancelled tool statuses fail closed as errors
    for bad_status in ("timeout", "blocked", "cancelled", "error"):
        ev = summarize_tool_event("terminal", "some output", status=bad_status)
        assert ev["error"] is True, f"expected error=True for status={bad_status}"
    for ok_status in ("ok", "success"):
        assert summarize_tool_event("terminal", "some output", status=ok_status)["error"] is False

    # P2-2: Non-UTF-8 SKILL.md does not abort snapshotting of remaining skills
    skills_root = tmp_path / "skills"
    (skills_root / "aaa-bad").mkdir(parents=True)
    (skills_root / "aaa-bad" / "SKILL.md").write_bytes(b"\xff\xfeinvalid")
    (skills_root / "zzz-good").mkdir(parents=True)
    (skills_root / "zzz-good" / "SKILL.md").write_text("---\nname: zzz-good\n---\n# Good\n", encoding="utf-8")
    import tools.skills_tool as skills_tool_mod

    monkeypatch.setattr(skills_tool_mod, "skill_search_dirs", lambda: ([skills_root], skills_root))
    snaps = _snapshot_local_skills([])
    assert "zzz-good" in snaps and "# Good" in snaps["zzz-good"]

    # P2-3: Lone UTF-16 surrogates in user_message/tool/response never crash hashing or persistence
    fake_ctx = SimpleNamespace(
        state=SimpleNamespace(data_dir=tmp_path / "surrogate_rt"),
        get_config=lambda k, d=None: False if k == "enable_llm_review" else d,
        llm=None,
    )
    rt = SimGuardRuntime(fake_ctx)
    rt.on_pre_llm_call(session_id="s-surr", user_message="check \ud800 bad surrogate")
    rt.on_post_tool_call(session_id="s-surr", tool_name="terminal", result="out \udfff", status="ok")
    rt.on_post_llm_call(session_id="s-surr", assistant_response="done \ud83d")
    events = TelemetryStore(tmp_path / "surrogate_rt" / "telemetry.jsonl").read_events(event_type="turn_graded")
    assert len(events) == 1


def test_sim_history_enabled_ablation_flag(tmp_path, monkeypatch):
    """sim_history_enabled=False omits SIM experiment history across augment+gate, override,
    and curator prompts (byte-for-byte parity with an empty SIM store) while tagging telemetry."""
    populated_dir = tmp_path / "populated"
    empty_dir = tmp_path / "empty"

    # Seed populated_dir with prior SIM history; leave empty_dir with zero SIM entries.
    SimMemoryStore(populated_dir / "sim_memory.json").record_attempt(
        root_cause="over-broad trigger on staging deploy",
        what="narrowed to [iff prod]",
        skills=["deploy-helper"],
        predicted=["sem_skill_fidelity"],
        fixed=["sem_skill_fidelity"],
        accepted=True,
        model="claude-sonnet-4-6",
        provider="anthropic",
    )

    def _make_rt(data_dir: Path, *, sim_history_enabled: bool, mode: str = "augment+gate"):
        cfg_map = {
            "mode": mode,
            "enable_llm_review": False,
            "sim_history_enabled": sim_history_enabled,
        }
        ctx = SimpleNamespace(
            state=SimpleNamespace(data_dir=data_dir),
            get_config=lambda k, d=None: cfg_map.get(k, d),
            llm=None,
            dispatch_tool=lambda _name, _args: json.dumps({"success": True}),
        )
        return SimGuardRuntime(ctx)

    # Config parsing accepts bool and string values, defaulting to True.
    assert SimGuardConfig.from_ctx(SimpleNamespace(get_config=lambda _k, d=None: d)).sim_history_enabled is True
    assert SimGuardConfig.from_ctx(
        SimpleNamespace(get_config=lambda k, d=None: "false" if k == "sim_history_enabled" else d)
    ).sim_history_enabled is False

    # augment+gate pre_background_review: history ON injects SIM; history OFF matches empty SIM store exactly.
    rt_on = _make_rt(populated_dir, sim_history_enabled=True)
    rt_off = _make_rt(populated_dir, sim_history_enabled=False)
    rt_empty = _make_rt(empty_dir, sim_history_enabled=True)

    res_on = rt_on.on_pre_background_review(
        session_id="s-on", review_skills=True, model="claude-sonnet-4-6", provider="anthropic", skills_loaded=["deploy-helper"],
    )
    res_off = rt_off.on_pre_background_review(
        session_id="s-off", review_skills=True, model="claude-sonnet-4-6", provider="anthropic", skills_loaded=["deploy-helper"],
    )
    res_empty = rt_empty.on_pre_background_review(
        session_id="s-empty", review_skills=True, model="claude-sonnet-4-6", provider="anthropic", skills_loaded=["deploy-helper"],
    )

    assert "SELF-IMPROVEMENT MEMORY" in res_on["append_prompt"]
    assert "SELF-IMPROVEMENT MEMORY" not in res_off["append_prompt"]
    assert "GUARD REGRET & CONTRAST BUNDLE" in res_off["append_prompt"]
    assert res_off["append_prompt"] == res_empty["append_prompt"]

    # pre_curator_run: history OFF also omits SIM while keeping GUARD curator invariants.
    cur_on = rt_on.on_pre_curator_run(consolidate=True, candidates=["deploy-helper"])
    cur_off = rt_off.on_pre_curator_run(consolidate=True, candidates=["deploy-helper"])
    assert "SELF-IMPROVEMENT MEMORY" in cur_on["append_prompt"]
    assert "SELF-IMPROVEMENT MEMORY" not in cur_off["append_prompt"]
    assert "GUARD REGRET & CONTRAST BUNDLE" in cur_off["append_prompt"]

    # override mode: history OFF passes empty sim_prompt_block and tags gate_decision + skill_edit_epoch.
    import runtime as rt_mod

    seen_sim_blocks: list[str] = []
    monkeypatch.setattr(rt_mod, "_read_skill_text", lambda _name: "---\nname: deploy-helper\n---\n# Old\n")

    def _fake_override(**kw):
        seen_sim_blocks.append(kw["sim_prompt_block"])
        return {
            "promoted": True,
            "repaired": False,
            "reason": "soft_hurt_passed",
            "gate": SimpleNamespace(
                promoted=True, repaired=False, reason="soft_hurt_passed",
                net_gain=8.0, hurt_penalty=0.0, helped_count=1, hurt_count=0,
            ),
            "winner": SimpleNamespace(root_cause="rc", problem_id="", what="edit", predicted=()),
            "final_content": "---\nname: deploy-helper\n---\n# New\n[iff prod] verify\n",
            "final_what": "edit",
        }

    monkeypatch.setattr(rt_mod, "run_override_evolution_round", _fake_override)
    rt_ov_off = _make_rt(populated_dir, sim_history_enabled=False, mode="override")
    res_ov = rt_ov_off.on_pre_background_review(
        session_id="s-ov-off", review_skills=True, review_memory=False,
        model="claude-sonnet-4-6", provider="anthropic", skills_loaded=["deploy-helper"],
    )
    assert res_ov == {"action": "skip", "reason": "hermes-sim-guard override mode"}
    assert seen_sim_blocks == [""]

    tel = TelemetryStore(populated_dir / "telemetry.jsonl")
    gates = tel.read_events(event_type="gate_decision")
    epochs = tel.read_events(event_type="skill_edit_epoch")
    assert len(gates) == 1 and gates[0]["sim_history_enabled"] is False
    assert len(epochs) == 1 and epochs[0]["sim_history_enabled"] is False
