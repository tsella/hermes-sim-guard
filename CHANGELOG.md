# Changelog

All notable changes to `hermes-sim-guard` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-08

### Added
- **`sim_history_enabled` config knob** (`default: true` in `plugin.yaml`, `config.py`, `constants.py`): First-class toggle to suppress injecting SIM root-cause experiment history into `pre_background_review` (`augment+gate` and `override` modes) and `pre_curator_run` prompts while keeping GUARD regret bundles, Soft-HURT gating, and telemetry identical — enabling clean paired history-on vs history-off A/B ablations against the same pre-populated profile without wiping `sim_memory.json`.
- **Ablation telemetry tagging**: `gate_decision` and `skill_edit_epoch` events now record `sim_history_enabled` so paired A/B runs can be sliced cleanly in `telemetry.jsonl`.
- **Ablation regression tests**: Added `test_sim_history_enabled_ablation_flag` verifying prompt parity with an empty SIM store across `augment+gate`, `override`, and `curator` paths.

## [0.2.0] - 2026-12-07

Comprehensive security, concurrency, performance, and public-API architecture hardening release (superseding staging commit `0.1.3`).

### Added
- **`constants.py`**: Tokenized all operational defaults, timeouts, token budgets, retention caps, clamping bounds, read-only tool allowlists, and canonical semantic checklist categories.
- **`storage.py`**: Centralized cross-thread and cross-process advisory file locking (`path_lock` on sibling `.lock` files via `fcntl.flock` / `msvcrt.locking`), atomic `0o600` temp-file writes with `fsync` and `allow_nan=False`, O(W) reverse-chunked JSONL tail reading (`read_jsonl_tail`), bounded epoch-preserving JSONL compaction (including `fstat` byte-floor triggering for one-shot CLI processes), corrupt-file quarantine (`.corrupt.<ts>`, capped at 3 backups), boundary-safe secret redaction (`redact_and_clip`), and lone UTF-16 surrogate sanitization (`sanitize_utf8`).
- **`CHANGELOG.md`**: Full versioned release history.
- **Regression test suite**: Expanded `tests/test_sim_guard_plugin.py` to 16 unit and end-to-end tests covering concurrency, corrupt-file recovery, transient `OSError` preservation, slash-command security confinement, secret redaction, multi-profile/fork isolation, staged approvals, attribution math, and non-UTF-8 / surrogate edge cases.

### Changed
- **Public-API-only rollback (`0` validator warnings, `plugins.isolation: host` safe)**: Replaced private `tools.skill_ledger` imports with public `tools.skills_tool` pre-edit snapshotting and `ctx.dispatch_tool("skill_manage", ...)` rollback, verifying `success is True and not staged` and suppressing self-induced `on_skill_lifecycle` telemetry.
- **Host-isolation IPC efficiency**: Removed `**_kwargs` from all 10 hook handlers in `runtime.py` so Hermes strips unused heavy payloads (`conversation_history`, `response`, `prompt`) before crossing host IPC, and added a 5-second per-profile `SimGuardConfig` cache.
- **Canonical checklist criteria**: Normalized LLM-derived checklist IDs to a canonical semantic taxonomy (`sem_*`) instead of positional `req_1`..`req_5` IDs so unrelated turns never collide in `RegretBundle` or SIM outcome backfill.
- **SIM prompt rendering**: Prioritizes the newest rounds within `max_chars` budget instead of truncating recent history off the end.
- **JSON report output**: `--format json` now returns section-specific payloads for `sim` and `guard` views.
- **Metric #2 (`hurt_to_help_ratio`)**: Returns `null` (`n/a`) instead of `float(hurt_count)` when `hurt_count > 0` and `helped_count == 0`.

### Fixed
- **Live Hermes `post_background_review` schema**: `_classify_skill_tool_calls` now handles Hermes's flat `{"tool": "skill_manage", "action": ..., "name": ..., "success": ...}` records (ignoring `success: false`) alongside nested test fixtures.
- **Multi-profile & detached fork isolation**: Scoped in-memory `_turns` and `_pending_review_snapshots` by `(data_dir, turn_id/session_id)` with TTL and max-capacity eviction; filtered detached forks (`ctx.fork_origin()`) and delegated children (`ctx.in_delegated_child()`) on turn hooks.
- **Multimodal messages & tool error detection**: Extracted plain text blocks from multimodal `user_message` lists (skipping base64 image payloads), honored Hermes's native `post_tool_call` `status` (failing closed on `timeout`/`blocked`/`cancelled`/`error`), exempted read/search tools from raw-text error regexes, switched retry-loop detection to consecutive failures, and skipped failed `skill_view` calls from `skills_loaded`.
- **SIM backfill & deduplication**: Stopped empty `skills_loaded` turns from backfilling skill-scoped attempts, eliminated double-counting in `passed`/`total`, sorted merged attempts by round, returned canonical problem IDs after deduplication, and pruned dangling aliases during compaction.
- **Attribution & regret math**: Excluded unpaired epochs (`post_n == 0`) from aggregate Pre/Post deltas, bounded adjacent per-skill epoch windows against overlap, fixed contiguous-run transfer retention deltas, isolated `rejected_turns` regret baselines, and guarded against `None`/`NaN` values.
- **Config & Soft-HURT safety**: Rejected `bool`/`NaN`/`Inf` in `SimGuardConfig`, enforced finite `[0, 100]` critic scores, failed closed on non-finite Soft-HURT inputs, stripped YAML frontmatter before deterministic body scoping checks, and prevented false rollbacks at `100.0` baseline saturation.
- **CLI & slash argument handling**: Fixed `--window=N`, default `md` format for `hermes sim-stats report`, explicit `--format text` override, Markdown table cell escaping, and eliminated stderr output on invalid `/hermes-sim-stats` flags.
- **Override promotion integrity**: Verified `_apply_skill_edit` succeeds (and is not staged) before recording `promoted=True` or opening a `skill_edit_epoch`.
- **Corrupt / non-UTF-8 resilience**: Prevented non-UTF-8 `SKILL.md` files from aborting snapshotting of remaining skills and prevented transient `OSError` reads from wiping durable JSON stores.

### Security
- **Slash command confinement (`/hermes-sim-stats`)**: Disallowed `--data-dir` override in slash mode; restricted `--export` strictly within the profile's plugin data directory; rejected path traversal, symbolic links, directories, and case-insensitive reserved store filenames (`sim_memory.json`, `telemetry.jsonl`, `rejection_ledger.jsonl`, `strategy_pool.json`, `*.lock`, `*.corrupt.*`).
- **Preserve external directory ACLs**: CLI `--export` writes no longer `chmod 0o700` existing parent directories outside plugin storage.
- **Secret & credential redaction**: Redacted API keys, bearer tokens, credential assignments, and URL userinfo/query secrets before truncation across LLM payloads, `tool_trace`, `telemetry.jsonl`, `sim_memory.json`, `rejection_ledger.jsonl`, and `strategy_pool.json`.
- **SHA-256 fingerprinting**: Replaced `hashlib.sha1` with `hashlib.sha256` across task signatures and rejection ledger deduplication.

## [0.1.2] - 2026-11-23

### Fixed
- Accounted for `cache_write_tokens` and full `prompt_tokens` in `cache_read_ratio` and `total_tokens` (`runtime.py`).
- Aligned LLM critic preview window with `effective_size_ceiling` so legitimately large incumbent skills are not truncated before evaluation (`guard_propose_gate.py`).
- Added regression tests covering cache-ratio denominator math and large-incumbent size ceilings.

## [0.1.1] - 2026-11-23

### Fixed
- Fixed `cache_read_ratio` denominator clamping and size-gated deterministic fallback scoring for incumbents exceeding `playbook_max_chars`.

## [0.1.0] - 2026-11-19

### Added
- Initial release of `hermes-sim-guard` implementing SIM ([arXiv:2611.18856](https://arxiv.org/abs/2611.18856)) and GUARD ([arXiv:2611.23476](https://arxiv.org/abs/2611.23476)) as a standalone Hermes Agent plugin.
- Two execution modes (`augment+gate` and `override`), two dedicated auxiliary slots (`sim_reviewer`, `sim_evolver`), 10 lifecycle hooks, 5-metric rolling Pre/Post attribution engine, `/hermes-sim-stats` slash command, `hermes sim-stats` CLI subcommand, and standalone drop-in `reporter.py`.
- Layman-friendly `README.md`, paper explainers, shields.io badges, and MIT `LICENSE`.
