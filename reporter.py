"""Drop-in Telemetry CLI & Report Generator (``/hermes-sim-stats`` & ``hermes sim-stats``).

Works three ways:
  1. In-session slash command ``/hermes-sim-stats [subcommand] [flags]`` (export scoped to plugin data dir)
  2. Hermes CLI subcommand ``hermes sim-stats [subcommand] [flags]``
  3. Standalone drop-in CLI: ``python3 reporter.py --data-dir <path> [subcommand] [flags]``
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any, NoReturn, Optional

try:
    from .constants import (
        DEFAULT_ATTRIBUTION_WINDOW,
        DEFAULT_PLAYBOOK_MAX_CHARS,
        DEFAULT_REJECTION_LEDGER_WINDOW,
        REJECTION_LEDGER_FILENAME,
        REPORT_SUMMARY_RECENT_EPOCHS,
        RESERVED_STORE_FILENAMES,
        SIM_MEMORY_FILENAME,
        TELEMETRY_FILENAME,
    )
    from .guard_propose_gate import RejectionLedger
    from .sim_memory import SimMemoryStore
    from .storage import atomic_write_text
    from .telemetry import TelemetryStore, compute_rolling_attribution
except ImportError:
    from constants import (
        DEFAULT_ATTRIBUTION_WINDOW,
        DEFAULT_PLAYBOOK_MAX_CHARS,
        DEFAULT_REJECTION_LEDGER_WINDOW,
        REJECTION_LEDGER_FILENAME,
        REPORT_SUMMARY_RECENT_EPOCHS,
        RESERVED_STORE_FILENAMES,
        SIM_MEMORY_FILENAME,
        TELEMETRY_FILENAME,
    )
    from guard_propose_gate import RejectionLedger
    from sim_memory import SimMemoryStore
    from storage import atomic_write_text
    from telemetry import TelemetryStore, compute_rolling_attribution


class _SlashParseError(ValueError):
    """Raised by ``_SilentArgumentParser`` instead of printing to stderr and exiting."""


class _SlashHelpRequested(Exception):
    """Raised when ``--help`` / ``-h`` is requested inside a slash command."""


class _SilentArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that never writes to stderr/stdout or raises ``SystemExit``."""

    def error(self, message: str) -> NoReturn:
        raise _SlashParseError(message)

    def exit(self, status: int = 0, message: Optional[str] = None) -> NoReturn:
        if status == 0:
            raise _SlashHelpRequested()
        raise _SlashParseError((message or "").strip() or "invalid arguments")

    def print_help(self, file: Any = None) -> None:
        raise _SlashHelpRequested()


def _fmt(val: Any, suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, float):
        spec = "+.2f" if signed else ".2f"
        return f"{val:{spec}}{suffix}"
    return f"{val}{suffix}"


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100.0:.1f}%"


def _md_cell(val: Any) -> str:
    """Escape pipes and newlines so dynamic values cannot break Markdown table rows."""
    return str(val or "").replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _is_reserved_store_filename(name: str) -> bool:
    low = (name or "").lower()
    return (
        low in {f.lower() for f in RESERVED_STORE_FILENAMES}
        or low.endswith(".lock")
        or ".corrupt." in low
    )


def _resolve_export_path(
    raw_export: str,
    *,
    default_data_dir: Path,
    restrict_to_data_dir: bool,
) -> tuple[Optional[Path], Optional[str]]:
    """Validate and resolve an ``--export`` destination path safely."""
    raw = (raw_export or "").strip()
    if not raw or "\x00" in raw:
        return None, "Invalid export path."

    candidate = Path(raw).expanduser()
    if restrict_to_data_dir:
        root = default_data_dir.resolve()
        if not candidate.is_absolute():
            candidate = root / candidate
        # Reject symlinks anywhere along the target path or at the target itself.
        if candidate.is_symlink():
            return None, "Refusing to export through a symbolic link."
        try:
            resolved_parent = candidate.parent.resolve()
            resolved_target = resolved_parent / candidate.name
        except OSError:
            return None, "Unable to resolve export path."
        if resolved_target.is_symlink():
            return None, "Refusing to export through a symbolic link."
        if not resolved_target.is_relative_to(root):
            return None, "Slash command --export paths must stay inside the plugin data directory."
        if _is_reserved_store_filename(resolved_target.name):
            return None, f"Refusing to overwrite internal plugin store file '{resolved_target.name}'."
        if resolved_target.exists() and resolved_target.is_dir():
            return None, "Export path points to a directory."
        target = resolved_target
    else:
        if candidate.is_symlink():
            return None, "Refusing to export through a symbolic link."
        base = candidate if candidate.is_absolute() else (Path.cwd() / candidate)
        try:
            resolved_parent = base.parent.resolve()
            target = resolved_parent / base.name
        except OSError:
            return None, "Unable to resolve export path."
        if target.is_symlink():
            return None, "Refusing to export through a symbolic link."
        if target.exists() and target.is_dir():
            return None, "Export path points to a directory."
        if _is_reserved_store_filename(target.name) and target.parent == default_data_dir.resolve():
            return None, f"Refusing to overwrite internal plugin store file '{target.name}'."

    # Honor Hermes's public file-safety write policy when running inside Hermes.
    try:
        from agent.file_safety import get_write_denied_error

        denied = get_write_denied_error(str(target))
        if denied:
            return None, "Export path is blocked by file safety policy."
    except ImportError:
        pass

    return target, None


def build_report_data(
    *,
    data_dir: Path,
    window: int = DEFAULT_ATTRIBUTION_WINDOW,
    skill: Optional[str] = None,
    playbook_max_chars: int = DEFAULT_PLAYBOOK_MAX_CHARS,
) -> dict[str, Any]:
    telemetry = TelemetryStore(data_dir / TELEMETRY_FILENAME)
    sim = SimMemoryStore(data_dir / SIM_MEMORY_FILENAME)
    rejections = RejectionLedger(data_dir / REJECTION_LEDGER_FILENAME)
    events = telemetry.read_events()
    sim_stats = sim.summary_stats()
    attribution = compute_rolling_attribution(
        events,
        sim_stats=sim_stats,
        window=max(1, int(window)),
        skill_filter=skill,
        playbook_max_chars=playbook_max_chars,
    )
    return {
        "data_dir": str(data_dir),
        "attribution": attribution,
        "sim": sim.load(),
        "sim_stats": sim_stats,
        "recent_rejections": rejections.read_recent(limit=DEFAULT_REJECTION_LEDGER_WINDOW, skill=skill),
    }


def _render_json_payload(bundle: dict[str, Any], *, section: str) -> dict[str, Any]:
    if section == "sim":
        return {"sim_stats": bundle["sim_stats"], "sim": bundle["sim"]}
    if section == "guard":
        return {
            "guard": bundle["attribution"]["metrics"]["2_directional_regret_gate"],
            "recent_rejections": bundle["recent_rejections"],
        }
    return bundle["attribution"]


def render_text_report(bundle: dict[str, Any], *, section: str = "summary") -> str:
    attr = bundle["attribution"]
    m = attr["metrics"]
    m1 = m["1_checklist_obedience"]
    m2 = m["2_directional_regret_gate"]
    m3 = m["3_sim_calibration_transfer"]
    m4 = m["4_execution_efficiency"]
    m5 = m["5_skill_hygiene_reuse"]

    header = f"Hermes SIM + GUARD Telemetry (rolling window W={attr['window']}"
    if attr.get("skill_filter"):
        header += f", skill={attr['skill_filter']}"
    header += f", events={attr['event_count']})"

    if section == "sim":
        return _render_sim_section(header, bundle["sim"], bundle["sim_stats"])
    if section == "guard":
        return _render_guard_section(header, m1, m2, bundle["recent_rejections"])
    if section == "attribution":
        return _render_epochs_section(header, attr.get("epochs") or [])

    lines = [
        header,
        "=" * len(header),
        "",
        "5 Core Quantitative Metrics (Rolling Pre -> Post Attribution):",
        f"  1. Checklist Obedience : S={_fmt(m1['overall_score'])} (Pre {_fmt(m1['pre_score'])} -> Post {_fmt(m1['post_score'])}, delta {_fmt(m1['delta_score'], signed=True)}) | "
        f"Strict={_fmt(m1['overall_strict'])} (delta {_fmt(m1['delta_strict'], signed=True)}) [n={m1['turns_graded']}]",
        f"  2. Directional Regret  : mean_delta_hurt={_fmt(m2['mean_delta_hurt'])} | hurt/help={_fmt(m2['hurt_to_help_ratio'])} | "
        f"Soft-HURT accept={_fmt_pct(m2['accept_rate'])} ({m2['promoted']}/{m2['gate_evaluations']}, repaired={m2['repaired']}, rollbacks={m2['rollbacks']})",
        f"  3. SIM Calibration     : precision={_fmt_pct(m3['prediction_precision'])} | reuse={_fmt_pct(m3['diagnosis_reuse_rate'])} | "
        f"problems={m3['problem_count']} attempts={m3['attempt_count']} | x-model delta={_fmt(m3['cross_model_retention_delta'], signed=True)}",
        f"  4. Execution Efficiency: tokens/turn Pre {_fmt(m4['pre_tokens_per_turn'])} -> Post {_fmt(m4['post_tokens_per_turn'])} ({_fmt(m4['delta_tokens_pct'], '%', signed=True)}) | "
        f"cache={_fmt_pct(m4['post_cache_read_ratio'])} | tool iters delta={_fmt(m4['delta_tool_iters'], signed=True)}",
        f"  5. Skill Hygiene/Reuse : reuse-after-patch={_fmt_pct(m5['reuse_after_patch_rate'])} ({m5['reuse_after_patch_hits']}/{m5['skill_loads']}) | "
        f"B_W compliance={_fmt_pct(m5['budget_compliance_rate'])} | churn/rollback={_fmt(m5['churn_rollback_ratio'])}",
    ]
    epochs = attr.get("epochs") or []
    if epochs:
        lines += ["", f"Recent Promoted Edit Epochs ({len(epochs)}):"]
        for ep in epochs[-REPORT_SUMMARY_RECENT_EPOCHS:]:
            skills = ", ".join(ep.get("skills") or []) or "general"
            lines.append(
                f"  - r{ep.get('round', '?')} [{ep.get('mode', '')}] {skills} (Pre n={ep['pre_n']} -> Post n={ep['post_n']}): "
                f"delta_S={_fmt(ep['delta_score'], signed=True)}, delta_strict={_fmt(ep['delta_strict'], signed=True)}, "
                f"delta_tokens={_fmt(ep['delta_tokens_pct'], '%', signed=True)}"
            )
    return "\n".join(lines)


def _render_sim_section(header: str, sim_data: dict[str, Any], stats: dict[str, Any]) -> str:
    lines = [
        f"{header} — SIM Root-Cause Ledger",
        "=" * (len(header) + 25),
        f"Problems: {stats['problem_count']} | Attempts: {stats['attempt_count']} "
        f"(accepted={stats['accepted_attempts']}, rejected={stats['rejected_attempts']}) | "
        f"Precision: {_fmt_pct(stats['prediction_precision'])} | Reuse: {_fmt_pct(stats['diagnosis_reuse_rate'])}",
    ]
    for prob in sim_data.get("problems") or []:
        lines.append(f"\n[{prob.get('id', '?')}] {prob.get('name', '')} (opened r{prob.get('opened_round', '?')})")
        for att in (prob.get("attempts") or [])[-REPORT_SUMMARY_RECENT_EPOCHS:]:
            tag = "OK" if att.get("accepted") else "REJ"
            lines.append(
                f"  r{att.get('round')} [{tag} {att.get('provider', '')}/{att.get('model', '')}] "
                f"skills={','.join(att.get('skills') or []) or '-'} | {str(att.get('what', ''))[:120]} "
                f"| fixed={len(att.get('fixed') or [])}/{len(att.get('predicted') or [])}"
            )
    return "\n".join(lines)


def _render_guard_section(
    header: str,
    m1: dict[str, Any],
    m2: dict[str, Any],
    rejections: list[dict[str, Any]],
) -> str:
    lines = [
        f"{header} — GUARD Regret & Soft-HURT Gate",
        "=" * (len(header) + 33),
        f"Graded turns: {m1['turns_graded']} | Mean S: {_fmt(m1['overall_score'])} | Strict S: {_fmt(m1['overall_strict'])}",
        f"Gate evals: {m2['gate_evaluations']} | Promoted: {m2['promoted']} (repaired={m2['repaired']}) | "
        f"Rejected: {m2['rejected']} | Rollbacks: {m2['rollbacks']} | Hurt/Help: {_fmt(m2['hurt_to_help_ratio'])}",
    ]
    if rejections:
        lines.append("\nActive Rejection Ledger (most recent):")
        for r in rejections:
            lines.append(
                f"  - r{r.get('round', '?')} skill={r.get('skill', '?')} gain={_fmt(r.get('net_gain'), signed=True)} "
                f"hurt={_fmt(r.get('hurt'))} reason={r.get('reason', '')} | {str(r.get('excerpt', ''))[:100]}"
            )
    else:
        lines.append("\nActive Rejection Ledger: empty")
    return "\n".join(lines)


def _render_epochs_section(header: str, epochs: list[dict[str, Any]]) -> str:
    lines = [f"{header} — Rolling Pre/Post Edit Epochs", "=" * (len(header) + 31)]
    if not epochs:
        lines.append("No promoted skill edit epochs recorded yet.")
        return "\n".join(lines)
    for ep in epochs:
        skills = ", ".join(ep.get("skills") or []) or "general"
        lines.append(
            f"- r{ep.get('round', '?')} {ep.get('ts', '')} [{ep.get('mode', '')}] {skills} "
            f"(Pre n={ep['pre_n']} -> Post n={ep['post_n']}): "
            f"S {_fmt(ep['pre_score'])}->{_fmt(ep['post_score'])} ({_fmt(ep['delta_score'], signed=True)}), "
            f"Strict {_fmt(ep['pre_strict'])}->{_fmt(ep['post_strict'])} ({_fmt(ep['delta_strict'], signed=True)}), "
            f"Tokens {_fmt(ep['delta_tokens_pct'], '%', signed=True)}, Iters {_fmt(ep['delta_iters'], signed=True)}"
        )
    return "\n".join(lines)


def render_markdown_report(bundle: dict[str, Any]) -> str:
    """Full Markdown telemetry report suitable for saving to disk or sharing."""
    attr = bundle["attribution"]
    m = attr["metrics"]
    m1 = m["1_checklist_obedience"]
    m2 = m["2_directional_regret_gate"]
    m3 = m["3_sim_calibration_transfer"]
    m4 = m["4_execution_efficiency"]
    m5 = m["5_skill_hygiene_reuse"]

    lines = [
        "# Hermes SIM + GUARD Self-Improvement Report",
        "",
        f"- **Generated:** `{attr['generated_at']}`",
        f"- **Rolling Window:** `W = {attr['window']}` turns",
        f"- **Skill Filter:** `{_md_cell(attr.get('skill_filter') or 'all')}`",
        f"- **Total Telemetry Events:** `{attr['event_count']}`",
        "",
        "## 5 Core Quantitative Metrics (Rolling Pre vs Post)",
        "",
        "| # | Metric | Pre | Post | Delta / Health |",
        "|---|--------|-----|------|----------------|",
        f"| 1 | Checklist Obedience (`S` / `S_strict`) | {_fmt(m1['pre_score'])} / {_fmt(m1['pre_strict'])} | {_fmt(m1['post_score'])} / {_fmt(m1['post_strict'])} | **{_fmt(m1['delta_score'], signed=True)}** / **{_fmt(m1['delta_strict'], signed=True)}** (`n={m1['turns_graded']}`) |",
        f"| 2 | Directional Regret & Soft-HURT Gate | hurt/help={_fmt(m2['hurt_to_help_ratio'])} | accept={_fmt_pct(m2['accept_rate'])} | mean Δhurt={_fmt(m2['mean_delta_hurt'])}, rollbacks={m2['rollbacks']}/{m2['gate_evaluations']} |",
        f"| 3 | SIM Calibration & Transfer | problems={m3['problem_count']} | reuse={_fmt_pct(m3['diagnosis_reuse_rate'])} | precision={_fmt_pct(m3['prediction_precision'])}, x-model Δ={_fmt(m3['cross_model_retention_delta'], signed=True)} |",
        f"| 4 | Execution Efficiency (Tokens / Iters) | {_fmt(m4['pre_tokens_per_turn'])} tok / {_fmt(m4['pre_tool_iters'])} it | {_fmt(m4['post_tokens_per_turn'])} tok / {_fmt(m4['post_tool_iters'])} it | **{_fmt(m4['delta_tokens_pct'], '%', signed=True)}** tok, **{_fmt(m4['delta_tool_iters'], signed=True)}** it |",
        f"| 5 | Skill Hygiene & Reuse | loads={m5['skill_loads']} | reuse={_fmt_pct(m5['reuse_after_patch_rate'])} | B_W ok={_fmt_pct(m5['budget_compliance_rate'])}, churn={_fmt(m5['churn_rollback_ratio'])} |",
        "",
    ]
    epochs = attr.get("epochs") or []
    if epochs:
        lines += [
            "## Promoted Edit Epochs",
            "",
            "| Round | Skills | Mode | Pre n -> Post n | ΔS | ΔStrict | ΔTokens | ΔIters |",
            "|-------|--------|------|-----------------|----|---------|---------|--------|",
        ]
        for ep in epochs:
            skills = _md_cell(", ".join(ep.get("skills") or []) or "general")
            mode = _md_cell(ep.get("mode", ""))
            lines.append(
                f"| r{ep.get('round', '?')} | {skills} | `{mode}` | "
                f"{ep['pre_n']} → {ep['post_n']} | {_fmt(ep['delta_score'], signed=True)} | "
                f"{_fmt(ep['delta_strict'], signed=True)} | {_fmt(ep['delta_tokens_pct'], '%', signed=True)} | "
                f"{_fmt(ep['delta_iters'], signed=True)} |"
            )
        lines.append("")
    if rejections := bundle.get("recent_rejections"):
        lines += ["## Recent Soft-HURT Rejections", ""]
        for r in rejections:
            lines.append(
                f"- **r{r.get('round', '?')}** `{_md_cell(r.get('skill', '?'))}` — `{_md_cell(r.get('reason', ''))}` "
                f"(gain `{_fmt(r.get('net_gain'), signed=True)}`, hurt `{_fmt(r.get('hurt'))}`): {_md_cell(r.get('excerpt', ''))}"
            )
        lines.append("")
    return "\n".join(lines)


def build_arg_parser(
    prog: str = "hermes sim-stats",
    *,
    silent: bool = False,
    include_data_dir: bool = True,
) -> argparse.ArgumentParser:
    parser_cls = _SilentArgumentParser if silent else argparse.ArgumentParser
    parser = parser_cls(prog=prog, add_help=True)
    parser.add_argument(
        "section",
        nargs="?",
        default="summary",
        choices=("summary", "attribution", "sim", "guard", "report"),
        help="Report view to render (default: summary)",
    )
    parser.add_argument("--window", "-w", type=int, default=None, help="Rolling Pre/Post window W (default: 20)")
    parser.add_argument("--skill", "-s", type=str, default=None, help="Filter attribution to one skill name")
    parser.add_argument(
        "--format",
        "-f",
        dest="fmt",
        choices=("text", "md", "json"),
        default=None,
        help="Output format (default: text; 'report' defaults to md)",
    )
    parser.add_argument("--export", "-o", type=str, default=None, help="Write report output to file path")
    if include_data_dir:
        parser.add_argument("--data-dir", type=str, default=None, help="Override plugin data directory")
    return parser


def run_report_command(
    argv: list[str],
    *,
    default_data_dir: Path,
    default_window: int = DEFAULT_ATTRIBUTION_WINDOW,
    playbook_max_chars: int = DEFAULT_PLAYBOOK_MAX_CHARS,
    allow_data_dir_override: bool = True,
    restrict_export_to_data_dir: bool = False,
    prog: str = "/hermes-sim-stats",
) -> str:
    parser = build_arg_parser(prog, silent=True, include_data_dir=True)
    try:
        ns = parser.parse_args(argv)
    except _SlashHelpRequested:
        return parser.format_help().strip()
    except _SlashParseError as exc:
        return f"Invalid arguments: {exc}\n\n{parser.format_usage().strip()}"

    if ns.data_dir and not allow_data_dir_override:
        return "Error: --data-dir is only permitted in the local CLI."

    data_dir = Path(ns.data_dir).expanduser() if ns.data_dir else default_data_dir
    window = max(1, ns.window) if ns.window is not None else max(1, int(default_window))
    bundle = build_report_data(
        data_dir=data_dir,
        window=window,
        skill=ns.skill,
        playbook_max_chars=playbook_max_chars,
    )
    fmt = ns.fmt or ("md" if ns.section == "report" else "text")
    if fmt == "json":
        output = json.dumps(_render_json_payload(bundle, section=ns.section), indent=2, ensure_ascii=False)
    elif fmt == "md":
        output = render_markdown_report(bundle)
    else:
        output = render_text_report(bundle, section=ns.section)

    if ns.export:
        out_path, err = _resolve_export_path(
            ns.export,
            default_data_dir=data_dir,
            restrict_to_data_dir=restrict_export_to_data_dir,
        )
        if err or out_path is None:
            return f"Export rejected: {err}"
        try:
            atomic_write_text(out_path, output + "\n", private_parent=False)
        except OSError as exc:
            return f"Export failed ({type(exc).__name__})."
        return f"Report written to {out_path}\n\n{output}"
    return output


def handle_slash_command(
    raw_args: str,
    *,
    default_data_dir: Path,
    default_window: int = DEFAULT_ATTRIBUTION_WINDOW,
    playbook_max_chars: int = DEFAULT_PLAYBOOK_MAX_CHARS,
) -> str:
    """Handle in-session ``/hermes-sim-stats`` with strict data-dir & export confinement."""
    try:
        argv = shlex.split(raw_args or "")
    except ValueError as exc:
        return f"Invalid arguments: {exc}"
    return run_report_command(
        argv,
        default_data_dir=default_data_dir,
        default_window=default_window,
        playbook_max_chars=playbook_max_chars,
        allow_data_dir_override=False,
        restrict_export_to_data_dir=True,
        prog="/hermes-sim-stats",
    )


def main(argv: Optional[list[str]] = None) -> int:
    """Standalone drop-in CLI entrypoint."""
    parser = build_arg_parser("hermes-sim-stats", silent=False, include_data_dir=True)
    ns = parser.parse_args(argv)
    data_dir = Path(ns.data_dir).expanduser() if ns.data_dir else Path.cwd()
    window = max(1, ns.window) if ns.window is not None else DEFAULT_ATTRIBUTION_WINDOW
    bundle = build_report_data(data_dir=data_dir, window=window, skill=ns.skill)
    fmt = ns.fmt or ("md" if ns.section == "report" else "text")
    if fmt == "json":
        text = json.dumps(_render_json_payload(bundle, section=ns.section), indent=2, ensure_ascii=False)
    elif fmt == "md":
        text = render_markdown_report(bundle)
    else:
        text = render_text_report(bundle, section=ns.section)

    if ns.export:
        out_path, err = _resolve_export_path(
            ns.export,
            default_data_dir=data_dir,
            restrict_to_data_dir=False,
        )
        if err or out_path is None:
            print(f"Export rejected: {err}", file=sys.stderr)
            return 2
        try:
            atomic_write_text(out_path, text + "\n", private_parent=False)
        except OSError as exc:
            print(f"Export failed ({type(exc).__name__}).", file=sys.stderr)
            return 1
        print(f"Wrote {out_path}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
