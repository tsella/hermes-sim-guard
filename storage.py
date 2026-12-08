"""Locked persistence, atomic JSON/JSONL I/O, tail reading, and secret redaction."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

try:
    from .constants import (
        JSONL_COMPACT_BYTE_FLOOR_PER_LINE,
        JSONL_TAIL_CHUNK_BYTES,
        MAX_CORRUPT_BACKUPS,
        REDACT_BOUNDARY_MARGIN_CHARS,
        STORE_DIR_MODE,
        STORE_FILE_MODE,
    )
except ImportError:
    from constants import (
        JSONL_COMPACT_BYTE_FLOOR_PER_LINE,
        JSONL_TAIL_CHUNK_BYTES,
        MAX_CORRUPT_BACKUPS,
        REDACT_BOUNDARY_MARGIN_CHARS,
        STORE_DIR_MODE,
        STORE_FILE_MODE,
    )

logger = logging.getLogger("hermes_sim_guard")

# Process-wide non-reentrant thread locks keyed by resolved lockfile path.
_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}
_APPEND_COUNTS: dict[str, int] = {}
_COMPACT_CHECK_INTERVAL = 32

# Scrubbing & defensive fallback redaction regexes (used when Hermes's agent.redact is unavailable).
_TASK_ID_SCRUB_RE = re.compile(r"\b(?:sess|task|turn|run|req)[_-][a-zA-Z0-9_-]{3,}\b")
_FALLBACK_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:sk-[a-zA-Z0-9_-]{16,}|gh[pousr]_[a-zA-Z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,})\b"), "<redacted:token>"),
    (re.compile(r"(?i)\b(bearer\s+)[a-zA-Z0-9._~+/=-]{12,}"), r"\1<redacted:token>"),
    (re.compile(r"(?i)\b([a-z0-9_.-]*(?:api[_-]?key|secret|token|password|passwd|auth[_-]?token)[a-z0-9_.-]*\s*[:=]\s*)['\"]?[^\s'\",;}{]{6,}['\"]?"), r"\1<redacted>"),
    (re.compile(r"(https?://)([^/\s:@]+:[^/\s@]+@)"), r"\1<redacted>@"),
    (re.compile(r"(?i)([?&](?:api_key|apikey|token|access_token|secret|key|auth|password|sig|signature)=)[^&\s#]+"), r"\1<redacted>"),
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def sanitize_utf8(text: str) -> str:
    """Replace lone UTF-16 surrogates so UTF-8 encoding/hashing/persistence never raises UnicodeEncodeError."""
    return _SURROGATE_RE.sub("\ufffd", text or "")


def now_iso() -> str:
    """UTC ISO-8601 timestamp with second precision."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_prefix(text: str, length: int = 16) -> str:
    """Return a hex SHA-256 prefix for deterministic non-cryptographic grouping/fingerprinting."""
    return hashlib.sha256(sanitize_utf8(text or "").encode("utf-8")).hexdigest()[:length]


def safe_finite_float(
    val: Any,
    default: float = 0.0,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    """Parse ``val`` as a finite float (rejecting bool/NaN/Inf), optionally clamped."""
    if isinstance(val, bool) or val is None:
        return default
    try:
        parsed = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(parsed):
        return default
    if minimum is not None and parsed < minimum:
        parsed = minimum
    if maximum is not None and parsed > maximum:
        parsed = maximum
    return parsed


def scrub_ids(text: str) -> str:
    """Scrub task/session identifiers to ``<TASK_ID>`` before cross-task reuse."""
    return _TASK_ID_SCRUB_RE.sub("<TASK_ID>", text or "")


def redact_text(text: str, *, ctx: Any = None) -> str:
    """Redact credentials, tokens, and URL secrets via Hermes's public redactor or fallback.

    Prefers in-process ``agent.redact.redact_sensitive_text`` (whitelisted in Hermes's
    public plugin API) to avoid per-item IPC overhead under ``plugins.isolation: host``.
    """
    raw = str(text or "")
    if not raw:
        return ""
    try:
        from agent.redact import redact_sensitive_text

        redacted = redact_sensitive_text(
            raw,
            force=True,
            file_read=True,
            secret_file=True,
            redact_url_credentials=True,
        )
    except Exception:
        redacted = raw
        if ctx is not None and callable(getattr(ctx, "redact_text", None)):
            try:
                redacted = str(ctx.redact_text(raw, force=True))
            except Exception:
                redacted = raw
        for pattern, repl in _FALLBACK_SECRET_PATTERNS:
            redacted = pattern.sub(repl, redacted)
    return _CONTROL_CHARS_RE.sub("", sanitize_utf8(redacted))


def redact_and_clip(text: str, max_chars: int, *, ctx: Any = None) -> str:
    """Redact credentials over a wider boundary window BEFORE slicing to ``max_chars``.

    Prevents secrets or credentialed URLs straddling ``max_chars`` from being chopped
    mid-token and escaping redaction regexes.
    """
    raw = str(text or "")
    if not raw or max_chars <= 0:
        return ""
    window = raw[: max_chars + REDACT_BOUNDARY_MARGIN_CHARS]
    return redact_text(window, ctx=ctx)[:max_chars]


def _ensure_private_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(directory, STORE_DIR_MODE)
    except OSError:
        pass


def _bump_append_count(path: Path) -> int:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        count = _APPEND_COUNTS.get(key, 0) + 1
        if len(_APPEND_COUNTS) > 1024 and key not in _APPEND_COUNTS:
            _APPEND_COUNTS.clear()
        _APPEND_COUNTS[key] = count
        return count


def _thread_lock_for(lock_path: Path) -> threading.Lock:
    key = str(lock_path.resolve())
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def path_lock(target_path: Path) -> Iterator[None]:
    """Exclusive cross-thread + cross-process lock on a sibling ``.lock`` file.

    Uses a non-reentrant per-path thread lock paired with an advisory OS file lock
    (``fcntl.flock`` on POSIX, ``msvcrt.locking`` on Windows) on ``.<name>.lock``
    so atomic ``os.replace`` on ``target_path`` never invalidates the lock inode.
    Never call recursively for the same ``target_path``.
    """
    _ensure_private_dir(target_path.parent)
    lock_path = target_path.with_name(f".{target_path.name}.lock")
    tlock = _thread_lock_for(lock_path)
    with tlock:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, STORE_FILE_MODE)
        try:
            _acquire_os_lock(fd)
            try:
                yield
            finally:
                _release_os_lock(fd)
        finally:
            os.close(fd)


def _acquire_os_lock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)


def _release_os_lock(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def atomic_write_text(path: Path, text: str, *, private_parent: bool = True) -> None:
    """Atomically write UTF-8 text to ``path`` with owner-only ``0o600`` permissions.

    Set ``private_parent=False`` for user-chosen export targets outside plugin storage so
    existing user directories (e.g. ``$HOME`` or ``cwd``) do not have their mode altered.
    """
    if private_parent:
        _ensure_private_dir(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            try:
                os.chmod(tmp_path, STORE_FILE_MODE)
            except OSError:
                pass
            fh.write(sanitize_utf8(text))
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
        try:
            os.chmod(path, STORE_FILE_MODE)
        except OSError:
            pass
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _quarantine_corrupt_file(path: Path) -> None:
    """Move a corrupt JSON file aside under the exclusive lock, capping backup count."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup = path.with_name(f"{path.name}.corrupt.{stamp}")
    suffix = 1
    while backup.exists():
        backup = path.with_name(f"{path.name}.corrupt.{stamp}.{suffix}")
        suffix += 1
    try:
        os.replace(path, backup)
        try:
            os.chmod(backup, STORE_FILE_MODE)
        except OSError:
            pass
        logger.warning("sim_guard_corrupt_json_quarantined store=%s", path.name)
    except OSError as exc:
        logger.warning("sim_guard_corrupt_quarantine_failed store=%s err=%s", path.name, type(exc).__name__)
        return

    # Cap total corrupt backups for this store so repeated corruption cannot fill disk.
    try:
        backups = sorted(
            path.parent.glob(f"{path.name}.corrupt.*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in backups[MAX_CORRUPT_BACKUPS:]:
            stale.unlink(missing_ok=True)
    except OSError:
        pass


def read_json_safe(path: Path, default_factory: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Read-only JSON loader that never creates lockfiles or mutates disk."""
    if not path.exists():
        return default_factory()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default_factory()
    return raw if isinstance(raw, dict) else default_factory()


def update_json_locked(
    path: Path,
    default_factory: Callable[[], dict[str, Any]],
    mutator: Callable[[dict[str, Any]], Any],
) -> Any:
    """Atomically load, mutate, and persist a JSON dict store under ``path_lock``.

    - Missing file -> initializes from ``default_factory()``.
    - Corrupt JSON / wrong top-level type -> quarantines to ``.corrupt.<ts>`` and resets.
    - Transient ``OSError`` reading an existing file -> propagates without overwriting disk.
    - If ``mutator`` returns ``(result, should_save)`` with ``should_save is False``,
      skips rewriting disk; otherwise writes atomically with ``allow_nan=False``.
    """
    with path_lock(path):
        if not path.exists():
            data = default_factory()
        else:
            # Let OSError propagate so transient read failures NEVER wipe durable state.
            raw_bytes = path.read_bytes()
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                _quarantine_corrupt_file(path)
                data = default_factory()
            else:
                if not isinstance(parsed, dict):
                    _quarantine_corrupt_file(path)
                    data = default_factory()
                else:
                    data = parsed

        outcome = mutator(data)
        should_save = True
        result = outcome
        if isinstance(outcome, tuple) and len(outcome) == 2 and isinstance(outcome[1], bool):
            result, should_save = outcome
        if should_save:
            serialized = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            atomic_write_text(path, serialized)
        return result


def read_jsonl_tail(
    path: Path,
    *,
    limit: Optional[int] = None,
    predicate: Optional[Callable[[dict[str, Any]], bool]] = None,
) -> list[dict[str, Any]]:
    """Read-only JSONL reader with O(limit) reverse chunk scanning when ``limit`` is set.

    Never creates lockfiles or modifies disk. ``limit=0`` returns ``[]``.
    """
    if limit is not None and limit <= 0:
        return []
    if not path.exists():
        return []

    if limit is None:
        return _read_jsonl_full(path, predicate=predicate)

    matched_rev: list[dict[str, Any]] = []
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            pos = fh.tell()
            carry = b""
            while pos > 0 and len(matched_rev) < limit:
                read_size = min(JSONL_TAIL_CHUNK_BYTES, pos)
                pos -= read_size
                fh.seek(pos)
                chunk = fh.read(read_size) + carry
                lines = chunk.split(b"\n")
                carry = lines[0] if pos > 0 else b""
                tail_lines = lines[1:] if pos > 0 else lines
                for raw_line in reversed(tail_lines):
                    if not raw_line.strip():
                        continue
                    try:
                        obj = json.loads(raw_line.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        continue
                    if isinstance(obj, dict) and (predicate is None or predicate(obj)):
                        matched_rev.append(obj)
                        if len(matched_rev) >= limit:
                            break
            if pos == 0 and carry.strip() and len(matched_rev) < limit:
                try:
                    obj = json.loads(carry.decode("utf-8"))
                    if isinstance(obj, dict) and (predicate is None or predicate(obj)):
                        matched_rev.append(obj)
                except (UnicodeDecodeError, ValueError):
                    pass
    except OSError:
        return []
    matched_rev.reverse()
    return matched_rev


def _read_jsonl_full(
    path: Path,
    *,
    predicate: Optional[Callable[[dict[str, Any]], bool]] = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("rb") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if isinstance(obj, dict) and (predicate is None or predicate(obj)):
                    rows.append(obj)
    except OSError:
        return []
    return rows


def append_jsonl_locked(
    path: Path,
    record: dict[str, Any],
    *,
    max_lines: Optional[int] = None,
    keep_lines: Optional[int] = None,
    preserve_predicate: Optional[Callable[[dict[str, Any]], bool]] = None,
    max_preserved: int = 0,
    dedup_check: Optional[Callable[[list[dict[str, Any]]], bool]] = None,
    dedup_tail_limit: int = 200,
) -> bool:
    """Append one JSONL record under ``path_lock`` with optional dedup and bounded compaction.

    Returns ``True`` when the record was appended, or ``False`` if skipped by ``dedup_check``.
    """
    line_text = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with path_lock(path):
        if dedup_check is not None:
            recent = read_jsonl_tail(path, limit=dedup_tail_limit)
            if dedup_check(recent):
                return False

        payload_bytes = sanitize_utf8(line_text).encode("utf-8")
        file_size = 0
        fd = os.open(str(path), os.O_CREAT | os.O_WRONLY | os.O_APPEND, STORE_FILE_MODE)
        try:
            view = memoryview(payload_bytes)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("short write to JSONL store")
                written += n
            try:
                file_size = os.fstat(fd).st_size
            except OSError:
                file_size = 0
        finally:
            os.close(fd)
        try:
            os.chmod(path, STORE_FILE_MODE)
        except OSError:
            pass

        if max_lines is not None and keep_lines is not None and max_lines > 0:
            count = _bump_append_count(path)
            # Check compaction periodically, or on first append in short-lived processes once
            # the O(1) fstat size exceeds a conservative byte floor so one-shot CLIs still compact.
            check_interval = 1 if max_lines <= _COMPACT_CHECK_INTERVAL else _COMPACT_CHECK_INTERVAL
            size_trigger = file_size >= (max_lines * JSONL_COMPACT_BYTE_FLOOR_PER_LINE)
            if (count % check_interval == 0) or (count == 1 and size_trigger):
                _compact_jsonl_unlocked(
                    path,
                    max_lines=max_lines,
                    keep_lines=keep_lines,
                    preserve_predicate=preserve_predicate,
                    max_preserved=max_preserved,
                )
    return True


def _compact_jsonl_unlocked(
    path: Path,
    *,
    max_lines: int,
    keep_lines: int,
    preserve_predicate: Optional[Callable[[dict[str, Any]], bool]],
    max_preserved: int,
) -> None:
    """Compact JSONL in-place (caller MUST hold ``path_lock(path)``), skipping corrupt UTF-8 lines."""
    raw_lines: list[str] = []
    try:
        with path.open("rb") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    decoded = stripped.decode("utf-8")
                    json.loads(decoded)
                except (UnicodeDecodeError, ValueError):
                    continue
                raw_lines.append(decoded)
    except OSError:
        return
    if len(raw_lines) <= max_lines:
        return

    tail_start = max(0, len(raw_lines) - keep_lines)
    preserved_head: list[str] = []
    if preserve_predicate is not None and max_preserved > 0:
        for ln in raw_lines[:tail_start]:
            try:
                obj = json.loads(ln)
            except ValueError:
                continue
            if isinstance(obj, dict) and preserve_predicate(obj):
                preserved_head.append(ln)
        if len(preserved_head) > max_preserved:
            preserved_head = preserved_head[-max_preserved:]

    kept = preserved_head + raw_lines[tail_start:]
    atomic_write_text(path, "\n".join(kept) + "\n")
