"""Isolated program.md agentic harness layer backed by a private tool overlay.

Supports self-improving eval loops (Karpathy's program.md / harness engineering / trace
reflection) without inheriting fleet-wide CLAUDE.md/AGENTS.md context or unrelated hooks:
  1. Loads private tool harness configs from one overlay directory (`harnesses/<tool>/`,
     containing `program.md` and optional `rubric.yaml`) and hashes their bytes.
  2. Prepares an isolated run directory outside `~/projects/` with dedicated client config
     (`CLAUDE_CONFIG_DIR` + `--setting-sources local` for Claude, `CODEX_HOME` for Codex).
  3. Verifies evaluator suites and held-out label sets stay outside the writable workspace
     and emits explicit read-only mount and deny rules.
  4. Checks and consolidates accumulated harness rules in `program.md` when they exceed the
     configured line budget.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from togi.config import Config, HarnessLayer, home_path
from togi.errors import Refusal

DEFAULT_RUN_ROOT = "~/.local/state/togi/harness-runs"
_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_PARENT_CONTEXT_FILES = ("CLAUDE.md", "AGENTS.md")


@dataclass(frozen=True)
class OverlaySnapshot:
    overlay_dir: str
    program_path: str
    program_sha256: str
    program_lines: int
    rubric_path: str | None
    rubric_sha256: str | None
    overlay_digest: str
    max_program_lines: int
    needs_pruning: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IsolatedRunSpec:
    run_id: str
    client: Literal["claude", "codex"]
    run_dir: str
    workspace_dir: str
    config_dir: str
    home_dir: str
    program_copy: str
    argv_prefix: list[str]
    env: dict[str, str]
    readonly_paths: list[str]
    deny_rules: list[str]
    overlay: OverlaySnapshot

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["overlay"] = self.overlay.to_dict()
        return data


@dataclass(frozen=True)
class PruneResult:
    program_path: str
    before_lines: int
    after_lines: int
    removed_duplicates: int
    max_program_lines: int
    needs_pruning_before: bool
    needs_pruning_after: bool
    applied: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_overlay(
    overlay_dir: Path,
    *,
    program_file: str = "program.md",
    rubric_file: str = "rubric.yaml",
    max_program_lines: int = 250,
) -> OverlaySnapshot:
    """Load `program.md` and optional `rubric.yaml` from a private harness overlay."""
    root = overlay_dir.resolve()
    if not root.is_dir():
        raise Refusal(f"harness overlay directory does not exist: {root}")
    program = root / program_file
    if not program.is_file():
        raise Refusal(f"harness overlay is missing {program_file}: {program}")
    program_bytes = program.read_bytes()
    program_sha = _sha256_bytes(program_bytes)
    program_lines = len(program_bytes.decode("utf-8", errors="replace").splitlines())

    rubric = root / rubric_file
    rubric_path: str | None = None
    rubric_sha: str | None = None
    if rubric.is_file():
        rubric_path = str(rubric)
        rubric_sha = _sha256_bytes(rubric.read_bytes())

    digest_payload = json.dumps(
        {
            "program_file": program_file,
            "program_sha256": program_sha,
            "rubric_file": rubric_file if rubric_sha else None,
            "rubric_sha256": rubric_sha,
        },
        sort_keys=True,
    ).encode("utf-8")

    return OverlaySnapshot(
        overlay_dir=str(root),
        program_path=str(program),
        program_sha256=program_sha,
        program_lines=program_lines,
        rubric_path=rubric_path,
        rubric_sha256=rubric_sha,
        overlay_digest=_sha256_bytes(digest_payload),
        max_program_lines=max_program_lines,
        needs_pruning=program_lines > max_program_lines,
    )


def _check_run_root_isolated(run_root: Path, layer: HarnessLayer) -> None:
    projects_dir = (Path.home() / "projects").resolve()
    if run_root == projects_dir or run_root.is_relative_to(projects_dir):
        raise Refusal(
            f"isolated_run_root {run_root} must live outside {projects_dir} "
            "so loop agents do not inherit fleet CLAUDE.md or hooks"
        )
    if layer.forbid_parent_context_files:
        for parent in (run_root, *run_root.parents):
            for name in _PARENT_CONTEXT_FILES:
                candidate = parent / name
                if candidate.is_file():
                    raise Refusal(
                        f"isolated_run_root {run_root} inherits parent context file {candidate}; "
                        "choose a clean run root outside fleet context directories"
                    )


def _protected_readonly_paths(cfg: Config, layer: HarnessLayer) -> list[Path]:
    paths: list[Path] = [cfg.cases_path]
    if cfg.judges.label_set:
        label_path = (cfg.root / home_path(cfg.judges.label_set)).resolve()
        paths.append(label_path)
    for raw in layer.readonly_paths:
        p = home_path(raw)
        if not p.is_absolute():
            p = cfg.root / p
        paths.append(p.resolve())
    seen: list[Path] = []
    for p in paths:
        if p not in seen:
            seen.append(p)
    return seen


def _deny_rules_for_readonly(paths: list[Path]) -> list[str]:
    rules: list[str] = []
    for target in paths:
        pattern = f"/{target}/**" if target.is_dir() else f"/{target}"
        rules.extend([f"Edit({pattern})", f"Write({pattern})"])
    return rules


def prepare_isolated_run(
    cfg: Config,
    run_id: str,
    *,
    client: Literal["claude", "codex"] | None = None,
    overlay_dir: Path | None = None,
    run_root: Path | None = None,
) -> IsolatedRunSpec:
    """Create an isolated run directory and launch spec for a self-improving loop agent."""
    if not _SAFE_RUN_ID.match(run_id):
        raise Refusal(f"invalid run_id {run_id!r}: use letters, digits, '.', '_' or '-'")

    layer = cfg.harness_layer
    chosen_client = client or layer.client
    raw_overlay = overlay_dir or (home_path(layer.overlay_dir) if layer.overlay_dir else None)
    if raw_overlay is None:
        raise Refusal("no harness overlay configured: set [harness_layer] overlay_dir or --overlay")
    overlay_path = raw_overlay if raw_overlay.is_absolute() else (cfg.root / raw_overlay)
    snapshot = load_overlay(
        overlay_path,
        program_file=layer.program_file,
        rubric_file=layer.rubric_file,
        max_program_lines=layer.max_program_lines,
    )

    raw_root = run_root or home_path(layer.isolated_run_root or DEFAULT_RUN_ROOT)
    resolved_root = raw_root.resolve()
    _check_run_root_isolated(resolved_root, layer)

    run_dir = resolved_root / run_id
    workspace_dir = run_dir / "workspace"
    home_dir = run_dir / "home"
    workspace_dir.mkdir(parents=True, exist_ok=True)
    home_dir.mkdir(parents=True, exist_ok=True)

    readonly = _protected_readonly_paths(cfg, layer)
    for protected in readonly:
        if protected == workspace_dir or protected.is_relative_to(workspace_dir):
            raise Refusal(
                f"protected path {protected} must not live inside "
                f"writable workspace {workspace_dir}"
            )

    program_copy = run_dir / layer.program_file
    program_copy.write_bytes(Path(snapshot.program_path).read_bytes())

    deny_rules = _deny_rules_for_readonly(readonly)
    env: dict[str, str] = {
        "HOME": str(home_dir),
        "TOGI_HARNESS_RUN_ID": run_id,
        "TOGI_PROGRAM_FILE": str(program_copy),
        "TOGI_OVERLAY_DIGEST": snapshot.overlay_digest,
    }
    if chosen_client == "claude":
        config_dir = run_dir / ".claude"
        config_dir.mkdir(parents=True, exist_ok=True)
        settings = {
            "hooks": {},
            "permissions": {"deny": deny_rules},
        }
        (config_dir / "settings.json").write_text(
            json.dumps(settings, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        env["CLAUDE_CONFIG_DIR"] = str(config_dir)
        argv_prefix = ["--setting-sources", "local"]
    else:
        config_dir = run_dir / ".codex"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "config.toml").write_text(
            "# Isolated togi harness loop config (no fleet hooks or global context)\n",
            encoding="utf-8",
        )
        env["CODEX_HOME"] = str(config_dir)
        argv_prefix = []

    return IsolatedRunSpec(
        run_id=run_id,
        client=chosen_client,
        run_dir=str(run_dir),
        workspace_dir=str(workspace_dir),
        config_dir=str(config_dir),
        home_dir=str(home_dir),
        program_copy=str(program_copy),
        argv_prefix=argv_prefix,
        env=env,
        readonly_paths=[str(p) for p in readonly],
        deny_rules=deny_rules,
        overlay=snapshot,
    )


def consolidate_rules(program_text: str) -> tuple[str, int]:
    """Deduplicate repeated bullet rules and collapse extra blank lines in `program.md`."""
    seen_bullets: set[str] = set()
    kept: list[str] = []
    removed = 0
    for line in program_text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("- ", "* ")):
            key = re.sub(r"\s+", " ", stripped[2:].strip().lower())
            if key in seen_bullets:
                removed += 1
                continue
            seen_bullets.add(key)
        kept.append(line.rstrip())

    collapsed: list[str] = []
    prev_blank = False
    for line in kept:
        blank = not line.strip()
        if blank and prev_blank:
            continue
        collapsed.append(line)
        prev_blank = blank

    while collapsed and not collapsed[-1].strip():
        collapsed.pop()
    return ("\n".join(collapsed) + "\n") if collapsed else "", removed


def prune_program(
    overlay_dir: Path,
    *,
    program_file: str = "program.md",
    max_program_lines: int = 250,
    apply: bool = False,
) -> PruneResult:
    """Check and optionally apply rule deduplication/consolidation to `program.md`."""
    program_path = overlay_dir.resolve() / program_file
    if not program_path.is_file():
        raise Refusal(f"program file does not exist: {program_path}")
    original = program_path.read_text(encoding="utf-8")
    before_lines = len(original.splitlines())
    consolidated, removed = consolidate_rules(original)
    after_lines = len(consolidated.splitlines())
    if apply and consolidated != original:
        program_path.write_text(consolidated, encoding="utf-8")
    return PruneResult(
        program_path=str(program_path),
        before_lines=before_lines,
        after_lines=after_lines,
        removed_duplicates=removed,
        max_program_lines=max_program_lines,
        needs_pruning_before=before_lines > max_program_lines,
        needs_pruning_after=after_lines > max_program_lines,
        applied=apply and consolidated != original,
    )
