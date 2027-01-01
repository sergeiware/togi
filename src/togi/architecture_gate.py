"""Architecture, modularity, and anti-slop refactor gate for self-improving loops.

Evaluates a candidate git diff (`base..head`) for structural regressions before a keep
verdict becomes promotable:
  - function length, cyclomatic complexity, and nesting-depth regressions (ratchet semantics:
    pre-existing debt is not blamed; newly introduced or worsened violations fail)
  - file length growth beyond the configured ceiling
  - duplicate copy-pasted function bodies across changed Python files
  - cross-module private-symbol boundary leaks (`from pkg.mod import _priv`)
  - optional external architecture/refactor command hook
"""

from __future__ import annotations

import ast
import hashlib
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from togi.config import ArchitectureGate, Config
from togi.errors import Refusal
from togi.records import ArchitectureFinding, ArchitectureGateRecord

if TYPE_CHECKING:
    from togi.compare import Arm
    from togi.records import Comparison

_BRANCH_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.ExceptHandler,
    ast.IfExp,
    ast.Match,
    ast.comprehension,
)
_NESTING_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Match,
)


@dataclass(frozen=True)
class FunctionMetrics:
    name: str
    lines: int
    complexity: int
    nesting_depth: int
    body_fingerprint: str


@dataclass(frozen=True)
class FileAnalysis:
    path: str
    lines: int
    functions: dict[str, FunctionMetrics]
    private_imports: frozenset[str]


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _commit_exists(repo_root: Path, rev: str) -> bool:
    if not rev:
        return False
    proc = _git(repo_root, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
    return proc.returncode == 0


def _git_show(repo_root: Path, rev: str, rel_path: str) -> str | None:
    """The file's text at `rev`, or None when it is absent there or is not text."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{rev}:{rel_path}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    try:
        return proc.stdout.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _changed_files(repo_root: Path, base: str, head: str) -> list[str]:
    proc = _git(repo_root, "diff", "--name-only", "--diff-filter=AM", f"{base}..{head}")
    if proc.returncode != 0:
        raise Refusal(f"architecture gate: git diff {base}..{head} failed: {proc.stderr.strip()}")
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _path_selected(rel_path: str, gate: ArchitectureGate) -> bool:
    norm = rel_path.replace("\\", "/")
    if gate.include_paths and not any(
        norm == p.rstrip("/") or norm.startswith(p.rstrip("/") + "/") for p in gate.include_paths
    ):
        return False
    return not any(
        norm == p.rstrip("/") or norm.startswith(p.rstrip("/") + "/") for p in gate.exclude_paths
    )


def _cyclomatic_complexity(node: ast.AST) -> int:
    score = 1
    for child in ast.walk(node):
        if isinstance(child, _BRANCH_NODES):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += max(0, len(child.values) - 1)
        elif isinstance(child, ast.match_case):
            score += 1
    return score


def _max_nesting(node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        next_depth = depth + 1 if isinstance(child, _NESTING_NODES) else depth
        best = max(best, _max_nesting(child, next_depth))
    return best


class _Normalizer(ast.NodeTransformer):
    """Strip identifiers, docstrings, and literal values so copy-pasted functions hash alike."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id="_v", ctx=node.ctx), node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        return ast.copy_location(ast.arg(arg="_a", annotation=None), node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        return ast.copy_location(ast.Constant(value=type(node.value).__name__), node)


def _body_fingerprint(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    stmts = list(fn.body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    wrapper = ast.Module(body=stmts, type_ignores=[])
    normalized = _Normalizer().visit(wrapper)
    dumped = ast.dump(normalized, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]


def _collect_functions(tree: ast.AST) -> dict[str, FunctionMetrics]:
    found: dict[str, FunctionMetrics] = {}

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                walk(child, f"{prefix}{child.name}.")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}{child.name}"
                end = child.end_lineno or child.lineno
                lines = max(1, end - child.lineno + 1)
                found[qual] = FunctionMetrics(
                    name=qual,
                    lines=lines,
                    complexity=_cyclomatic_complexity(child),
                    nesting_depth=_max_nesting(child, 0),
                    body_fingerprint=_body_fingerprint(child),
                )
                walk(child, f"{qual}.")

    walk(tree, "")
    return found


def _collect_private_imports(tree: ast.AST) -> frozenset[str]:
    leaks: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = "." * node.level + (node.module or "")
            for alias in node.names:
                name = alias.name
                if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
                    leaks.add(f"{mod}:{name}")
    return frozenset(leaks)


def analyze_python_source(path: str, source: str) -> FileAnalysis:
    lines = len(source.splitlines())
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError:
        return FileAnalysis(path=path, lines=lines, functions={}, private_imports=frozenset())
    return FileAnalysis(
        path=path,
        lines=lines,
        functions=_collect_functions(tree),
        private_imports=_collect_private_imports(tree),
    )


def _compare_file(
    rel_path: str,
    base_src: str | None,
    head_src: str,
    gate: ArchitectureGate,
) -> tuple[FileAnalysis | None, list[ArchitectureFinding]]:
    findings: list[ArchitectureFinding] = []
    head_lines = len(head_src.splitlines())
    base_lines = len(base_src.splitlines()) if base_src is not None else 0
    if head_lines > gate.max_file_lines and head_lines > base_lines:
        findings.append(
            ArchitectureFinding(
                category="file_length",
                path=rel_path,
                detail=(
                    f"file grew to {head_lines} lines (baseline {base_lines}, "
                    f"ceiling {gate.max_file_lines}); split cohesive responsibilities"
                ),
                baseline_value=base_lines,
                candidate_value=head_lines,
                threshold=gate.max_file_lines,
            )
        )
    if not rel_path.endswith(".py"):
        return None, findings

    head_info = analyze_python_source(rel_path, head_src)
    base_info = analyze_python_source(rel_path, base_src) if base_src is not None else None
    base_fns = base_info.functions if base_info is not None else {}

    for name, fn in sorted(head_info.functions.items()):
        prev = base_fns.get(name)
        prev_lines = prev.lines if prev is not None else 0
        if fn.lines > gate.max_function_lines and fn.lines > prev_lines:
            findings.append(
                ArchitectureFinding(
                    category="function_length",
                    path=rel_path,
                    symbol=name,
                    detail=(
                        f"{name} is {fn.lines} lines (baseline {prev_lines}, "
                        f"ceiling {gate.max_function_lines}); extract helpers"
                    ),
                    baseline_value=prev_lines,
                    candidate_value=fn.lines,
                    threshold=gate.max_function_lines,
                )
            )
        prev_cc = prev.complexity if prev is not None else 0
        if fn.complexity > gate.max_cyclomatic_complexity and fn.complexity > prev_cc:
            findings.append(
                ArchitectureFinding(
                    category="cyclomatic_complexity",
                    path=rel_path,
                    symbol=name,
                    detail=(
                        f"{name} has cyclomatic complexity {fn.complexity} (baseline {prev_cc}, "
                        f"ceiling {gate.max_cyclomatic_complexity}); simplify branches"
                    ),
                    baseline_value=prev_cc,
                    candidate_value=fn.complexity,
                    threshold=gate.max_cyclomatic_complexity,
                )
            )
        prev_depth = prev.nesting_depth if prev is not None else 0
        if fn.nesting_depth > gate.max_nesting_depth and fn.nesting_depth > prev_depth:
            findings.append(
                ArchitectureFinding(
                    category="nesting_depth",
                    path=rel_path,
                    symbol=name,
                    detail=(
                        f"{name} reaches nesting depth {fn.nesting_depth} (baseline {prev_depth}, "
                        f"ceiling {gate.max_nesting_depth}); flatten control flow"
                    ),
                    baseline_value=prev_depth,
                    candidate_value=fn.nesting_depth,
                    threshold=gate.max_nesting_depth,
                )
            )

    if gate.check_boundary_leaks:
        prev_leaks = base_info.private_imports if base_info is not None else frozenset()
        for leak in sorted(head_info.private_imports - prev_leaks):
            findings.append(
                ArchitectureFinding(
                    category="boundary_leak",
                    path=rel_path,
                    symbol=leak,
                    detail=f"imports private symbol {leak}; expose a public interface instead",
                )
            )
    return head_info, findings


def _duplicate_findings(
    analyses: list[FileAnalysis], gate: ArchitectureGate
) -> list[ArchitectureFinding]:
    by_fp: dict[str, list[tuple[str, FunctionMetrics]]] = defaultdict(list)
    for info in analyses:
        for fn in info.functions.values():
            if fn.lines >= gate.min_duplicate_lines:
                by_fp[fn.body_fingerprint].append((info.path, fn))
    findings: list[ArchitectureFinding] = []
    for _fp, group in sorted(by_fp.items()):
        if len(group) < 2:
            continue
        locations = ", ".join(f"{p}:{fn.name}" for p, fn in group)
        first_path, first_fn = group[0]
        findings.append(
            ArchitectureFinding(
                category="duplicate_code",
                path=first_path,
                symbol=first_fn.name,
                detail=(
                    f"duplicate logic across {len(group)} functions ({locations}); "
                    "extract shared helper"
                ),
                candidate_value=len(group),
                threshold=1,
            )
        )
    return findings


def _run_external_command(
    repo_root: Path, base: str, head: str, gate: ArchitectureGate
) -> list[ArchitectureFinding]:
    if not gate.command:
        return []
    argv = [
        arg.replace("{base}", base).replace("{head}", head).replace("{repo}", str(repo_root))
        for arg in gate.command
    ]
    try:
        proc = subprocess.run(
            argv,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=gate.timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [
            ArchitectureFinding(
                category="external_check",
                path=".",
                detail=f"external architecture command failed to run: {exc}",
            )
        ]
    if proc.returncode == 0:
        return []
    excerpt = (proc.stderr or proc.stdout).strip().splitlines()[:3]
    detail = " | ".join(excerpt) if excerpt else f"exited {proc.returncode}"
    return [
        ArchitectureFinding(
            category="external_check",
            path=".",
            detail=f"external architecture command exited {proc.returncode}: {detail}",
        )
    ]


def check_diff(
    repo_root: Path,
    base_commit: str,
    candidate_commit: str,
    gate: ArchitectureGate,
) -> ArchitectureGateRecord:
    """Evaluate architecture, modularity, and anti-slop checks over `base..candidate`."""
    if not (_commit_exists(repo_root, base_commit) and _commit_exists(repo_root, candidate_commit)):
        finding = ArchitectureFinding(
            category="missing_diff",
            path=".",
            detail=(
                f"could not resolve commits {base_commit!r}..{candidate_commit!r} in {repo_root}"
            ),
        )
        return ArchitectureGateRecord(
            passed=False,
            blocking=gate.blocking,
            refactor_required=True,
            base_commit=base_commit,
            candidate_commit=candidate_commit,
            files_checked=0,
            findings=[finding],
            summary=finding.detail,
        )

    files = [
        p
        for p in _changed_files(repo_root, base_commit, candidate_commit)
        if _path_selected(p, gate)
    ]
    findings: list[ArchitectureFinding] = []
    analyses: list[FileAnalysis] = []
    for rel_path in files:
        head_src = _git_show(repo_root, candidate_commit, rel_path)
        if head_src is None:
            continue
        base_src = _git_show(repo_root, base_commit, rel_path)
        info, file_findings = _compare_file(rel_path, base_src, head_src, gate)
        findings.extend(file_findings)
        if info is not None:
            analyses.append(info)

    findings.extend(_duplicate_findings(analyses, gate))
    findings.extend(_run_external_command(repo_root, base_commit, candidate_commit, gate))

    passed = not findings
    if passed:
        summary = f"architecture gate passed ({len(files)} file(s) checked, 0 findings)"
    else:
        summary = (
            f"architecture gate found {len(findings)} issue(s) across {len(files)} file(s); "
            "refactor required before keep is promotable"
        )
    return ArchitectureGateRecord(
        passed=passed,
        blocking=gate.blocking,
        refactor_required=not passed,
        base_commit=base_commit,
        candidate_commit=candidate_commit,
        files_checked=len(files),
        findings=findings,
        summary=summary,
    )


def apply_architecture_gate(
    cfg: Config,
    cmp: Comparison,
    base: Arm,
    cand: Arm,
) -> Comparison:
    """Gate a keep verdict on architecture, modularity, and anti-slop checks.

    Runs when the verdict is a keep on a `harness_commit` candidate. If blocking findings are
    detected, downgrades the verdict to `keep-provisional` (`promotable=False`, exit 3) until
    a refactor pass resolves them.
    """
    gate = cfg.architecture_gate
    if not gate.enabled:
        return cmp
    if cmp.verdict not in ("keep", "keep-with-waiver"):
        return cmp
    if cmp.candidate_dimension != "harness_commit":
        return cmp
    if cand.run.purpose != "round":
        return cmp

    base_commits = {k.get("harness_commit") for k in base.keys.values() if k.get("harness_commit")}
    cand_commits = {k.get("harness_commit") for k in cand.keys.values() if k.get("harness_commit")}
    if len(base_commits) != 1 or len(cand_commits) != 1:
        return cmp
    base_commit = next(iter(base_commits))
    cand_commit = next(iter(cand_commits))
    if base_commit == cand_commit:
        return cmp

    repo_root = cfg.repo_root
    if repo_root is None or not (
        _commit_exists(repo_root, base_commit) and _commit_exists(repo_root, cand_commit)
    ):
        if not gate.require_git_diff:
            return cmp
        record = check_diff(repo_root or cfg.root, base_commit, cand_commit, gate)
    else:
        record = check_diff(repo_root, base_commit, cand_commit, gate)

    updated = cmp.model_copy(update={"architecture_gate": record})
    if not record.passed and gate.blocking:
        return updated.model_copy(
            update={
                "verdict": "keep-provisional",
                "promotable": False,
                "refusals": [*updated.refusals, record.summary],
            }
        )
    return updated
