from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from tests.helpers import write_config
from tests.runs import fixture_run
from togi.architecture_gate import check_diff
from togi.cli import app
from togi.compare import compare_runs
from togi.config import ArchitectureGate, load_config
from togi.store import Store


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path) -> None:
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _long_function(name: str, body_lines: int) -> str:
    lines = [f"def {name}(x: int) -> int:"]
    for i in range(body_lines):
        lines.append(f"    x = x + {i}")
    lines.append("    return x")
    return "\n".join(lines) + "\n"


def test_given_sloppy_diff_when_checked_then_flags_length_complexity_nesting_duplication_and_leaks(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    base = _commit(repo, {"pkg/core.py": "def ok(x: int) -> int:\n    return x + 1\n"}, "base")

    dup_block = "\n".join(
        [
            "    total = 0",
            "    for item in items:",
            "        if item > 0:",
            "            total += item * 2",
            "        else:",
            "            total -= item",
            "    result = total + 1",
            "    result *= 3",
            "    if result > 100:",
            "        result = 100",
            "    return result",
        ]
    )
    deep_and_complex = (
        """
from pkg.other import _secret_helper


def monster(a, b, c, d, e, f):
    if a:
        if b:
            if c:
                if d:
                    if e:
                        if f:
                            return _secret_helper(a)
    if a == 1 or b == 2 or c == 3:
        return 1
    if d == 4 and e == 5 and f == 6:
        return 2
    for i in range(3):
        if i == a:
            return i
    return 0


def copy_one(items):
"""
        + dup_block
        + "\n\n\ndef copy_two(items):\n"
        + dup_block
        + "\n\n"
        + _long_function("giant", 90)
    )

    head = _commit(repo, {"pkg/core.py": deep_and_complex}, "sloppy candidate")
    gate = ArchitectureGate(
        max_function_lines=30,
        max_cyclomatic_complexity=8,
        max_nesting_depth=4,
        min_duplicate_lines=8,
    )
    record = check_diff(repo, base, head, gate)
    categories = {f.category for f in record.findings}

    assert record.passed is False
    assert record.refactor_required is True
    assert "function_length" in categories
    assert "cyclomatic_complexity" in categories
    assert "nesting_depth" in categories
    assert "duplicate_code" in categories
    assert "boundary_leak" in categories


def test_given_preexisting_debt_when_untouched_then_ratchet_does_not_blame_it(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    legacy = _long_function("legacy_monolith", 45)
    base = _commit(repo, {"pkg/mod.py": legacy}, "base with legacy monolith")
    head = _commit(
        repo,
        {"pkg/mod.py": legacy + "\ndef clean_helper(v: int) -> int:\n    return v * 2\n"},
        "add small clean helper",
    )
    gate = ArchitectureGate(max_function_lines=30)
    record = check_diff(repo, base, head, gate)

    assert record.passed is True
    assert record.findings == []


def test_given_compare_runs_when_candidate_introduces_slop_then_holds_until_refactored(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    cfg_path = write_config(
        repo,
        tmp_path / "records",
        extra="[architecture_gate]\nmax_function_lines = 25\n",
    )
    base = _commit(repo, {"pkg/engine.py": "def run(x: int) -> int:\n    return x\n"}, "base")
    sloppy = _commit(repo, {"pkg/engine.py": _long_function("run", 40)}, "sloppy")
    refactored = _commit(
        repo,
        {
            "pkg/engine.py": (
                "def _step(x: int, delta: int) -> int:\n"
                "    return x + delta\n\n"
                "def run(x: int) -> int:\n"
                "    return _step(x, 1)\n"
            )
        },
        "refactored",
    )

    cfg = load_config(cfg_path)
    store = Store(cfg.records_path)
    fixture_run(
        store,
        "base",
        {"a": "pp"},
        arm="baseline",
        minute=0,
        key_overrides={"harness_commit": base},
    )
    fixture_run(
        store,
        "cand-sloppy",
        {"a": "pp"},
        arm="candidate",
        dimension="harness_commit",
        minute=1,
        key_overrides={"harness_commit": sloppy},
    )
    held = compare_runs(cfg, "base", "cand-sloppy")
    assert held.verdict == "keep-provisional"
    assert held.promotable is False
    assert held.architecture_gate is not None
    assert held.architecture_gate.passed is False
    assert held.architecture_gate.refactor_required is True
    assert any(f.category == "function_length" for f in held.architecture_gate.findings)

    fixture_run(
        store,
        "cand-clean",
        {"a": "pp"},
        arm="candidate",
        dimension="harness_commit",
        minute=2,
        key_overrides={"harness_commit": refactored},
    )
    kept = compare_runs(cfg, "base", "cand-clean")
    assert kept.verdict == "keep"
    assert kept.promotable is True
    assert kept.architecture_gate is not None
    assert kept.architecture_gate.passed is True
    assert kept.architecture_gate.findings == []


def test_given_external_command_failure_when_cli_invoked_then_exits_3_with_json_payload(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    fail_cmd = json.dumps(
        [sys.executable, "-c", "import sys; print('arch lint failed'); sys.exit(1)"]
    )
    cfg_path = write_config(
        repo,
        tmp_path / "records",
        extra=f"[architecture_gate]\ncommand = {fail_cmd}\n",
    )
    base = _commit(repo, {"pkg/a.py": "def f() -> int:\n    return 1\n"}, "base")
    head = _commit(repo, {"pkg/a.py": "def f() -> int:\n    return 2\n"}, "head")

    result = CliRunner().invoke(
        app,
        [
            "architecture-gate",
            "--config",
            str(cfg_path),
            "--base",
            base,
            "--head",
            head,
            "--json",
        ],
    )
    assert result.exit_code == 3
    payload = json.loads(result.stdout)
    assert payload["passed"] is False
    assert payload["findings"][0]["category"] == "external_check"
    assert "arch lint failed" in payload["findings"][0]["detail"]


def test_given_a_changed_file_that_is_not_text_when_checked_then_it_is_skipped(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    base = _commit(repo, {"pkg/core.py": "def ok(x: int) -> int:\n    return x\n"}, "base")
    (repo / "evidence.bin").write_bytes(b"\x89\xff\xd8")
    (repo / "pkg/core.py").write_text("def ok(x: int) -> int:\n    return x + 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "binary")

    record = check_diff(repo, base, _git(repo, "rev-parse", "HEAD"), ArchitectureGate())

    assert record.passed, record.findings
