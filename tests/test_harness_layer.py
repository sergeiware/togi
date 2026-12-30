from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.helpers import write_config
from togi.cli import app
from togi.config import load_config
from togi.errors import Refusal
from togi.harness_layer import consolidate_rules, prepare_isolated_run, prune_program


def _make_overlay(root: Path, program_text: str, rubric_text: str | None = None) -> Path:
    overlay = root / "harnesses" / "demo-tool"
    overlay.mkdir(parents=True, exist_ok=True)
    (overlay / "program.md").write_text(program_text, encoding="utf-8")
    if rubric_text is not None:
        (overlay / "rubric.yaml").write_text(rubric_text, encoding="utf-8")
    return overlay


def test_given_claude_and_codex_profiles_when_prepared_then_isolates_config_and_readonly_paths(
    tmp_path: Path,
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    labels = project / "heldout-labels.jsonl"
    labels.write_text('{"id":"1","label":true}\n', encoding="utf-8")
    overlay = _make_overlay(
        tmp_path,
        "# Loop Program\n- Keep changes small\n",
        rubric_text="essential:\n  - passes_tests\n",
    )
    run_root = tmp_path / "isolated-runs"
    cfg_path = write_config(
        project,
        tmp_path / "records",
        extra=(
            f'[judges]\nlabel_set = "{labels}"\n'
            f'[harness_layer]\noverlay_dir = "{overlay}"\n'
            f'isolated_run_root = "{run_root}"\n'
        ),
    )
    cfg = load_config(cfg_path)

    claude_spec = prepare_isolated_run(cfg, "round-01", client="claude")
    assert claude_spec.argv_prefix == ["--setting-sources", "local"]
    assert claude_spec.env["CLAUDE_CONFIG_DIR"] == claude_spec.config_dir
    assert "CODEX_HOME" not in claude_spec.env
    settings = json.loads((Path(claude_spec.config_dir) / "settings.json").read_text("utf-8"))
    assert settings["hooks"] == {}
    assert any(str(labels.resolve()) in r for r in settings["permissions"]["deny"])
    assert any(str(cfg.cases_path) in r for r in settings["permissions"]["deny"])
    assert (
        Path(claude_spec.program_copy).read_text("utf-8")
        == "# Loop Program\n- Keep changes small\n"
    )
    assert claude_spec.overlay.rubric_sha256 is not None

    codex_spec = prepare_isolated_run(cfg, "round-02", client="codex")
    assert codex_spec.argv_prefix == []
    assert codex_spec.env["CODEX_HOME"] == codex_spec.config_dir
    assert (Path(codex_spec.config_dir) / "config.toml").is_file()


def test_given_run_root_inside_projects_or_with_parent_claude_md_when_prepared_then_refuses(
    tmp_path: Path,
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    overlay = _make_overlay(tmp_path, "# Program\n- Rule 1\n")
    cfg = load_config(write_config(project, tmp_path / "records"))

    projects_target = Path.home() / "projects" / "bad-run-root"
    with pytest.raises(Refusal, match="outside"):
        prepare_isolated_run(cfg, "bad-1", overlay_dir=overlay, run_root=projects_target)

    polluted = tmp_path / "polluted"
    polluted.mkdir()
    (polluted / "CLAUDE.md").write_text("# Fleet rules\n", encoding="utf-8")
    with pytest.raises(Refusal, match="parent context file"):
        prepare_isolated_run(cfg, "bad-2", overlay_dir=overlay, run_root=polluted / "nested")


def test_given_duplicate_rules_when_pruned_then_deduplicates_and_checks_budget(
    tmp_path: Path,
) -> None:
    overlay = _make_overlay(
        tmp_path,
        "# Program\n\n- Keep functions small\n- keep   functions small\n- Prefer pure helpers\n\n\n",
    )
    cleaned, removed = consolidate_rules((overlay / "program.md").read_text("utf-8"))
    assert removed == 1
    assert cleaned == "# Program\n\n- Keep functions small\n- Prefer pure helpers\n"

    dry = prune_program(overlay, max_program_lines=20, apply=False)
    assert dry.removed_duplicates == 1
    assert dry.applied is False

    applied = prune_program(overlay, max_program_lines=20, apply=True)
    assert applied.applied is True
    assert applied.after_lines == 4
    assert applied.needs_pruning_after is False

    cfg_path = write_config(
        tmp_path / "proj",
        tmp_path / "records",
        extra=f'[harness_layer]\noverlay_dir = "{overlay}"\nmax_program_lines = 20\n',
    )
    res = CliRunner().invoke(app, ["harness-prune", "--config", str(cfg_path), "--json"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert payload["removed_duplicates"] == 0
    assert payload["needs_pruning_after"] is False
