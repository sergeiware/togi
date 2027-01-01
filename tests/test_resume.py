import json
import sys
from pathlib import Path

import pytest

from tests.agents import needs_bwrap
from tests.conftest import git, make_repo
from tests.helpers import cli_json, write_case, write_config
from tests.test_cli import PASSING, project
from togi.store import Store


@needs_bwrap
def test_resume_preserves_the_completed_trial_and_finishes_the_same_run(tmp_path: Path) -> None:
    config = str(project(tmp_path, ("a", PASSING), ("b", PASSING)))
    code, started = cli_json(
        "run", "--suite", "s", "--trials", "2", "--trial-limit", "1", "--config", config
    )
    assert code == 3, started
    run_id = started["run"]["run_id"]
    store = Store(tmp_path / "rec")
    first = store.read_records(run_id)
    assert len(first) == 1
    code, resumed = cli_json("resume", run_id, "--trial-limit", "4", "--config", config)
    assert code == 0, resumed
    assert resumed["run"]["run_id"] == run_id
    assert resumed["run"]["state"] == "complete"
    records = store.read_records(run_id)
    assert records[:1] == first
    assert sorted((row.case_id, row.trial) for row in records) == [
        ("a", 1),
        ("a", 2),
        ("b", 1),
        ("b", 2),
    ]
    assert store.verify(run_id).records == 4
    assert cli_json("resume", run_id, "--trial-limit", "1", "--config", config)[0] == 2


@needs_bwrap
@pytest.mark.parametrize("change", ["case", "unconfirmed_trial"])
def test_resume_refuses_changed_inputs_or_unconfirmed_work(tmp_path: Path, change: str) -> None:
    config = project(tmp_path, ("a", PASSING))
    code, started = cli_json(
        "run", "--suite", "s", "--trials", "2", "--trial-limit", "1", "--config", str(config)
    )
    assert code == 3, started
    run_id = started["run"]["run_id"]
    store = Store(tmp_path / "rec")
    before = store.records_path(run_id).read_bytes()
    if change == "case":
        case = config.parent / "evals/s/a/case.toml"
        case.write_text(case.read_text().replace("echo ", "printf "))
    else:
        checkpoint = store.run_dir(run_id) / "checkpoint.json"
        checkpoint.write_text(
            checkpoint.read_text().replace('"in_flight": false', '"in_flight": true')
        )
    code, response = cli_json("resume", run_id, "--trial-limit", "1", "--config", str(config))
    assert code == 2, response
    assert store.records_path(run_id).read_bytes() == before


@needs_bwrap
def test_strict_admission_preserves_the_checkpoint_on_hold(tmp_path: Path) -> None:
    hold = tmp_path / "hold"
    hold.write_text("admit")
    command = [
        sys.executable,
        "-c",
        "import pathlib, sys; sys.exit(2 if pathlib.Path(sys.argv[1]).read_text() == 'hold' else 0)",
        str(hold),
    ]
    config = str(
        project(
            tmp_path,
            ("a", PASSING),
            extra=f"""
[admission]
strict = true
command = {json.dumps(command)}
""",
        )
    )
    code, started = cli_json(
        "run", "--suite", "s", "--trials", "2", "--trial-limit", "1", "--config", config
    )
    assert code == 3, started
    run_id = started["run"]["run_id"]
    store = Store(tmp_path / "rec")
    before = store.records_path(run_id).read_bytes()
    hold.write_text("hold")

    code, refused = cli_json("resume", run_id, "--trial-limit", "1", "--config", config)
    assert code == 2, refused
    assert refused["error"] == "admission command refused the trial (exit 2)"
    assert refused["run_id"] == run_id
    assert store.records_path(run_id).read_bytes() == before

    hold.write_text("admit")
    code, resumed = cli_json("resume", run_id, "--trial-limit", "1", "--config", config)
    assert code == 0, resumed
    assert resumed["run"]["run_id"] == run_id
    assert store.verify(run_id).records == 2


@needs_bwrap
def test_legacy_admission_hold_still_runs_the_trial(tmp_path: Path) -> None:
    command = [sys.executable, "-c", "raise SystemExit(2)"]
    config = project(
        tmp_path,
        ("a", PASSING),
        extra=f"""
[admission]
command = {json.dumps(command)}
""",
    )
    code, result = cli_json("run", "--suite", "s", "--config", str(config))
    assert code == 0, result
    run_id = result["run"]["run_id"]
    records = Store(tmp_path / "rec").read_records(run_id)
    assert records[0].admission.exit_code == 2


@needs_bwrap
def test_checkpoint_resumes_a_local_git_workspace_at_its_original_commit(tmp_path: Path) -> None:
    root = tmp_path / "project"
    original = make_repo(root, {"value": "original"})
    allow = tmp_path / "allow"
    allow.touch()
    command = [
        sys.executable,
        "-c",
        "import pathlib, sys; sys.exit(0 if pathlib.Path(sys.argv[1]).exists() else 2)",
        str(allow),
    ]
    config = str(
        write_config(
            root,
            tmp_path / "rec",
            extra=f"""
[admission]
strict = true
command = {json.dumps(command)}
""",
        )
    )
    write_case(
        root,
        "local",
        """prompt = "test $(cat value) = original"

[[graders]]
type = "exit_code"
spec = { equals = 0 }
""",
        workspace='workspace = { repo = "@self", commit = "@candidate" }',
    )

    code, started = cli_json(
        "run", "--suite", "s", "--trials", "2", "--trial-limit", "1", "--config", config
    )
    assert code == 3, started
    run_id = started["run"]["run_id"]
    (root / "value").write_text("new")
    git(root, "commit", "-qam", "Change the current checkout")

    allow.unlink()
    code, refused = cli_json("resume", run_id, "--trial-limit", "1", "--config", config)
    assert code == 2, refused
    assert refused["run_id"] == run_id
    allow.touch()

    code, resumed = cli_json("resume", run_id, "--trial-limit", "1", "--config", config)
    assert code == 0, resumed
    assert resumed["run"]["run_id"] == run_id
    store = Store(tmp_path / "rec")
    rows = store.read_records(run_id)
    assert [row.comparability_key.harness_commit for row in rows] == [original, original]
    assert store.verify(run_id).records == 2
