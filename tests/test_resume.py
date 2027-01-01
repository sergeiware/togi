from pathlib import Path

import pytest

from tests.agents import needs_bwrap
from tests.helpers import cli_json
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
