"""Stop between trials and continue the same run from its verified record prefix."""

from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from togi import engine, telemetry
from togi.cases import CANDIDATE_COMMIT, SELF_REPO
from togi.config import Config
from togi.errors import Refusal, TrialAdmissionRefused
from togi.logging import close_run_log, open_run_log, unbind_contextvars
from togi.records import SuiteRun, canonical_json, sha256_text
from togi.store import Store


class Checkpoint(BaseModel):
    run_id: str
    config_digest: str
    keys: dict[str, dict[str, Any]]
    commit: str | None
    artifact_digest: str | None
    trials: list[tuple[str, int, int]]
    next_trial: int = Field(default=0, ge=0)
    in_flight: bool = False


def _digest(cfg: Config) -> str:
    # Keep checkpoints made before strict admission was added resumable in the default mode.
    config = cfg.model_dump(
        mode="json", exclude={"admission": {"strict"}} if not cfg.admission.strict else None
    )
    return sha256_text(canonical_json({"root": str(cfg.root.resolve()), "config": config}))


def _validate(prep: engine.PreparedRun, control: engine.PreparedRun | None) -> None:
    if (
        control is not None
        or prep.spends
        or any(
            identity.batch_trials or identity.plugin_arm for identity in prep.identities.values()
        )
    ):
        raise Refusal("trial checkpoints require a single arm with no spending or batched trials")
    for case in prep.cases:
        workspace = case.record.workspace
        if workspace.fixture is not None:
            continue
        if (
            workspace.repo == SELF_REPO
            and workspace.commit == CANDIDATE_COMMIT
            and prep.harness_commit is not None
        ):
            continue
        raise Refusal("trial checkpoints require fixture or pinned local Git workspaces")


@contextmanager
def _locked(store: Store, run_id: str) -> Iterator[Path]:
    path = store.run_dir(run_id) / "checkpoint.json"
    if not path.parent.is_dir():
        raise Refusal(f"no run {run_id!r} in {store.root}")
    with path.with_suffix(".lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise Refusal(f"{run_id}: another process is running these trials") from error
        yield path


def start(prep: engine.PreparedRun, control: engine.PreparedRun | None, limit: int) -> SuiteRun:
    if limit < 1:
        raise Refusal("trial limit must be positive")
    _validate(prep, control)
    run = prep.run
    store = prep.store
    store.signer()
    store.run_dir(run.run_id).mkdir(parents=True)
    with _locked(store, run.run_id) as path:
        checkpoint = Checkpoint(
            run_id=run.run_id,
            config_digest=_digest(prep.cfg),
            keys=prep.keys,
            commit=prep.harness_commit,
            artifact_digest=next(iter(prep.keys.values()))["artifact_digest"],
            trials=[(case.case_id, trial, prep.rng.randrange(2**31)) for case, trial in prep.order],
        )
        # A checkpoint without a run cannot resume. No trial begins until both exist.
        store.write_json(path, checkpoint)
        store.write_suite_run(run)
        return _continue(prep, checkpoint, path, limit)


def resume(cfg: Config, run_id: str, limit: int) -> SuiteRun:
    if limit < 1:
        raise Refusal("trial limit must be positive")
    store = Store(cfg.records_dir())
    with _locked(store, run_id) as path:
        run = store.read_suite_run(run_id)
        if run.state != "running" or not path.is_file():
            raise Refusal(f"{run_id}: no resumable checkpoint")
        try:
            checkpoint = Checkpoint.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as error:
            raise Refusal(f"{run_id}: checkpoint is unreadable") from error
        if checkpoint.in_flight:
            raise Refusal(f"{run_id}: the last trial may have run; inspect its artifacts")
        if checkpoint.run_id != run_id or checkpoint.config_digest != _digest(cfg):
            raise Refusal(f"{run_id}: checkpoint identity or configuration changed")
        prep, control = engine.prepare_round(
            cfg,
            run.suite,
            run.arm,
            run.candidate_dimension,
            run.trial_count,
            run.case_ids,
            checkpoint.artifact_digest,
            checkpoint.commit,
            draft=run.draft,
        )
        _validate(prep, control)
        if prep.keys != checkpoint.keys or prep.run.case_set_sha256 != run.case_set_sha256:
            raise Refusal(f"{run_id}: cases or runner inputs changed since the checkpoint")
        prep.run = run
        store.verify(run_id)
        prep.written = store.read_records(run_id)
        prep.members = [record.record_id for record in prep.written]
        _verify_prefix(prep, checkpoint)
        return _continue(prep, checkpoint, path, limit)


def _verify_prefix(prep: engine.PreparedRun, checkpoint: Checkpoint) -> None:
    planned = [(case, trial) for case, trial, _ in checkpoint.trials]
    actual = [(record.case_id, record.trial, record.dependence.seed) for record in prep.written]
    if (
        sorted(planned) != sorted((case.case_id, trial) for case, trial in prep.order)
        or checkpoint.next_trial != len(actual)
        or actual != checkpoint.trials[: checkpoint.next_trial]
        or prep.members != prep.run.member_record_ids
    ):
        raise Refusal(f"{prep.run.run_id}: records do not match the trial checkpoint")


def _continue(prep: engine.PreparedRun, checkpoint: Checkpoint, path: Path, limit: int) -> SuiteRun:
    store, run = prep.store, prep.run
    cases = {case.case_id: case for case in prep.cases}
    start_at = checkpoint.next_trial
    stop_at = min(start_at + limit, len(checkpoint.trials))
    open_run_log(store.log_path(run.run_id))
    try:
        with engine.seal_store() as seals, telemetry.run_span(run.run_id, run.suite, run.arm):
            engine.preflight_protected(prep, seals)
            for index in range(start_at, stop_at):
                case_id, trial, seed = checkpoint.trials[index]
                # Write intent before a trial can run. After a crash, refuse to replay an
                # in-flight slot even if no result was appended. The artifacts may survive.
                checkpoint.in_flight = True
                store.write_json(path, checkpoint)
                try:
                    engine._step(prep, cases[case_id], trial, index, seals, (), seed=seed)
                except TrialAdmissionRefused as error:
                    checkpoint.in_flight = False
                    store.write_json(path, checkpoint)
                    error.details = {"run_id": run.run_id}
                    raise
                run = run.model_copy(update={"member_record_ids": prep.members})
                store.write_suite_run(run)
                checkpoint.next_trial = index + 1
                checkpoint.in_flight = False
                store.write_json(path, checkpoint)
        if stop_at == len(checkpoint.trials):
            run = engine.completed_run(run, prep.members, prep.written)
            store.write_suite_run(run)
        return run
    finally:
        unbind_contextvars("run_id", "case_id", "trial")
        close_run_log()
