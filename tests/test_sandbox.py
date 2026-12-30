import threading
from types import SimpleNamespace

import pytest

from tune.sandbox import Sandbox
from tune.worker import LeaseLost, Supervisor


@pytest.mark.parametrize("lane", ["cpu", "gpu"])
def test_sandbox_isolates_attempt_and_checks_lease_before_start(lane, tmp_path, monkeypatch):
    actions = []
    sandbox = Sandbox("docker", "0", "finetune-runner:1", lane + "-1", 2, "3g")
    attempt = {"container_id": f"tune-{lane}-job_{'a' * 32}-1", "lane": lane}
    monkeypatch.setenv("TUNE_KEY_SECRET", "service-credential")
    monkeypatch.setattr("tune.sandbox.command", lambda *args: actions.append(args))
    monkeypatch.setattr("tune.sandbox.subprocess.Popen", lambda args, **kwargs: actions.append(args))
    sandbox.launch(attempt, tmp_path, tmp_path / "bases", lambda: actions.append("check"))
    create, check, start = actions
    assert create[:2] == ("docker", "create") and check == "check"
    assert {"--init", "--network=none", "--read-only", "--cap-drop=ALL", "--pids-limit", "--user"} <= set(create)
    assert ("--gpus" in create) == (lane == "gpu")
    assert "service-credential" not in " ".join(create)
    assert start == ["docker", "start", "--attach", attempt["container_id"]]

    actions.clear()
    monkeypatch.setattr(sandbox, "remove", lambda name: actions.append(name))

    def revoked():
        raise LeaseLost()

    with pytest.raises(LeaseLost):
        sandbox.launch(attempt, tmp_path, tmp_path / "bases", revoked)
    assert len(actions) == 2 and actions[-1] == attempt["container_id"]


def test_gpu_supervisor_waits_on_physical_probe(tmp_path, monkeypatch):
    tracked = f"tune-gpu-job_{'a' * 32}-1"
    response = SimpleNamespace(json=lambda: {"container_id": tracked})
    client = SimpleNamespace(get=lambda _: SimpleNamespace(raise_for_status=lambda: response))
    cleaned, reports = [], []
    statuses = iter([False, True])
    sandbox = SimpleNamespace(clean_gpu=cleaned.append, free_gpu=lambda: next(statuses))
    supervisor = Supervisor(client, sandbox, tmp_path, tmp_path, threading.Event())
    monkeypatch.setattr(supervisor, "report_gpu", lambda state, reason: reports.append(state))
    assert not supervisor.reconcile_gpu()
    assert reports == ["draining", "draining"]
    assert supervisor.reconcile_gpu()
    assert cleaned == [tracked, tracked] and reports[-1] == "ready"
