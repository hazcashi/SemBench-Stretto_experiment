"""A live sampler or stack writer must not hide an otherwise stalled workload."""
import importlib.util
import os
from pathlib import Path
import pytest


@pytest.mark.parametrize("restarts, maximum, expected", [
    (0, 3, True), (2, 3, True), (3, 3, False), (4, 3, False),
    (0, 0, True), (3, 0, True), (10000, 0, True),
])
def test_retry_limit_and_unlimited_mode(restarts, maximum, expected):
    path = Path(__file__).resolve().parents[1] / "scripts/watch_rotowire_overnight.py"
    spec = importlib.util.spec_from_file_location("overnight_policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.retry_allowed(restarts, maximum) is expected


def test_watchdog_ignores_diagnostic_heartbeats(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/watch_rotowire_overnight.py"
    spec = importlib.util.spec_from_file_location("overnight", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state = tmp_path / "state"
    state.mkdir()
    (tmp_path / "profiling").mkdir()
    for name in ("resources.jsonl", "python-stacks.log"):
        (tmp_path / name).write_text("heartbeat")
    assert module.progress_time(tmp_path, state, 100) == 100
    request = tmp_path / "large_requests.jsonl"
    request.write_text("completed request")
    os.utime(request, (200, 200))
    assert module.progress_time(tmp_path, state, 100) == 200
    phase = tmp_path / "profiling/large_phases.jsonl"
    phase.write_text("forward completed")
    os.utime(phase, (250, 250))
    assert module.progress_time(tmp_path, state, 100) == 250


def load_watchdog():
    path = Path(__file__).resolve().parents[1] / "scripts/watch_rotowire_overnight.py"
    spec = importlib.util.spec_from_file_location("overnight_policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_watchdog_recognizes_direct_and_recovery_runners():
    module = load_watchdog()
    config = "/results/baseline-rotowire60/abc-profile-light/config.json"
    direct = ["/opt/venv/bin/python", "-m", "reasondb.reproduction.runner", "profile-light", "--config", config]
    wrapped = ["/opt/venv/bin/python", "/x/run_full_rotowire_recovery.py", "--runner", "profile", "--config", config]
    backend = ["/opt/venv/bin/python", "-m", "reasondb.reproduction.backend", "--profile", config]
    assert module.is_runner(direct, config) and module.is_runner(wrapped, config)
    assert not module.is_runner(backend, config)
    assert not module.is_runner(direct, "/results/other/config.json")


def test_watchdog_restart_forwards_baseline_config(tmp_path):
    from types import SimpleNamespace
    module = load_watchdog()
    args = SimpleNamespace(launcher="bundle", bundle_root=tmp_path, env_file=Path("/w/.env"),
                           experiment_dir=Path("/results/e"), config="configs/baseline_rotowire60.json",
                           action="profile-light")
    command = module.restart_command(args, Path("/x/recovery.py"))
    assert Path(command[1]).parts[-2:] == ("scripts", "run_full_rotowire.py")
    assert command[-4:] == ["--config", "configs/baseline_rotowire60.json", "--action", "profile-light"]
    args.launcher, args.config, args.action = "recovery", None, None
    assert module.restart_command(args, Path("/x/recovery.py"))[1:] == [
        str(Path("/x/recovery.py")), "--env-file", str(Path("/w/.env")), "--experiment-dir", str(Path("/results/e"))]
