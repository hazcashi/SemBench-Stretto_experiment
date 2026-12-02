"""Bounded remote recovery; never edits code, skips failed queries, or destroys a VM."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time

import psutil


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def retry_allowed(restarts, maximum):
    return maximum == 0 or restarts < maximum


def progress_time(run_dir, state, baseline):
    # Resource sampling, stack dumps, and console warnings are NOT query progress.
    paths = [state / "progress.json", run_dir / "events.jsonl",
             run_dir / "small_requests.jsonl", run_dir / "large_requests.jsonl",
             run_dir / "profiling/small_phases.jsonl", run_dir / "profiling/large_phases.jsonl"]
    values = [baseline]
    for path in paths:
        try:
            values.append(path.stat().st_mtime)
        except FileNotFoundError:
            pass
    return max(values)


def is_runner(cmd, config):
    """The workload runner for this experiment, launched directly or via the recovery wrapper."""
    return config in cmd and ("reasondb.reproduction.runner" in cmd or "--runner" in cmd)


def restart_command(args, recovery):
    command = ["/opt/venv/bin/python"]
    if args.launcher == "bundle":
        command.append(str(args.bundle_root.resolve() / "scripts/run_full_rotowire.py"))
    else:
        command.append(str(recovery))
    command += ["--env-file", str(args.env_file), "--experiment-dir", str(args.experiment_dir)]
    if args.config:
        command += ["--config", args.config]
    if args.action:
        command += ["--action", args.action]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("/workspace/stretto-run/overnight"))
    parser.add_argument("--idle-minutes", type=float, default=45)
    parser.add_argument("--max-restarts", type=int, default=3,
                        help="0 means unlimited retries, until completion or manual STOP")
    parser.add_argument("--launcher", choices=("recovery", "bundle"), default="recovery",
                        help="bundle: restart the bundle launcher directly (baseline config has the "
                             "metadata workaround built in); recovery: the 2026-10 recovery wrapper")
    parser.add_argument("--bundle-root", type=Path,
                        default=Path(__file__).resolve().parents[1] / "dist/stretto-full-rotowire")
    parser.add_argument("--config", help="Forwarded to the launcher, e.g. configs/baseline_rotowire60.json")
    parser.add_argument("--action", help="Forwarded to the launcher, e.g. profile-light")
    args = parser.parse_args()
    if args.max_restarts < 0 or args.idle_minutes <= 0:
        parser.error("max-restarts must be >= 0 and idle-minutes must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = str(args.experiment_dir.resolve() / "config.json")
    recovery = Path(__file__).with_name("run_full_rotowire_recovery.py").resolve()
    launcher_script = (str(args.bundle_root.resolve() / "scripts/run_full_rotowire.py")
                       if args.launcher == "bundle" else str(recovery))
    state = args.experiment_dir / "state"
    restarts = 0
    attached = None
    activity = time.time()
    idle_samples = 0
    child = None

    def report(status, **fields):
        payload = {"at_utc": datetime.now(timezone.utc).isoformat(), "status": status,
                   "restarts": restarts, "max_restarts": args.max_restarts,
                   "unlimited_retries": args.max_restarts == 0, **fields}
        temporary = args.output / "status.tmp"
        temporary.write_text(json.dumps(payload, indent=2)+"\n")
        temporary.replace(args.output / "status.json")
        if status != "monitoring":
            with (args.output / "events.jsonl").open("a") as handle:
                handle.write(json.dumps(payload)+"\n")
            print(json.dumps(payload), flush=True)

    def owned_processes():
        runners, services = [], []
        known_run = read_json(state / "progress.json").get("latest_run")
        for process in psutil.process_iter(["pid", "cmdline"]):
            cmd = process.info["cmdline"] or []
            if config in cmd:
                if is_runner(cmd, config):
                    runners.append(process)
                elif "reasondb.reproduction.backend" in cmd:
                    services.append(process)
            elif "reasondb.backends.text_embed_server" in cmd:
                try:
                    if known_run and process.environ().get("STRETTO_RUN_DIR") == known_run:
                        services.append(process)
                except psutil.Error:
                    pass
        return runners, services

    def stop(processes):
        for process in processes:
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(processes, timeout=10)
        for process in alive:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(alive, timeout=5)

    report("started", idle_minutes=args.idle_minutes,
           stop_file=str(args.output / "STOP"))
    while True:
        if (args.output / "STOP").exists():
            report("monitor_stopped", experiment_left_running=True)
            return
        summary = read_json(state / "progress.json")
        expected = summary.get("expected_queries", 60)
        if summary.get("status") == "completed" and summary.get("scored_queries") == expected:
            report("completed", scored_queries=expected)
            return
        if child is not None:
            child.poll()  # Reap a previous supervised launcher if it has exited.
        runners, services = owned_processes()
        if len(runners) > 1:
            report("manual_review_required", reason="multiple runners found; no process stopped")
            return
        if runners:
            runner = runners[0]
            if attached != runner.pid:
                attached = runner.pid
                activity = time.time()
                idle_samples = 0
            try:
                run_id = runner.environ().get("STRETTO_RUN_DIR")
            except psutil.Error:
                run_id = None
            run_dir = Path(run_id) if run_id else Path(summary.get("latest_run", "/results"))
            activity = progress_time(run_dir, state, activity)
            quiet = time.time() - activity
            gpu = None
            if quiet > args.idle_minutes * 60:
                try:
                    gpu = float(subprocess.check_output([
                        "nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"
                    ], text=True, timeout=5).strip())
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            idle_samples = idle_samples + 1 if gpu == 0 else 0
            report("monitoring", runner_pid=runner.pid, run_dir=str(run_dir),
                   scored_queries=summary.get("scored_queries"), quiet_seconds=round(quiet),
                   gpu_at_stall_check=gpu, idle_samples=idle_samples)
            if idle_samples < 3:
                time.sleep(30)
                continue
            evidence = args.output / f"stalled-{int(time.time())}"
            evidence.mkdir()
            for filename in ("python-stacks.log", "manifest.json", "runtime_overlay.json"):
                if (run_dir / filename).is_file():
                    shutil.copy2(run_dir / filename, evidence / filename)
            report("stalled", run_dir=str(run_dir), evidence=str(evidence),
                   reason=f"no recorded progress for {args.idle_minutes:g}+ minutes and GPU idle on 3 checks")
            stop(runners + services)
        else:
            # A launcher may be testing/starting services before its runner appears.
            launchers = [p for p in psutil.process_iter(["cmdline"])
                         if launcher_script in (p.info["cmdline"] or [])
                         and "--runner" not in (p.info["cmdline"] or [])]
            if launchers:
                time.sleep(30)
                continue
            stop(services)  # Native crashes may leave model backends orphaned.
        if not retry_allowed(restarts, args.max_restarts):
            report("manual_review_required", reason="restart limit reached; services stopped")
            return
        # Avoid a tight restart loop if a deterministic failure repeats immediately.
        report("retry_wait", seconds=60)
        for _ in range(2):
            time.sleep(30)
            if (args.output / "STOP").exists():
                report("monitor_stopped", experiment_left_running=True)
                return
        restarts += 1
        handle = (args.output / f"attempt-{restarts}.log").open("a", buffering=1)
        try:
            child = subprocess.Popen(restart_command(args, recovery), stdout=handle,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            handle.close()
        report("restarting", launcher_pid=child.pid, console=str(args.output / f"attempt-{restarts}.log"))
        attached = None
        time.sleep(30)


if __name__ == "__main__":
    main()
