"""Run the normal Stretto fixed 728-report query once per requested batch.

Uses the standard runner profile action, optimizer, operator candidates, cache
preparation and silver reference. It does not freeze the chosen physical plan.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ALLOWED_BATCHES = (1, 2, 4, 8, 16, 32, 64)


def case_config(base, batch):
    if type(batch) is not int or batch not in ALLOWED_BATCHES:
        raise ValueError(f"batch must be one of {ALLOWED_BATCHES}")
    result = json.loads(json.dumps(base))
    result.update(reports_limit=728, batch_size=batch)
    if result.get("workload", "fixed") != "fixed":
        raise ValueError("Use the original single_gpu fixed-query config")
    return result


def validate_requests(run_dir, batch):
    measured = 0
    for path in Path(run_dir).glob("*_requests.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            stats = row.get("inference_stats") or {}
            if row.get("status", 200) >= 400 or stats.get("n_errors", 0):
                raise RuntimeError(f"Backend error in {path.name}")
            if stats.get("path") in ("vanilla", "kv", "kv_join", "join") and stats.get("batch_size") is not None:
                if stats["batch_size"] != batch:
                    raise RuntimeError(f"Requested batch={batch}, observed batch={stats['batch_size']}")
                measured += 1
    if not measured:
        raise RuntimeError("No inference batch-size evidence found")
    return measured


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("/results/batch-sweep-728"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--batches", type=int, nargs="+", choices=ALLOWED_BATCHES, default=[1, 2, 4])
    parser.add_argument("--min-free-disk-gib", type=int, help="Preflight disk reserve; does not change inference")
    args = parser.parse_args()
    if len(set(args.batches)) != len(args.batches):
        parser.error("Duplicate batches would overwrite case outputs")
    if args.min_free_disk_gib is not None and args.min_free_disk_gib < 40:
        parser.error("Keep at least 40 GiB free before starting a case")
    root = Path(__file__).resolve().parents[1]
    source = root / "stretto-main/stretto-main"
    sys.path.insert(0, str(source))
    from reproduce_in_container import load_credentials, runtime_environment, EXPECTED_IMAGE
    from reasondb.reproduction.profile import load_profile
    from reasondb.evaluation.benchmarks.rotowire import ROTOWIRE_QUERIES
    assert len(ROTOWIRE_QUERIES) == 1
    base = json.loads((root / "configs/single_gpu.json").read_text())
    if args.min_free_disk_gib is not None:
        base["min_free_disk_gib"] = args.min_free_disk_gib
    args.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    shared_lock_path = Path("/results/full-rotowire60/.gpu.lock")
    shared_lock_path.parent.mkdir(parents=True, exist_ok=True)
    shared_lock = shared_lock_path.open("a")
    fcntl.flock(shared_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    configs = args.output / "configs"
    configs.mkdir(exist_ok=True)
    for batch in args.batches:
        path = configs / f"batch-{batch}.json"
        config = case_config(base, batch)
        if path.exists() and json.loads(path.read_text()) != config:
            raise RuntimeError("Existing suite config differs; choose a new output directory")
        write_json(path, config)
        load_profile(path)
    if args.check:
        print(f"CHECK PASSED: original fixed query; 728 reports; batches {args.batches}; no GPU/API execution")
        return
    env = runtime_environment(os.environ, load_credentials(args.env_file))
    env["PYTHONPATH"] = str(source)
    env["STRETTO_IMAGE_REF"] = EXPECTED_IMAGE
    env["STRETTO_IMAGE_ID"] = "provider digest not independently verified"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    files = [*sorted((source / "reasondb").rglob("*.py")), Path(__file__),
             root / "scripts/run_full_rotowire_recovery.py", root / "scripts/stretto_metadata_cleanup_workaround.py"]
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    tree = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    env["STRETTO_SOURCE_REVISION"] = revision + "+recorded-working-tree"
    env["STRETTO_SOURCE_TREE_SHA256"] = tree
    link = source / "logging"
    Path("/results/logging").mkdir(parents=True, exist_ok=True)
    if not link.exists() and not link.is_symlink():
        link.symlink_to("/results/logging", target_is_directory=True)
    if not link.is_symlink() or link.resolve() != Path("/results/logging"):
        raise RuntimeError("Unexpected logging layout")
    record = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
              "protocol": "normal fixed-query Stretto profile, one run per batch; no forced plan",
              "batches": args.batches, "reports": 728, "query": next(iter(ROTOWIRE_QUERIES)).query,
              "min_free_disk_gib": base["min_free_disk_gib"],
              "source_revision": revision, "source_tree_sha256": tree, "source_file_sha256": hashes,
              "profiling_overhead": "enabled consistently; not independently measured",
              "comparison_caveat": "optimizer choices and cache namespace/state may differ across batches",
              "cases": []}
    write_json(args.output / "suite.json", record)
    for batch in args.batches:
        out = args.output / f"batch-{batch}"
        out.mkdir(exist_ok=True)
        if list(out.glob("*/manifest.json")):
            raise RuntimeError(f"Results already exist in {out}; do not overwrite or silently skip")
        case_env = dict(env, STRETTO_RESULTS_ROOT=str(out))
        print(f"=== Normal Stretto 728-report query: batch={batch} ===", flush=True)
        code = subprocess.call([
            "/opt/venv/bin/python", str(root / "scripts/run_full_rotowire_recovery.py"),
            "--runner", "profile", "--config", str(configs / f"batch-{batch}.json")
        ], cwd=source, env=case_env)
        manifests = list(out.glob("*/manifest.json"))
        case = {"batch_size": batch, "exit_code": code, "status": "failed"}
        if len(manifests) == 1:
            run_dir = manifests[0].parent
            case["run_dir"] = str(run_dir)
            manifest = json.loads(manifests[0].read_text())
            if code == 0 and manifest.get("status") == "completed":
                try:
                    case["validated_inference_requests"] = validate_requests(run_dir, batch)
                    queries = json.loads((run_dir / "queries.json").read_text())
                    if len(queries) != 1 or queries[0].get("metrics_status") != "scored":
                        raise RuntimeError("Expected one scored query")
                    case.update(status="completed", query=queries[0])
                except Exception as exc:
                    case["validation_error"] = str(exc)
        record["cases"].append(case)
        write_json(args.output / "suite.json", record)
        if code != 0:
            # A native crash can leave backends alive; stop only this case's known
            # descendants by matching their exact profile path before continuing.
            import psutil
            for process in psutil.process_iter(["cmdline"]):
                cmd = process.info["cmdline"] or []
                if str(configs / f"batch-{batch}.json") in cmd and "reasondb.reproduction.backend" in cmd:
                    process.terminate()
            record["status"] = "failed"
            write_json(args.output / "suite.json", record)
            raise SystemExit(code if code > 0 else 1)
    record["status"] = "completed" if all(c["status"] == "completed" for c in record["cases"]) else "failed"
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(args.output / "suite.json", record)
    print(f"Batch sweep {record['status']}: {args.output / 'suite.json'}", flush=True)
    raise SystemExit(0 if record["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
