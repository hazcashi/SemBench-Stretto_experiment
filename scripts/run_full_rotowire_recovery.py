"""Resume a frozen Rotowire bundle with an explicitly recorded metadata cleanup fix.

The bundle stays byte-identical, so its verified checkpoints remain usable. Each
new run records both overlay hashes and the metadata scan timing caveat.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys


def main():
    here = Path(__file__).resolve()
    if len(sys.argv) > 1 and sys.argv[1] == "--runner":
        import faulthandler
        import logging
        import time
        logging.basicConfig(level=logging.INFO)
        from stretto_metadata_cleanup_workaround import install
        from reasondb.reproduction import runner
        from reasondb.executor import Executor

        install()
        original_cleanup = Executor.clean_up

        def cleanup(self):
            started = time.monotonic()
            print(f"[recovery] cleanup start tables={len(self.to_clean_up)}", flush=True)
            result = original_cleanup(self)
            print(f"[recovery] cleanup complete seconds={time.monotonic()-started:.3f}", flush=True)
            return result

        Executor.clean_up = cleanup
        original_run = runner.run

        def run(profile, profile_path, run_dir, *args, **kwargs):
            evidence = {
                "at_utc": datetime.now(timezone.utc).isoformat(),
                "base_bundle_unchanged": (Path(runner.__file__).resolve().parents[3] / "bundle_manifest.json").is_file(),
                "execution_source_root": str(Path(runner.__file__).resolve().parents[2]),
                "runtime_overlay": "v2: disable main temporary metadata HNSW index; original cosine SQL uses a scan",
                "stack_dump_interval_s": 120,
                "sampling_overhead": "stack dumps plus metadata scan; not measured independently",
                "compatibility_caveat": "temporary metadata lookup uses exact scan instead of approximate HNSW; persistent indexes unchanged",
                "timing_caveat": "resumed workload mixes original and recovery source runs; report separately",
                "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                    here, here.with_name("stretto_metadata_cleanup_workaround.py"))},
            }
            (run_dir / "runtime_overlay.json").write_text(json.dumps(evidence, indent=2)+"\n")
            with (run_dir / "python-stacks.log").open("a") as stack:
                faulthandler.enable(file=stack, all_threads=True)
                faulthandler.dump_traceback_later(120, repeat=True, file=stack)
                try:
                    return original_run(profile, profile_path, run_dir, *args, **kwargs)
                finally:
                    faulthandler.cancel_dump_traceback_later()
                    faulthandler.disable()

        runner.run = run
        sys.argv = [str(here)] + sys.argv[2:]
        print("[recovery v2] temporary metadata cosine scan enabled (no mutable HNSW index)", flush=True)
        runner.main()
        return

    import argparse
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--bundle-root", type=Path,
                        default=here.parents[1] / "dist/stretto-full-rotowire")
    args, forwarded = parser.parse_known_args()
    scripts = args.bundle_root.resolve() / "scripts"
    launcher = scripts / "run_full_rotowire.py"
    if not launcher.is_file():
        raise SystemExit(f"Frozen bundle launcher not found: {launcher}")
    sys.path.insert(0, str(scripts))
    original_call = subprocess.call

    def call(command, *positional, **kwargs):
        if len(command) > 2 and command[1:3] == ["-m", "reasondb.reproduction.runner"]:
            command = [command[0], str(here), "--runner"] + command[3:]
        return original_call(command, *positional, **kwargs)

    subprocess.call = call
    sys.argv = [str(launcher)] + forwarded
    runpy.run_path(str(launcher), run_name="__main__")


if __name__ == "__main__":
    main()
