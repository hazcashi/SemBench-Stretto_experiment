"""Offline contracts for the baseline run: light telemetry, auto batch, seeded state, A/B summary."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source" if (ROOT / "source").exists() else ROOT / "stretto-main/stretto-main"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reasondb.reproduction import telemetry as t
from reasondb.reproduction import full_workload as full
from reasondb.reproduction import overhead
from reasondb.reproduction.profile import SEED_FILES, load_profile
from test_profiling import FakeCuda, FakeModel, Tensor, rows

BASELINE = ROOT / "configs/baseline_rotowire60.json"


class CountingCuda(FakeCuda):
    def __init__(self):
        super().__init__()
        self.events = 0
        self.allocator_queries = 0
        outer = self

        class Event(FakeCuda.Event):
            def __init__(self, **kwargs):
                outer.events += 1
        self.Event = Event

    def memory_allocated(self):
        self.allocator_queries += 1
        return self.allocated


class Device:
    def __init__(self, value):
        self.type, _, index = str(value).partition(":")
        self.index = int(index) if index else None


class HostTensor:
    device = Device("cpu")

    def __init__(self):
        self.copies = 0

    def to(self, device, **kwargs):
        self.copies += 1
        return self

    def numel(self):
        return 1024

    def element_size(self):
        return 2


def light_probe(tmp_path, monkeypatch, mode="light"):
    cuda = CountingCuda()
    probe = t.Probe(tmp_path, "large", "fake", SimpleNamespace(cuda=cuda), mode=mode)
    probe.begin_request("execution", "/text_qa")
    probe.context["stage"] = "benchmark"
    monkeypatch.setattr(t, "ACTIVE", probe)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(device=Device))
    return probe, cuda


def test_light_mode_aggregates_without_per_span_bookkeeping(tmp_path, monkeypatch):
    probe, cuda = light_probe(tmp_path, monkeypatch)
    tensor = HostTensor()
    with probe.batch("kv", 0):
        for _ in range(64):  # e.g. 32 layers x (K, V) for one text
            t.transfer(tensor, "cuda:0")
        t.generate(FakeModel(3), input_ids=Tensor([[10, 11]]), past_key_values=object())
    queries_during_batch = cuda.allocator_queries
    assert tensor.copies == 64
    assert cuda.syncs == 0  # Nothing synchronizes per batch in light mode.
    assert not (tmp_path / "large_phases.jsonl").exists()  # Nothing written mid-request.
    probe.finish_request()
    assert cuda.syncs == 1  # One synchronize per request, to resolve forward events.
    assert queries_during_batch <= 1  # No per-span allocator queries.
    data = rows(tmp_path / "large_phases.jsonl")
    aggregates = {r["name"]: r for r in data if r["kind"] == "span_agg"}
    assert not [r for r in data if r["kind"] == "span"]
    h2d = aggregates["cpu_to_cuda"]
    assert h2d["observations"] == 64 and h2d["tensor_bytes"] == 64 * 2048
    assert h2d["gpu_elapsed_s"] is None  # No CUDA events around individual copies.
    assert aggregates["cached_query_prefill"]["gpu_elapsed_s"] == pytest.approx(.001)
    assert aggregates["decode"]["observations"] == 2
    assert aggregates["generation_tokens"]["output_tokens"] == 3
    assert probe.forward_observed and probe.forward_times["decode_s"] == pytest.approx(.002)
    t.summarize(tmp_path)
    record = next(csv.DictReader((tmp_path / "batches.csv").open()))
    assert int(record["h2d_count"]) == 64 and float(record["h2d_cpu_s"]) >= 0
    assert int(record["output_tokens"]) == 3
    assert float(record["decode_gpu_s"]) == pytest.approx(.002)
    assert record["batch_wall_s"] != ""
    summary = json.loads((tmp_path / "summary.json").read_text())
    h2d_group = next(g for g in summary["spans"] if g["name"] == "cpu_to_cuda")
    assert h2d_group["observations"] == 64


def test_off_mode_is_a_direct_call(tmp_path, monkeypatch):
    probe, cuda = light_probe(tmp_path, monkeypatch, mode="off")
    tensor = HostTensor()
    with probe.batch("kv", 0):
        assert t.transfer(tensor, "cuda:0") is tensor
        t.generate(FakeModel(2), input_ids=Tensor([[10]]))
    probe.finish_request()
    assert cuda.events == 0 and cuda.syncs == 0
    assert not [r for r in rows(tmp_path / "large_phases.jsonl") if r["kind"] in ("span", "span_agg")]


def test_mode_switch_between_requests(tmp_path, monkeypatch):
    probe, _ = light_probe(tmp_path, monkeypatch, mode="off")
    probe.mode = "light"
    tensor = HostTensor()
    with probe.batch("vanilla", 0):
        t.transfer(tensor, "cuda:0")
    probe.finish_request()
    assert any(r["kind"] == "span_agg" for r in rows(tmp_path / "large_phases.jsonl"))
    with pytest.raises(ValueError):
        t.Probe(tmp_path, "large", "fake", SimpleNamespace(cuda=FakeCuda()), mode="verbose")


def test_baseline_config_is_upstream_auto_batch_and_seed_matches():
    profile = load_profile(BASELINE)
    assert profile["batch_size"] == "auto"
    assert profile["workload"] == "rotowire_random" and profile["expected_queries"] == 60
    assert profile["metadata_workaround"] == "v2"
    seed = profile["seed_state"]
    assert set(seed["files"]) == set(SEED_FILES)
    for name, digest in seed["files"].items():
        assert hashlib.sha256((ROOT / seed["path"] / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("batch", ["auto", 4])
def test_profile_accepts_auto_or_fixed(tmp_path, batch):
    config = json.loads(BASELINE.read_text())
    config["batch_size"] = batch
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert load_profile(path)["batch_size"] == batch


@pytest.mark.parametrize("change", [{"batch_size": 3}, {"batch_size": "max"},
                                    {"metadata_workaround": "v1"}, {"seed_state": {"path": "x"}}])
def test_profile_rejects_invalid_baseline_settings(tmp_path, change):
    config = json.loads(BASELINE.read_text())
    config.update(change)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_profile(path)


def make_seed(tmp_path, tables):
    seed = tmp_path / "seed"
    seed.mkdir()
    contents = {"filter_stats.json": {"keys": {}}, "queries.json": [{"q": 1}],
                "prompt_pins.json": {"operator_configs": {}}, "preparation.json": {"filter_stats_wall_s": 8676.0},
                "identity.json": {"profile": {"batch_size": 1}, "tables": tables}}
    for name, value in contents.items():
        (seed / name).write_text(json.dumps(value))
    files = {name: hashlib.sha256((seed / name).read_bytes()).hexdigest() for name in contents}
    return {"path": str(seed), "source": "test", "files": files}


def test_seed_state_copies_phase_zero_outputs(tmp_path):
    identity = {"profile": {"batch_size": "auto"}, "tables": {"reports": "abc"}}
    seed = make_seed(tmp_path, identity["tables"])
    state = tmp_path / "state"
    state.mkdir()
    full.apply_seed_state(seed, state, identity)
    for name in ("filter_stats.json", "queries.json", "prompt_pins.json"):
        assert (state / name).read_bytes() == (Path(seed["path"]) / name).read_bytes()
    preparation = json.loads((state / "preparation.json").read_text())
    assert preparation["seeded"] is True and preparation["filter_stats_wall_s"] is None
    assert preparation["original_preparation"]["filter_stats_wall_s"] == 8676.0


def test_seed_state_rejects_changed_files_and_other_data(tmp_path):
    identity = {"tables": {"reports": "abc"}}
    seed = make_seed(tmp_path, identity["tables"])
    state = tmp_path / "state"
    state.mkdir()
    with pytest.raises(RuntimeError, match="different Rotowire tables"):
        full.apply_seed_state(seed, state, {"tables": {"reports": "other"}})
    (Path(seed["path"]) / "queries.json").write_text("[]")
    with pytest.raises(RuntimeError, match="changed"):
        full.apply_seed_state(seed, state, identity)
    assert not (state / "filter_stats.json").exists()


def test_overhead_summary_compares_against_off():
    data = []
    for mode, seconds in (("off", 10.0), ("light", 10.1), ("detailed", 12.0)):
        for round_index in range(3):
            data.append({"role": "large", "route": "kv", "question": "boolean", "mode": mode,
                         "client_wall_s": seconds + round_index * .01})
    summary = overhead.summarize_rows(data)
    case = summary["cases"][0]
    assert case["light"]["overhead_pct_vs_off"] == pytest.approx(1.0, abs=.01)
    assert case["detailed"]["overhead_pct_vs_off"] == pytest.approx(20.0, abs=.1)
    assert summary["light_within_threshold"] is True
    for _ in range(4):  # Median of light rises to 11 s: +10 % against off.
        data.append({"role": "large", "route": "kv", "question": "boolean", "mode": "light", "client_wall_s": 11})
    assert overhead.summarize_rows(data)["light_within_threshold"] is False


def test_backend_command_passes_telemetry_mode(monkeypatch):
    from reasondb.reproduction import runner
    monkeypatch.setenv("STRETTO_TELEMETRY", "light")
    command = runner.backend_command("config.json", "large")
    assert command[-2:] == ["--telemetry", "light"] and "--detailed" not in command
    monkeypatch.setenv("STRETTO_TELEMETRY", "off")
    assert "--telemetry" not in runner.backend_command("config.json", "large")


def test_metadata_workaround_drops_temporary_index_once():
    import asyncio
    from reasondb.reproduction import metadata_workaround

    class Metadata:
        def __init__(self):
            self.sql_calls = []
            self.database = SimpleNamespace(sql=self.sql_calls.append)

        async def prepare(self):
            return "prepared"

        def clean_up(self, table_name):
            return table_name

    metadata_workaround.install(Metadata)
    metadata_workaround.install(Metadata)  # Idempotent.
    item = Metadata()
    assert asyncio.run(item.prepare()) == "prepared"
    assert item.clean_up("tmp") == "tmp"
    assert item.sql_calls == ["DROP INDEX IF EXISTS main.cos_idx"] * 2


SUBSET = ROOT / "configs/baseline_rotowire5x3.json"


def test_subset_config_reproduces_its_stratified_draw():
    import random
    profile = load_profile(SUBSET)
    from reasondb.reproduction.profile import planned_runs
    assert profile["repeats"] == 3 and planned_runs(profile) == 15
    rng = random.Random(42)
    shapes = sorted(rng.sample(range(12), 5))
    assert profile["query_indices"] == [shape * 5 + rng.randrange(5) for shape in shapes]
    assert len({index // 5 for index in profile["query_indices"]}) == 5  # Five different shapes.
    queries = json.loads((ROOT / profile["seed_state"]["path"] / "queries.json").read_text())
    assert len(queries) == 60


@pytest.mark.parametrize("change", [{"query_indices": [60]}, {"query_indices": [1, 1]}, {"query_indices": []},
                                    {"repeats": 0}, {"repeats": 11}, {"query_indices": None}])
def test_subset_rejects_invalid_selection(tmp_path, change):
    config = json.loads(SUBSET.read_text())
    config.update(change)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_profile(path)


def test_selected_queries_round_robin_reference_once_and_resume(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    import pandas as pd
    from reasondb.database import database
    from reasondb.evaluation import filter_stats
    from reasondb import executor
    from reasondb.monitor import collector
    from reasondb.optimizer import gd_optimizer, label_optimizer
    from reasondb.reasoning.reasoners import self_correction
    from reasondb.reasoning import llm
    from reasondb.reproduction import profile
    from reasondb.utils import logging
    from test_full_workload import synthetic_overlap

    calls = []
    failure = {"enabled": True}

    class Logger:
        def __truediv__(self, other):
            return self

    class FakeExecutor:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute_benchmark(self, queries, *guarantees, **kwargs):
            query = next(iter(queries))
            calls.append((self.name, full.query_id(query)))
            if self.name == "optim_global" and failure["enabled"] and len(calls) == 5:
                raise RuntimeError("injected backend failure")
            # A datetime column: scoring must match the in-memory comparison even for
            # repeats that reuse a stored reference (a CSV round trip would not).
            frame = pd.DataFrame({"value": [12, 7], "date": pd.to_datetime(["2015-01-01", "2015-02-03"])})
            return SimpleNamespace(results={query.query: frame},
                                   costs={query.query: SimpleNamespace(to_json=lambda: {"execution": 1})},
                                   tuned_pipelines={query.query: ["offline fixture"]})

    class Reference:
        def set_database(self, value):
            self.database = value

    class Collector:
        def __init__(self, **kwargs):
            pass

        def install(self):
            return self

        def close(self):
            pass

        def snapshot_aggregates(self):
            return {}

    monkeypatch.setattr(database, "Database", lambda **kw: SimpleNamespace(add_table=lambda **kw: None))
    monkeypatch.setattr(executor, "Executor", FakeExecutor)
    monkeypatch.setattr(profile, "build_configurator", lambda p: object())
    monkeypatch.setattr(llm, "GPT4o", lambda: object())
    monkeypatch.setattr(self_correction, "SelfCorrectionReasoner", lambda **kw: object())
    monkeypatch.setattr(gd_optimizer, "GradientDescentOptimizer", lambda *a: object())
    monkeypatch.setattr(label_optimizer, "LabelOptimizer", Reference)
    monkeypatch.setattr(logging, "FileLogger", lambda p: Logger())
    monkeypatch.setattr(collector, "Collector", Collector)
    monkeypatch.setattr(filter_stats, "compute_filter_stats", lambda *a, **k: synthetic_overlap())
    config = dict(seed=42, cache_namespace="offline", precision=.9, recall=.9, sample_size=100,
                  experiment_dir=str(tmp_path / "experiment"), large={"model_name": "fixture-8B"},
                  query_indices=[1, 6, 15], repeats=2)
    data = tmp_path / "data"
    data.mkdir()
    for table in full.TABLES:
        (data / f"{table}.csv").write_text("test\n1\n")
    first, second = tmp_path / "first", tmp_path / "second"
    for run in (first, second):
        (run / "profiling").mkdir(parents=True)
    monkeypatch.setenv("STRETTO_STAGE_FILE", str(first / "profiling/stage.txt"))
    with pytest.raises(RuntimeError, match="injected"):
        full.run_full_workload(config, data, first)
    # q1 bench, q1 ref, q6 bench, q6 ref, q15 bench (fails) -> two scored repeats.
    failed = json.loads((first / "workload_summary.json").read_text())
    assert failed["status"] == "failed" and failed["scored_queries"] == 2 and failed["expected_queries"] == 6
    order = [name for name, _ in calls]
    assert order == ["optim_global", "silver_8b"] * 2 + ["optim_global"]
    failure["enabled"] = False
    calls.clear()
    monkeypatch.setenv("STRETTO_STAGE_FILE", str(second / "profiling/stage.txt"))
    full.run_full_workload(config, data, second)
    summary = json.loads((second / "workload_summary.json").read_text())
    assert summary["status"] == "completed" and summary["scored_queries"] == 6
    assert summary["resumed_queries"] == 2 and summary["selection"]["repeats"] == 2
    # Remaining: q15 bench + its reference, then round 2 (3 benches, references reused).
    assert [name for name, _ in calls] == ["optim_global", "silver_8b"] + ["optim_global"] * 3
    rows_ = list(csv.DictReader((second / "metrics.csv").open()))
    assert [(r["query_index"], r["repeat"]) for r in rows_] == [
        ("1", "1"), ("6", "1"), ("15", "1"), ("1", "2"), ("6", "2"), ("15", "2")]
    assert all(float(r["f1_score"]) == 1.0 for r in rows_)
    state = Path(config["experiment_dir"]) / "state"
    assert (state / "query-015/reference/completed.json").exists()
    assert json.loads((state / "query-015/reference/silver_hashes.json").read_text())["hashes"]
    assert (state / "query-006/repeat-2/benchmark.csv").exists()
