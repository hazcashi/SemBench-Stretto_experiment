"""Optional profiling sidecars. No torch dependency until a backend opts in.

Wall intervals can overlap (prefetch threads, nested generation/forward spans).
They are observations, never an additive end-to-end breakdown.

Modes (``Probe.mode``):
- ``off``: every helper falls straight through to the wrapped call.
- ``light``: timing runs. Per span only ``perf_counter`` plus an in-memory sum keyed
  by (batch, name); CUDA events only for forward/generation spans; nothing is written
  until the request ends (one synchronize + one file append per request). No
  allocator queries, fault counters or profiler annotations per span.
- ``detailed``: diagnostic runs. One JSONL row per span with memory/fault fields and
  optional torch/nsys annotations. Its per-span bookkeeping is costly (~1 ms/span
  inferred on the KV path) and must not be used for runs whose times are reported
  or fed to the optimizer.
"""
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
try:
    import resource as _resource
except ImportError:
    _resource = None
import threading
import time
import uuid


SCHEMA = 1
ACTIVE = None
MODES = ("off", "light", "detailed")
# Light mode records CUDA events only for these coarse, few-per-batch spans.
LIGHT_GPU_SPANS = frozenset({"vanilla_prefill", "cached_query_prefill", "decode",
                             "generation", "cache_build_prefill", "cache_assembly"})
LIGHT_SUM_FIELDS = ("tensor_bytes", "input_tokens", "file_bytes")


def proc_stat(text):
    # comm can contain spaces and parentheses. Fields after the LAST ')' start at 3.
    fields = text[text.rfind(")") + 2:].split()
    return {"minor_faults": int(fields[7]), "major_faults": int(fields[9]),
            "start_ticks": int(fields[19])}


def proc_counters(pid=None, root="/proc"):
    try:
        directory = Path(root) / str(pid or os.getpid())
        result = proc_stat((directory / "stat").read_text())
        io = dict(line.split(":", 1) for line in (directory / "io").read_text().splitlines())
        result.update({key: int(io[key]) for key in ("read_bytes", "write_bytes", "rchar", "wchar")})
        return {"status": "measured", **result}
    except PermissionError:
        return {"status": "permission_denied"}
    except (OSError, ValueError, KeyError):
        return {"status": "unavailable"}


def counter_delta(before, after):
    if before.get("status") != "measured" or after.get("status") != "measured":
        return {"status": after.get("status", "unavailable")}
    if before.get("start_ticks") != after.get("start_ticks"):
        return {"status": "process_restarted"}
    return {"status": "measured", **{k: max(0, after[k] - before[k])
            for k in ("minor_faults", "major_faults", "read_bytes", "write_bytes", "rchar", "wchar")}}


def thread_faults():
    if _resource is None or not hasattr(_resource, "RUSAGE_THREAD"):
        return None
    value = _resource.getrusage(_resource.RUSAGE_THREAD)
    return value.ru_minflt, value.ru_majflt


def cgroup_memory(root="/sys/fs/cgroup"):
    root = Path(root)
    try:
        # Resolve the process's cgroup, including hosts without a cgroup namespace.
        relative = ""
        if str(root) == "/sys/fs/cgroup":
            for line in Path("/proc/self/cgroup").read_text().splitlines():
                if line.startswith("0::"):
                    relative = line.split("::", 1)[1].lstrip("/")
                elif "memory" in line.split(":", 2)[1].split(","):
                    relative = "memory/" + line.split(":", 2)[2].lstrip("/")
        candidates = [root / relative, root, root / "memory"]
        for directory in candidates:
            current = directory / "memory.current"
            limit = directory / "memory.max"
            if not current.exists():
                current = directory / "memory.usage_in_bytes"
                limit = directory / "memory.limit_in_bytes"
            if current.exists():
                cap = limit.read_text().strip()
                return {"status": "measured", "used_bytes": int(current.read_text()),
                        "limit_bytes": None if cap == "max" else int(cap)}
        return {"status": "unavailable"}
    except PermissionError:
        return {"status": "permission_denied"}
    except (OSError, ValueError):
        return {"status": "unavailable"}


def request_headers():
    if not os.environ.get("STRETTO_STAGE_FILE"):
        return {}
    from reasondb.utils.timing import current_phase
    return {"X-Stretto-Phase": current_phase() or "prepare"}


def set_stage(stage):
    path = os.environ.get("STRETTO_STAGE_FILE")
    if path:
        target = Path(path)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(stage, encoding="utf-8")
        temporary.replace(target)


class TraceQuota:
    def __init__(self):
        self.claimed = set()

    def claim(self, stage, route):
        route = "vanilla" if route == "direct" else route
        if stage != "benchmark" or route not in ("vanilla", "kv") or route in self.claimed:
            return False
        self.claimed.add(route)
        return True


class Probe:
    def __init__(self, directory, role, model, torch, engine="none", detailed=False, mode=None):
        self.directory, self.role, self.model = Path(directory), role, model
        self.directory.mkdir(parents=True, exist_ok=True)
        self.torch, self.engine = torch, engine
        self.mode = mode or ("detailed" if detailed else "off")
        if self.mode not in MODES:
            raise ValueError(f"telemetry mode must be one of {MODES}")
        self.light = {}
        self.light_events = []
        self.lock = threading.Lock()
        self.local = threading.local()
        self.quota = TraceQuota()
        self.context = {}
        self.pending = []
        self.peaks = {"allocated_bytes": 0, "reserved_bytes": 0}
        self.forward_times = {"prefill_s": 0., "decode_s": 0.}
        self.forward_observed = False

    @property
    def detailed(self):
        return self.mode == "detailed"

    @detailed.setter
    def detailed(self, value):
        self.mode = "detailed" if value else "off"

    def write(self, kind, **data):
        row = {"schema_version": SCHEMA, "kind": kind, "at": time.time(),
               "pid": os.getpid(), "role": self.role, "model": self.model,
               **self.context, "batch_id": getattr(self.local, "batch_id", None), **data}
        with self.lock:
            with (self.directory / f"{self.role}_phases.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")

    def write_many(self, rows):
        if not rows:
            return
        with self.lock:
            with (self.directory / f"{self.role}_phases.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("".join(json.dumps(row) + "\n" for row in rows))

    def light_add(self, name, seconds, batch_id=None, **fields):
        """Accumulate one light-mode observation: a dict update under a lock."""
        key = (batch_id, name)
        with self.lock:
            item = self.light.get(key)
            if item is None:
                item = self.light[key] = {"observations": 0, "cpu_wall_s": 0.}
            item["observations"] += 1
            item["cpu_wall_s"] += seconds
            for field, value in fields.items():
                if value is None:
                    continue
                if field.startswith("peak_"):
                    item[field] = max(item.get(field) or 0, value)
                else:
                    item[field] = item.get(field, 0) + value

    @contextmanager
    def light_span(self, name, gpu=False, **metadata):
        batch_id = getattr(self.local, "batch_id", None)
        events = None
        if gpu and name in LIGHT_GPU_SPANS:
            try:
                events = (self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True))
                events[0].record()
            except Exception:
                events = None
        start = time.perf_counter()
        try:
            yield
        finally:
            seconds = time.perf_counter() - start
            if events:
                try:
                    events[1].record()
                except Exception:
                    events = None
            self.light_add(name, seconds, batch_id,
                           **{k: metadata[k] for k in LIGHT_SUM_FIELDS if metadata.get(k)})
            if events:
                with self.lock:
                    self.light_events.append((events[0], events[1], (batch_id, name)))

    def flush_light(self):
        """Resolve CUDA events once per request and write one row per (batch, name)."""
        with self.lock:
            items, self.light = self.light, {}
            events, self.light_events = self.light_events, []
        if not items:
            return
        available = bool(events)
        if events:
            try:
                self.torch.cuda.synchronize()
            except Exception as exc:
                available = False
                self.limitation("cuda_event_timing", exc)
        for start, end, key in events:
            item = items.get(key)
            if item is None:
                continue
            seconds = None
            if available:
                try:
                    seconds = start.elapsed_time(end) / 1000
                except Exception as exc:
                    self.limitation("cuda_event_timing", exc)
            if seconds is None:
                item["gpu_timing_status"] = "unavailable"
                continue
            item["gpu_elapsed_s"] = item.get("gpu_elapsed_s", 0.) + seconds
            name = key[1]
            if name in ("vanilla_prefill", "cached_query_prefill", "decode"):
                self.forward_observed = True
                self.forward_times["decode_s" if name == "decode" else "prefill_s"] += seconds
        base = {"schema_version": SCHEMA, "kind": "span_agg", "at": time.time(), "pid": os.getpid(),
                "role": self.role, "model": self.model, **self.context, "telemetry_mode": "light"}
        self.write_many([{**base, "batch_id": batch_id, "name": name, "gpu_elapsed_s": None, **item}
                         for (batch_id, name), item in items.items()])

    def limitation(self, feature, exc):
        self.write("limitation", feature=feature, status="unavailable", reason=str(exc))

    def begin_request(self, phase, path):
        stage_file = os.environ.get("STRETTO_STAGE_FILE")
        stage = Path(stage_file).read_text().strip() if stage_file and Path(stage_file).exists() else "unknown"
        self.context = {"request_id": uuid.uuid4().hex, "stage": stage, "phase": phase, "endpoint": path}
        # Full workloads keep the existing stage names so the trace quota still works.
        # A separate atomic sidecar attributes backend work to the current query.
        query_file = Path(stage_file).with_name("current_query.json") if stage_file else None
        if query_file and query_file.is_file():
            self.context.update(json.loads(query_file.read_text(encoding="utf-8")))
        self.peaks = {"allocated_bytes": self.torch.cuda.memory_allocated(),
                      "reserved_bytes": self.torch.cuda.memory_reserved()}
        self.torch.cuda.reset_peak_memory_stats()
        self.forward_times = {"prefill_s": 0., "decode_s": 0.}
        self.forward_observed = False
        with self.lock:
            self.light, self.light_events = {}, []
        self.before = proc_counters()
        self.capture_peaks()

    def capture_peaks(self):
        if self.torch.cuda.is_available():
            allocated = self.torch.cuda.max_memory_allocated()
            reserved = self.torch.cuda.max_memory_reserved()
            with self.lock:
                self.peaks["allocated_bytes"] = max(self.peaks["allocated_bytes"], allocated)
                self.peaks["reserved_bytes"] = max(self.peaks["reserved_bytes"], reserved)

    def finish_request(self):
        self.flush_light()
        self.flush()
        self.capture_peaks()
        self.write("request_resources", counters=proc_counters(),
                   delta=counter_delta(self.before, proc_counters()), peaks=self.peaks.copy())

    def flush(self):
        with self.lock:
            pending, self.pending = self.pending, []
        if not pending:
            return
        # One synchronization per batch/request, never per token.
        available = True
        try:
            self.torch.cuda.synchronize()
        except Exception as exc:
            available = False
            self.limitation("cuda_event_timing", exc)
        for start, end, row in pending:
            seconds = None
            if available:
                try:
                    seconds = start.elapsed_time(end) / 1000
                except Exception as exc:
                    self.limitation("cuda_event_timing", exc)
            if seconds is not None:
                name = row["name"]
                if name in ("vanilla_prefill", "cached_query_prefill", "decode"):
                    self.forward_observed = True
                    self.forward_times["decode_s" if name == "decode" else "prefill_s"] += seconds
            self.write("span", **row, gpu_elapsed_s=seconds,
                       gpu_timing_status="measured" if seconds is not None else "unavailable")

    @contextmanager
    def span(self, name, gpu=False, **metadata):
        if self.mode == "off":
            yield
            return
        if self.mode == "light":
            with self.light_span(name, gpu, **metadata):
                yield
            return
        start = time.perf_counter()
        context = self.context.copy()
        batch_id = getattr(self.local, "batch_id", None)
        faults = thread_faults()
        events = None
        annotation = None
        try:
            if gpu and self.torch.cuda.is_available():
                events = (self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True))
                events[0].record()
            if self.engine == "nsys":
                self.torch.cuda.nvtx.range_push(name)
                annotation = "nvtx"
            elif self.engine == "torch":
                annotation = self.torch.profiler.record_function(name)
                annotation.__enter__()
        except Exception as exc:
            events = None
            self.limitation("span_annotation", exc)
        error = None
        try:
            yield
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            cpu_s = time.perf_counter() - start
            if events:
                events[1].record()
            if annotation == "nvtx":
                self.torch.cuda.nvtx.range_pop()
            elif annotation is not None:
                annotation.__exit__(None, None, None)
            after = thread_faults()
            row = {"name": name, "start_monotonic_s": start, "cpu_wall_s": cpu_s,
                   "thread_id": threading.get_native_id(), "intervals_overlap": True,
                   "thread_minor_faults": after[0] - faults[0] if faults and after else None,
                   "thread_major_faults": after[1] - faults[1] if faults and after else None,
                   **context, "batch_id": batch_id, "error_type": error, **metadata}
            self.capture_peaks()
            if self.torch.cuda.is_available():
                row.update(allocated_bytes=self.torch.cuda.memory_allocated(),
                           reserved_bytes=self.torch.cuda.memory_reserved(),
                           peak_allocated_bytes=self.torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=self.torch.cuda.max_memory_reserved())
            if events:
                # Capture context now; prefetch may finish on another thread/batch.
                with self.lock:
                    self.pending.append((*events, row))
            else:
                self.write("span", **row, gpu_elapsed_s=None)

    @contextmanager
    def batch(self, route, index):
        self.local.batch_id = f"{self.context.get('request_id', 'standalone')}:{route}:{index}"
        if self.mode != "detailed":
            # Light/off: no trace and no per-batch synchronize; events resolve at request end.
            start = time.perf_counter()
            try:
                yield
            finally:
                if self.mode == "light":
                    peak = None
                    try:
                        peak = self.torch.cuda.max_memory_allocated()
                    except Exception:
                        pass
                    self.light_add("batch", time.perf_counter() - start, self.local.batch_id,
                                   peak_allocated_bytes=peak)
                self.local.batch_id = None
            return
        trace = None
        selected = self.engine != "none" and self.quota.claim(self.context.get("stage"), route)
        normalized = "vanilla" if route == "direct" else route
        trace_path = self.directory / "traces" / f"{self.role}_{normalized}.json"
        started = False
        if selected:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                if self.engine == "torch":
                    trace = self.torch.profiler.profile(
                        activities=[self.torch.profiler.ProfilerActivity.CPU, self.torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=True, profile_memory=True)
                    trace.__enter__()
                else:
                    self.torch.cuda.profiler.start()
                started = True
            except Exception as exc:
                self.limitation(f"{self.engine}_trace", exc)
        try:
            with self.span("batch", gpu=True, route=route):
                yield
        finally:
            self.flush()
            if started:
                try:
                    if trace is not None:
                        trace.__exit__(None, None, None)
                        trace.export_chrome_trace(str(trace_path))
                        with trace_path.open(encoding="utf-8") as handle:
                            exported = json.load(handle)
                        gpu_events = sum(event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
                                         for event in exported.get("traceEvents", []))
                        del exported
                        status = "captured" if gpu_events else "cpu_only"
                        if not gpu_events:
                            self.limitation("torch_cuda_trace", "Export contains no CUDA kernel/memcpy/memset events")
                    else:
                        self.torch.cuda.profiler.stop()
                        status = "range_completed"
                    self.write("trace", engine=self.engine, route=normalized,
                               status=status,
                               path=str(trace_path) if trace is not None else "nsight capture range")
                except Exception as exc:
                    self.limitation(f"{self.engine}_trace_export", exc)
            self.local.batch_id = None


@contextmanager
def span(name, gpu=False, **metadata):
    if ACTIVE is None:
        yield
    else:
        with ACTIVE.span(name, gpu, **metadata):
            yield


@contextmanager
def batch(route, index):
    if ACTIVE is None:
        yield
    else:
        with ACTIVE.batch(route, index):
            yield


def reset_peaks(device=None):
    import torch
    if ACTIVE is not None:
        ACTIVE.capture_peaks()
    torch.cuda.reset_peak_memory_stats(device)


def synchronize():
    import torch
    with span("gpu_sync_wait"):
        torch.cuda.synchronize()


def transfer(tensor, device, **kwargs):
    probe = ACTIVE
    if probe is None or probe.mode == "off":
        return tensor.to(device, **kwargs)
    import torch
    target = torch.device(device)
    source = tensor.device
    if source.type == target.type and (target.index is None or source.index == target.index):
        return tensor.to(device, **kwargs)
    direction = f"{source.type}_to_{target.type}"
    if probe.mode == "light":
        # Fast path. Upstream H2D copies are blocking (pageable source, H2D_NON_BLOCKING
        # False), so CPU wall around .to() covers the copy itself.
        start = time.perf_counter()
        result = tensor.to(device, **kwargs)
        probe.light_add(direction, time.perf_counter() - start, getattr(probe.local, "batch_id", None),
                        tensor_bytes=tensor.numel() * tensor.element_size())
        return result
    with span(direction, gpu=True, tensor_bytes=tensor.numel() * tensor.element_size()):
        return tensor.to(device, **kwargs)


def load_cache(path, **kwargs):
    import torch
    if ACTIVE is None or ACTIVE.mode == "off":
        return torch.load(path, **kwargs)
    if ACTIVE.mode == "light":
        start = time.perf_counter()
        result = torch.load(path, **kwargs)
        ACTIVE.light_add("cache_file_load", time.perf_counter() - start,
                         getattr(ACTIVE.local, "batch_id", None), file_bytes=os.path.getsize(path))
        return result
    before = proc_counters() if ACTIVE and ACTIVE.detailed else None
    with span("cache_file_load", file_bytes=Path(path).stat().st_size,
              io_scope="process counters; may include concurrent prefetch/readahead"):
        result = torch.load(path, **kwargs)
    if before is not None:
        ACTIVE.write("cache_io", file_bytes=Path(path).stat().st_size,
                     delta=counter_delta(before, proc_counters()))
    return result


def save_cache(value, path):
    import torch
    with span("cache_file_save"):
        torch.save(value, path)


def prefill(model, **kwargs):
    ids = kwargs.get("input_ids")
    with span("cache_build_prefill", gpu=True, input_tokens=int(ids.numel()) if ids is not None else None):
        return model(**kwargs)


def generated_tokens(sequences, input_length, eos_ids, pad_id):
    if eos_ids is None:
        eos_ids = []
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    counts = []
    for row in sequences:
        count = 0
        for token in row[input_length:]:
            # A PAD id emitted before EOS is a real generated token. Generation
            # inserts padding only after a sequence finishes; stop at its first EOS.
            count += 1
            if token in eos_ids:
                break
        counts.append(count)
    return counts


def generate(model, **kwargs):
    if ACTIVE is None or ACTIVE.mode == "off":
        return model.generate(**kwargs)
    probe = ACTIVE
    forward_count = 0
    stack = []
    cached = kwargs.get("past_key_values") is not None
    def before(_module, args, inputs):
        nonlocal forward_count
        ids = inputs.get("input_ids", args[0] if args else None)
        name = ("cached_query_prefill" if cached else "vanilla_prefill") if forward_count == 0 else "decode"
        scope = probe.span(name, gpu=True, input_tokens=int(ids.numel()) if ids is not None else None)
        scope.__enter__()
        stack.append(scope)
        forward_count += 1
    def after(_module, _args, _kwargs, _output):
        if stack:
            stack.pop().__exit__(None, None, None)
    hooks = [model.register_forward_pre_hook(before, with_kwargs=True),
             model.register_forward_hook(after, with_kwargs=True, always_call=True)]
    started = time.perf_counter()
    try:
        with probe.span("generation", gpu=True):
            result = model.generate(**kwargs)
        generation_cpu_s = time.perf_counter() - started
        input_length = kwargs["input_ids"].shape[1]
        config = getattr(model, "generation_config", None)
        eos = kwargs.get("eos_token_id", getattr(config, "eos_token_id", None))
        counts = generated_tokens(result.sequences.detach().cpu().tolist(), input_length,
                                  eos, kwargs.get("pad_token_id", getattr(config, "pad_token_id", None)))
        if probe.mode == "light":
            probe.light_add("generation_tokens", 0., getattr(probe.local, "batch_id", None),
                            forward_count=forward_count, decode_forward_count=max(0, forward_count - 1),
                            output_tokens=sum(counts))
        else:
            probe.write("generation", cpu_wall_s=generation_cpu_s, forward_count=forward_count,
                        decode_forward_count=max(0, forward_count - 1), output_tokens=sum(counts),
                        output_tokens_per_item=counts, cached_prefix=cached)
        if forward_count == 0:
            probe.limitation("forward_hooks", "generate did not invoke the model forward hooks")
        return result
    finally:
        for hook in hooks:
            hook.remove()
        while stack:
            stack.pop().__exit__(None, None, None)


def summarize(directory):
    """Keep sum-of-intervals separate from end-to-end time; stream large sidecars."""
    directory = Path(directory)
    groups = {}
    query_groups = {}
    batches, requests = {}, []
    limitations, traces = [], []
    fields = ["role", "stage", "phase", "name", "observations", "cpu_wall_sum_s", "gpu_elapsed_sum_s", "tensor_bytes", "input_tokens"]
    for path in directory.glob("*_phases.jsonl"):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                batch_id = row.get("batch_id")
                item_batch = None
                if batch_id:
                    key_batch = (row["role"], batch_id)
                    item_batch = batches.setdefault(key_batch, {
                        **{k: row.get(k) for k in ("role", "stage", "phase", "request_id", "batch_id")},
                        "generation_cpu_s": None, "output_tokens": None, "decode_forward_count": None,
                        "prefill_gpu_s": None, "decode_gpu_s": None, "h2d_bytes": 0, "d2h_bytes": 0,
                        "h2d_gpu_s": None, "d2h_gpu_s": None, "peak_allocated_bytes": None,
                        "peak_reserved_bytes": None, "batch_wall_s": None, "h2d_cpu_s": None,
                        "h2d_count": 0, "prefetch_wait_s": None, "cache_assembly_s": None})
                if row["kind"] == "span_agg" and row.get("name") == "generation_tokens":
                    if item_batch is not None:
                        item_batch.update(output_tokens=row.get("output_tokens"),
                                          decode_forward_count=row.get("decode_forward_count"))
                    continue
                if row["kind"] == "generation" and item_batch is not None:
                    item_batch.update(generation_cpu_s=row["cpu_wall_s"], output_tokens=row["output_tokens"],
                                      decode_forward_count=row["decode_forward_count"])
                    if row["decode_forward_count"] == 0 and item_batch["prefill_gpu_s"] is not None:
                        item_batch["decode_gpu_s"] = 0.
                if row["kind"] == "request_resources":
                    requests.append({**{k: row.get(k) for k in ("role", "stage", "phase", "request_id")},
                                     "delta": row["delta"], "peaks": row["peaks"]})
                if row["kind"] == "limitation":
                    limitations.append(row)
                elif row["kind"] == "trace":
                    traces.append(row)
                elif row["kind"] in ("span", "span_agg"):
                    observations = row.get("observations", 1)
                    if row["kind"] == "span_agg" and row["name"] == "generation" and item_batch is not None:
                        item_batch["generation_cpu_s"] = row["cpu_wall_s"]
                    if item_batch is not None:
                        extra = {"batch": "batch_wall_s", "cpu_to_cuda": "h2d_cpu_s",
                                 "prefetch_wait": "prefetch_wait_s", "cache_assembly": "cache_assembly_s"}.get(row["name"])
                        if extra:
                            item_batch[extra] = (item_batch[extra] or 0) + row["cpu_wall_s"]
                        if row["name"] == "cpu_to_cuda":
                            item_batch["h2d_count"] += observations
                    if row.get("query_id") is not None:
                        query_keys = ("query_index", "repeat", "query_id", "role", "stage", "phase", "name")
                        query_key = tuple(row.get(k) for k in query_keys)
                        query_item = query_groups.setdefault(query_key, {
                            **dict(zip(query_keys, query_key)), "observations": 0,
                            "cpu_wall_sum_s": 0., "gpu_elapsed_sum_s": None})
                        query_item["observations"] += observations
                        query_item["cpu_wall_sum_s"] += row["cpu_wall_s"]
                        if row.get("gpu_elapsed_s") is not None:
                            query_item["gpu_elapsed_sum_s"] = (query_item["gpu_elapsed_sum_s"] or 0) + row["gpu_elapsed_s"]
                    if item_batch is not None:
                        name = row["name"]
                        target = {"vanilla_prefill": "prefill_gpu_s", "cached_query_prefill": "prefill_gpu_s",
                                  "decode": "decode_gpu_s", "cpu_to_cuda": "h2d_gpu_s", "cuda_to_cpu": "d2h_gpu_s"}.get(name)
                        if target and row.get("gpu_elapsed_s") is not None:
                            item_batch[target] = (item_batch[target] or 0) + row["gpu_elapsed_s"]
                        if name in ("cpu_to_cuda", "cuda_to_cpu"):
                            item_batch["h2d_bytes" if name == "cpu_to_cuda" else "d2h_bytes"] += row.get("tensor_bytes", 0)
                        for field in ("peak_allocated_bytes", "peak_reserved_bytes"):
                            if row.get(field) is not None:
                                item_batch[field] = max(item_batch[field] or 0, row[field])
                    key = tuple(row.get(k) for k in fields[:4])
                    item = groups.setdefault(key, {**dict(zip(fields[:4], key)), "observations": 0,
                        "cpu_wall_sum_s": 0., "gpu_elapsed_sum_s": None, "tensor_bytes": 0, "input_tokens": 0})
                    item["observations"] += observations
                    item["cpu_wall_sum_s"] += row["cpu_wall_s"]
                    if row.get("gpu_elapsed_s") is not None:
                        item["gpu_elapsed_sum_s"] = (item["gpu_elapsed_sum_s"] or 0) + row["gpu_elapsed_s"]
                    item["tensor_bytes"] += row.get("tensor_bytes") or 0
                    item["input_tokens"] += row.get("input_tokens") or 0
    # Forward GPU records are flushed after the generation metadata.
    for item in batches.values():
        if item["decode_forward_count"] == 0 and item["prefill_gpu_s"] is not None:
            item["decode_gpu_s"] = 0.
    memory = {"sampled_gpu_peak_used_bytes": None, "processes": {}}
    resources = directory / "resources.jsonl"
    if resources.exists():
        with resources.open(encoding="utf-8") as handle:
            for line in handle:
                sample = json.loads(line)
                for proc in sample.get("processes", []):
                    identity = f"{proc['pid']}:{proc['created_at']}"
                    entry = memory["processes"].setdefault(identity, {"role": proc["role"],
                        "rss_peak_bytes": 0, "uss_peak_bytes": None, "pss_peak_bytes": None,
                        "minor_fault_delta_sum": None, "major_fault_delta_sum": None,
                        "read_bytes_delta_sum": None, "write_bytes_delta_sum": None,
                        "counter_scope": "between samples; excludes activity before first/after last sample"})
                    for source, target in (("rss_bytes", "rss_peak_bytes"), ("uss_bytes", "uss_peak_bytes"), ("pss_bytes", "pss_peak_bytes")):
                        if proc.get(source) is not None:
                            entry[target] = max(entry[target] or 0, proc[source])
                    delta = proc.get("delta", {})
                    if delta.get("status") == "measured":
                        for source, target in (("minor_faults", "minor_fault_delta_sum"), ("major_faults", "major_fault_delta_sum"),
                                               ("read_bytes", "read_bytes_delta_sum"), ("write_bytes", "write_bytes_delta_sum")):
                            entry[target] = (entry[target] or 0) + delta[source]
                for values in csv.reader(sample.get("gpu_csv", "").splitlines()):
                    if len(values) == 5:
                        used = int(float(values[2].strip()) * 1024**2)
                        memory["sampled_gpu_peak_used_bytes"] = max(memory["sampled_gpu_peak_used_bytes"] or 0, used)
    report = {"schema_version": SCHEMA, "intervals_overlap": True,
              "timing_semantics": "interval sums, not additive wall-clock or pure GPU kernel time",
              "spans": list(groups.values()), "traces": traces, "limitations": limitations,
              "memory_and_faults": memory, "requests": requests,
              "trace_coverage": [{"role": r, "route": route, "status": next((
                  t["status"] for t in traces if t["role"] == r and t["route"] == route), "not_captured")}
                  for r in ("small", "large") for route in ("vanilla", "kv")]}
    (directory / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if query_groups:
        with (directory / "per_query_spans.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("query_index", "repeat", "query_id", "role", "stage", "phase", "name",
                                                       "observations", "cpu_wall_sum_s", "gpu_elapsed_sum_s"))
            writer.writeheader()
            writer.writerows(query_groups.values())
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(groups.values())
    batch_fields = ["role", "stage", "phase", "request_id", "batch_id", "generation_cpu_s", "output_tokens",
                    "decode_forward_count", "prefill_gpu_s", "decode_gpu_s", "h2d_bytes", "d2h_bytes",
                    "h2d_gpu_s", "d2h_gpu_s", "peak_allocated_bytes", "peak_reserved_bytes",
                    "batch_wall_s", "h2d_cpu_s", "h2d_count", "prefetch_wait_s", "cache_assembly_s"]
    with (directory / "batches.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=batch_fields)
        writer.writeheader()
        writer.writerows(batches.values())
    return report
