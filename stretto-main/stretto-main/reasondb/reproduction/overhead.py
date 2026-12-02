"""Telemetry overhead A/B on the real model servers.

Sends identical /text_qa requests (KV cr=0.8 and vanilla; boolean and extract questions)
to both backends while switching the telemetry mode between requests in the same server
processes (``/_telemetry``). Modes are interleaved in a rotated order each round, so
drift (thermal, page cache, allocator growth) is spread across modes. The reported number
is client wall time per request, which includes the request-end telemetry flush.
"""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import time

MODES = ("off", "light", "detailed")
QUESTIONS = {"boolean": "Did the home team win the game?",
             "extract": "Which player scored the most points in the game?"}
ROUTES = ("kv", "vanilla")
THRESHOLD_PCT = 2.0


def read_reports(subset_dir, count):
    import pandas as pd
    frame = pd.read_csv(Path(subset_dir) / "reports.csv")
    texts = [text for text in frame["report"].tolist() if isinstance(text, str) and text.strip()]
    if len(texts) < count:
        raise RuntimeError(f"Only {len(texts)} reports available; need {count}")
    return texts[:count]


def post(port, path, payload, timeout=3600):
    import requests
    response = requests.post(f"http://127.0.0.1:{port}{path}", json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def summarize_rows(rows):
    """Median client wall per (role, route, question, mode) and overhead against off."""
    groups = {}
    for row in rows:
        groups.setdefault((row["role"], row["route"], row["question"], row["mode"]), []).append(row["client_wall_s"])
    cases = []
    for role, route, question in sorted({key[:3] for key in groups}):
        off = groups.get((role, route, question, "off"))
        if not off:
            continue
        base = statistics.median(off)
        case = {"role": role, "route": route, "question": question}
        for mode in MODES:
            values = groups.get((role, route, question, mode))
            if not values:
                continue
            median = statistics.median(values)
            case[mode] = {"n": len(values), "median_s": median, "min_s": min(values), "max_s": max(values),
                          "overhead_pct_vs_off": 100 * (median / base - 1) if base else None}
        cases.append(case)
    light = [c["light"]["overhead_pct_vs_off"] for c in cases if "light" in c]
    return {"cases": cases, "threshold_pct": THRESHOLD_PCT,
            "light_max_overhead_pct": max(light) if light else None,
            "light_within_threshold": bool(light) and max(light) < THRESHOLD_PCT,
            "metric": "client wall seconds per /text_qa request, median over rounds"}


def run_overhead_ab(profile, subset_dir, run_dir, cache_root, *, reports=96, rounds=5, set_stage=None):
    if set_stage:
        set_stage("overhead_ab")
    texts = read_reports(subset_dir, reports)
    cache_dir = str(Path(cache_root) / "overhead-ab" / profile["cache_namespace"] / "kv-text-qa-cache")
    base = {"column_name": "reports.report", "cache_dir": cache_dir, "keep_in_memory": False}
    ports = {role: profile[role]["port"] for role in ("small", "large")}

    def set_mode(mode):
        for port in ports.values():
            if post(port, "/_telemetry", {"mode": mode}, timeout=30)["mode"] != mode:
                raise RuntimeError(f"Server did not switch telemetry to {mode}")

    set_mode("off")
    for role, port in ports.items():
        prepared = post(port, "/prepare_caches", {**base, "texts": texts, "vanilla": False,
                        "effective_compression_ratio": 0.8, "materialized_compression_ratio": 0.8})
        if prepared.get("n_missing") or prepared.get("n_generation_errors"):
            raise RuntimeError(f"{role}: KV caches not ready for the A/B texts: {prepared}")

    def request(role, route, question):
        ratio = 0.0 if route == "vanilla" else 0.8
        payload = {**base, "texts": texts, "questions": [QUESTIONS[question]] * len(texts),
                   "boolean": question == "boolean", "vanilla": route == "vanilla",
                   "effective_compression_ratio": ratio, "materialized_compression_ratio": ratio}
        started = time.perf_counter()
        result = post(ports[role], "/text_qa", payload)
        wall = time.perf_counter() - started
        stats = result.get("stats") or {}
        if stats.get("n_errors"):
            raise RuntimeError(f"{role}/{route}/{question}: backend reported errors {stats}")
        answers = hashlib.sha256(json.dumps(result.get("answers"), sort_keys=True).encode()).hexdigest()
        return wall, stats, answers

    cases = [(role, route, question) for role in ports for route in ROUTES for question in QUESTIONS]
    for case in cases:  # Warm-up in off mode; excluded from the comparison.
        request(*case)
    rows = []
    answer_hashes = {}
    for round_index in range(rounds):
        order = MODES[round_index % len(MODES):] + MODES[:round_index % len(MODES)]
        for mode in order:
            set_mode(mode)
            for role, route, question in cases:
                wall, stats, answers = request(role, route, question)
                answer_hashes.setdefault((role, route, question), set()).add(answers)
                rows.append({"round": round_index, "mode": mode, "role": role, "route": route,
                             "question": question, "texts": len(texts), "client_wall_s": wall,
                             "batch_size": stats.get("batch_size"), "n_batches": stats.get("n_batches"),
                             "answers_sha256": answers})
                print(f"[overhead] round={round_index} mode={mode} {role}/{route}/{question} "
                      f"{wall:.3f}s batch={stats.get('batch_size')}", flush=True)
    set_mode("off")
    with (Path(run_dir) / "overhead_ab.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize_rows(rows)
    summary.update(reports=len(texts), rounds=rounds, warmup="one request per case in off mode, excluded",
                   outputs_identical_across_modes={"/".join(k): len(v) == 1 for k, v in answer_hashes.items()},
                   batch_size_setting=profile["batch_size"])
    (Path(run_dir) / "overhead_ab_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for case in summary["cases"]:
        parts = [f"{mode}={case[mode]['median_s']:.3f}s ({case[mode]['overhead_pct_vs_off']:+.2f}%)"
                 for mode in MODES if mode in case]
        print(f"[overhead] {case['role']}/{case['route']}/{case['question']}: " + ", ".join(parts), flush=True)
    verdict = "PASS" if summary["light_within_threshold"] else "FAIL"
    print(f"[overhead] light max overhead {summary['light_max_overhead_pct']:+.2f}% "
          f"(threshold {THRESHOLD_PCT}%): {verdict}", flush=True)
    return summary
