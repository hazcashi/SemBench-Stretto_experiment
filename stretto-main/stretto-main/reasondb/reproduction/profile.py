"""One source of truth for model roles, routes and the experiment configuration."""
import hashlib
import json
from pathlib import Path

from reasondb.config.model_registry import ModelRegistry

# Files a seeded experiment copies instead of re-running phase 0 (8B filter statistics,
# upstream query generation) and instead of re-asking GPT-4o for already pinned configs.
SEED_FILES = ("filter_stats.json", "queries.json", "prompt_pins.json", "preparation.json", "identity.json")


def load_profile(path):
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    registry = ModelRegistry.get()
    for role in ("small", "large"):
        spec = registry.spec_by_key(profile[role]["key"])
        if spec.modality != "text":
            raise ValueError("single-GPU profile supports text checkpoints only")
        profile[role] = {**profile[role], "model_name": spec.model_name,
                         "port": spec.port, "method_prefix": spec.method_prefix}
    if profile["small"]["port"] == profile["large"]["port"]:
        raise ValueError("model ports must be distinct")
    batch = profile["batch_size"]
    if profile["compression_ratio"] != 0.8 or not (batch == "auto" or (type(batch) is int and batch in (1, 2, 4, 8, 16, 32, 64))):
        raise ValueError("single-GPU baseline supports physical cr=0.8 and batch_size=\"auto\" (upstream sizing) or 1/2/4/8/16/32/64")
    if profile.get("metadata_workaround") not in (None, "v2"):
        raise ValueError("metadata_workaround must be absent or \"v2\"")
    selection = profile.get("query_indices")
    if selection is not None or "repeats" in profile:
        if profile.get("workload") != "rotowire_random":
            raise ValueError("query_indices/repeats only apply to the rotowire_random workload")
        if (not isinstance(selection, list) or not selection or len(set(selection)) != len(selection)
                or any(type(i) is not int or not 0 <= i < 60 for i in selection)):
            raise ValueError("query_indices must be distinct 0-based indices into the 60 generated queries")
        if type(profile.get("repeats", 1)) is not int or not 1 <= profile.get("repeats", 1) <= 10:
            raise ValueError("repeats must be an integer from 1 to 10")
    seed = profile.get("seed_state")
    if seed is not None:
        if profile.get("workload") != "rotowire_random":
            raise ValueError("seed_state only applies to the rotowire_random workload")
        if not isinstance(seed, dict) or not seed.get("path") or set(seed.get("files", {})) != set(SEED_FILES):
            raise ValueError(f"seed_state needs a path and sha256 for exactly {SEED_FILES}")
    if profile["reports_limit"] <= 0:
        raise ValueError("reports_limit must be positive")
    if profile.get("workload", "fixed") not in ("fixed", "rotowire_random"):
        raise ValueError("Unknown reproduction workload")
    if profile.get("workload") == "rotowire_random" and (
        profile["reports_limit"] != 728 or profile.get("expected_queries") != 60
    ):
        raise ValueError("rotowire_random requires all 728 reports and 60 queries")
    profile["cache_namespace"] = profile["name"] + "_" + hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()[:12]
    return profile


def planned_runs(profile):
    """Scored benchmark executions a completed workload must contain."""
    if profile.get("query_indices") is not None:
        return len(profile["query_indices"]) * profile.get("repeats", 1)
    return profile.get("expected_queries", 1)


def build_configurator(profile):
    from reasondb.interface.default_operator_toolbox import OperatorSpec, build_toolbox
    from reasondb.optimizer.configurator import PlanConfigurator
    from reasondb.reasoning.llm import GPT4o

    small, large = (profile[r]["model_name"] for r in ("small", "large"))
    # These values express upstream's ordering assumptions, not measured accuracy.
    # Stretto's runtime/quality profiler observes the new models during optimization.
    specs = (
        OperatorSpec(small, .8, .3, 3.5, 1.0, 3.0),
        OperatorSpec(small, .0, .9, 5.0, 1.7, 3.7, vanilla=True),
        OperatorSpec(large, .8, .3, 6.5, 2.0, 4.0),
        OperatorSpec(large, .0, .9, 8.0, 2.9, 4.7, vanilla=True),
    )
    toolbox = build_toolbox(
        text_active=((small, .8), (large, .8)), image_active=(),
        text_specs=specs, image_specs=(), small_models=frozenset({small}),
        text_only=True, use_indexes=False, in_memory=(),
    )
    return PlanConfigurator(llm=GPT4o(), physical_operators=toolbox)
