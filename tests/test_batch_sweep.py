import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("batch_sweep", ROOT / "scripts/run_batch_sweep.py")
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 32, 64])
def test_normal_profile_changes_only_size_and_batch(tmp_path, batch):
    import sys
    sys.path.insert(0, str(ROOT / "stretto-main/stretto-main"))
    from reasondb.reproduction.profile import load_profile
    base = json.loads((ROOT / "configs/single_gpu.json").read_text())
    changed = sweep.case_config(base, batch)
    assert changed == {**base, "reports_limit": 728, "batch_size": batch}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(changed))
    assert load_profile(path)["batch_size"] == batch


def test_refuses_silent_batch_one_fallback(tmp_path):
    path = tmp_path / "small_requests.jsonl"
    path.write_text(json.dumps({"status": 200, "inference_stats": {
        "path": "vanilla", "batch_size": 1, "n_items": 8}})+"\n")
    with pytest.raises(RuntimeError, match="observed batch=1"):
        sweep.validate_requests(tmp_path, 4)
    assert sweep.validate_requests(tmp_path, 1) == 1
