"""Scoped workaround for DuckDB 1.3.0/VSS mutable metadata HNSW failures (recovery v2).

Same logic as ``scripts/stretto_metadata_cleanup_workaround.py``, which completed queries
22-51 of the 2026-10-28/29 run. On the rented host, repeated INSERT/DELETE on the main
connection's temporary metadata HNSW index (``main.cos_idx``) first hung in
``DatabaseMetadata.clean_up()`` and later crashed (SIGSEGV) in an embedding INSERT.

Only that temporary index is dropped; the original cosine-distance SQL still searches
the same rows, now by an exact scan. Persisted indexes, LLM inference, KV caches and
query optimization are unchanged. This is a deviation from upstream: exact scan and
approximate HNSW can differ in boundary cases. It is enabled only by the profile key
``"metadata_workaround": "v2"`` and recorded in the run manifest.
"""
from functools import wraps
import time

DESCRIPTION = ("v2: drop main temporary metadata HNSW index (main.cos_idx) after prepare and "
               "before clean_up; original cosine SQL runs as an exact scan; persistent indexes unchanged")


def install(metadata_class=None):
    if metadata_class is None:
        from reasondb.database.metadata import DatabaseMetadata
        metadata_class = DatabaseMetadata
    if getattr(metadata_class.clean_up, "_stretto_metadata_scan_v2", False):
        return
    original = metadata_class.clean_up
    original_prepare = metadata_class.prepare

    @wraps(original_prepare)
    async def prepare(self, *args, **kwargs):
        result = await original_prepare(self, *args, **kwargs)
        # Dropping after setup prevents subsequent INSERTs from mutating HNSW.
        self.database.sql("DROP INDEX IF EXISTS main.cos_idx")
        return result

    @wraps(original)
    def clean_up(self, table_name):
        # Also handles an already-prepared metadata instance at installation time.
        self.database.sql("DROP INDEX IF EXISTS main.cos_idx")
        return original(self, table_name)

    clean_up._stretto_metadata_scan_v2 = True
    metadata_class.clean_up = clean_up
    metadata_class.prepare = prepare


def install_cleanup_timing(executor_class=None):
    """Print one line around Executor.clean_up so a hang is visible in the console log."""
    if executor_class is None:
        from reasondb.executor import Executor
        executor_class = Executor
    if getattr(executor_class.clean_up, "_stretto_cleanup_timing", False):
        return
    original = executor_class.clean_up

    @wraps(original)
    def clean_up(self, *args, **kwargs):
        started = time.monotonic()
        print(f"[metadata] cleanup start tables={len(getattr(self, 'to_clean_up', []))}", flush=True)
        result = original(self, *args, **kwargs)
        print(f"[metadata] cleanup complete seconds={time.monotonic() - started:.3f}", flush=True)
        return result

    clean_up._stretto_cleanup_timing = True
    executor_class.clean_up = clean_up
