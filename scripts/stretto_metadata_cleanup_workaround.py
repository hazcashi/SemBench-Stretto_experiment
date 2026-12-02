"""Scoped workaround for DuckDB 1.3.0/VSS mutable metadata HNSW failures.

Only the main connection's temporary metadata index is disabled. The original
cosine-distance SQL still searches the same rows, using a scan. Persisted indexes,
LLM inference, KV caches, and query optimization are unchanged. Enable explicitly
in a recorded runtime overlay; do not silently change a frozen experiment bundle.
"""
from functools import wraps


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
        # Rebuilding only around DELETE fixed the hang, but a later INSERT still
        # segfaulted in the rented-host run; keep this temporary index absent.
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
