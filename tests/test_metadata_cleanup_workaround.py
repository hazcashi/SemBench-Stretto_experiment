"""Regression for repeated mutation of the temporary metadata embedding table."""
import importlib.util
import asyncio
from pathlib import Path

import duckdb
import pytest


@pytest.mark.parametrize("retain_row", [False, True])
def test_metadata_cleanup_repeated_hnsw_deletes(retain_row):
    from reasondb.database.metadata import DatabaseMetadata

    path = Path(__file__).resolve().parents[1] / "scripts/stretto_metadata_cleanup_workaround.py"
    spec = importlib.util.spec_from_file_location("cleanup_workaround", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Subclass avoids changing the class used by other tests in this process.
    class Metadata(DatabaseMetadata):
        pass

    module.install(Metadata)
    installed = Metadata.clean_up
    module.install(Metadata)
    assert Metadata.clean_up is installed
    connection = duckdb.connect()
    connection.execute("LOAD vss")
    tables = ["__hidden_column_parents_temp__", "__hidden_column_parameters_temp__",
              "__hidden_columns_temp__", "__image_columns_temp__",
              "__audio_columns_temp__", "__text_columns_temp__"]
    for table in tables:
        connection.execute(f"CREATE TABLE {table} (table_name VARCHAR)")
    connection.execute("CREATE TABLE __hidden_column_free_form_embeddings_temp__ "
                       "(table_name VARCHAR, embedding FLOAT[1536])")
    connection.execute("CREATE INDEX cos_idx ON __hidden_column_free_form_embeddings_temp__ "
                       "USING HNSW (embedding) WITH (metric='cosine')")

    class Database:
        def sql(self, query, args=None):
            return connection.execute(query, args)

        def commit(self):
            connection.commit()

    metadata = Metadata.__new__(Metadata)
    metadata.database = Database()
    try:
        # Keep a nonmatching row to verify cleanup does not discard unrelated data.
        if retain_row:
            connection.execute("INSERT INTO __hidden_column_free_form_embeddings_temp__ "
                               "SELECT 'retained', list_transform(range(1536), x -> 1::FLOAT)::FLOAT[1536]")
        for index in range(100):
            name = f"table_{index}"
            connection.execute(
                "INSERT INTO __hidden_column_free_form_embeddings_temp__ "
                "SELECT ?, list_transform(range(1536), x -> ((x+?)%19)::FLOAT)::FLOAT[1536] "
                "FROM range(20)", [name, index])
            metadata.clean_up(name)
            assert connection.execute(
                "SELECT count(*) FROM __hidden_column_free_form_embeddings_temp__"
            ).fetchone()[0] == int(retain_row)
            assert connection.execute(
                "SELECT count(*) FROM duckdb_indexes() WHERE index_name='cos_idx'"
            ).fetchone()[0] == 0
        if retain_row:
            assert connection.execute(
                "SELECT table_name FROM __hidden_column_free_form_embeddings_temp__ "
                "ORDER BY array_cosine_distance(embedding, "
                "list_transform(range(1536), x -> 1::FLOAT)::FLOAT[1536]) LIMIT 1"
            ).fetchone()[0] == "retained"
    finally:
        connection.close()


def test_prepare_keeps_persistent_index_and_cosine_results():
    """Preparing temporary metadata must not remove an attached table's index."""
    path = Path(__file__).resolve().parents[1] / "scripts/stretto_metadata_cleanup_workaround.py"
    spec = importlib.util.spec_from_file_location("cleanup_workaround_prepare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    connection = duckdb.connect()
    connection.execute("LOAD vss")
    connection.execute("ATTACH ':memory:' AS persisted")
    connection.execute("CREATE TABLE persisted.emb (embedding FLOAT[3])")
    connection.execute("CREATE INDEX cos_idx ON persisted.emb USING HNSW (embedding)")

    class Database:
        def sql(self, query, args=None):
            return connection.execute(query, args)

    class Metadata:
        database = Database()

        async def prepare(self):
            self.database.sql("CREATE TABLE __hidden_column_free_form_embeddings_temp__ "
                              "(name VARCHAR, embedding FLOAT[3])")
            self.database.sql("INSERT INTO __hidden_column_free_form_embeddings_temp__ VALUES "
                              "('a', [1,0,0]), ('b', [0,1,0]), ('c', [0,0,1])")
            self.database.sql("CREATE INDEX cos_idx ON __hidden_column_free_form_embeddings_temp__ "
                              "USING HNSW (embedding) WITH (metric='cosine')")
            return "prepared"

        def clean_up(self, table_name):
            raise AssertionError("not used in this test")

    module.install(Metadata)
    try:
        assert asyncio.run(Metadata().prepare()) == "prepared"
        indexes = connection.execute(
            "SELECT database_name FROM duckdb_indexes() WHERE index_name='cos_idx'"
        ).fetchall()
        assert indexes == [("persisted",)]
        assert connection.execute(
            "SELECT name FROM __hidden_column_free_form_embeddings_temp__ "
            "WHERE array_cosine_distance(embedding, [0.9,0.1,0]::FLOAT[3]) < 0.2 "
            "ORDER BY array_cosine_distance(embedding, [0.9,0.1,0]::FLOAT[3]) LIMIT 1"
        ).fetchone() == ("a",)
    finally:
        connection.close()
