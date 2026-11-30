import sqlite3
import sys
import tempfile
import unittest
from os.path import dirname, join, realpath

WEB_ROOT = dirname(dirname(realpath(__file__)))
sys.path.insert(0, WEB_ROOT)

from arelight.utils import init_provider
from arelight_preset import PROVIDERS_DIR


class TestSqlitePredictProviders(unittest.TestCase):

    def test_labels_roundtrip_keeps_other_tables(self):
        writer = init_provider(join(PROVIDERS_DIR, "sqlite3_writer.py"), table_name="predict")
        reader = init_provider(join(PROVIDERS_DIR, "sqlite3_reader.py"), table_name="predict")
        with tempfile.TemporaryDirectory() as folder:
            path = join(folder, "example-test.sqlite")
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE contents (id TEXT, text TEXT)")
            connection.execute("INSERT INTO contents VALUES ('doc:0', 'kept')")
            connection.commit()
            connection.close()

            writer.set_target(path)
            with writer:
                writer.write(header=None, contents_it=iter([["doc:0", 1], ["doc:1", None]]))

            labels = {row["id"]: row["label_uint"] for _, row in reader.read(path)}
            connection = sqlite3.connect(path)
            kept = connection.execute("SELECT text FROM contents WHERE id='doc:0'").fetchone()
            connection.close()

        self.assertEqual(labels["doc:0"], 1)
        self.assertIsNone(labels["doc:1"])
        self.assertEqual(kept[0], "kept")


if __name__ == "__main__":
    unittest.main()
