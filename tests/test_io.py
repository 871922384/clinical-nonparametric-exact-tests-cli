import json
import os
import tempfile
import unittest

from clinical_nonparam_cli import io


class TestParsing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def test_csv(self):
        path = self._write("t.csv", "a,b\n1,2\n3,4\n")
        table = io.read_table(path)
        self.assertEqual(table.column_names, ["a", "b"])
        self.assertEqual(table.n_rows, 2)
        self.assertEqual(table.numeric("a"), [1.0, 3.0])

    def test_csv_missing(self):
        path = self._write("t.csv", "a,b\n1,\n,4\nNA,5\n")
        table = io.read_table(path)
        self.assertIsNone(io.to_float(table.values("a")[1]))
        self.assertIsNone(io.to_float(table.values("b")[0]))
        self.assertIsNone(io.to_float(table.values("a")[2]))

    def test_json_records(self):
        path = self._write("t.json", json.dumps([{"a": 1, "b": 2}, {"a": 3, "b": 4}]))
        table = io.read_table(path)
        self.assertEqual(table.numeric("b"), [2.0, 4.0])

    def test_json_columns(self):
        path = self._write("t.json", json.dumps({"a": [1, 2], "b": [3, 4]}))
        table = io.read_table(path)
        self.assertEqual(table.numeric("a"), [1.0, 2.0])

    def test_json_columns_data(self):
        path = self._write("t.json", json.dumps({"columns": ["a", "b"], "data": [[1, 2]]}))
        table = io.read_table(path)
        self.assertEqual(table.values("b"), ["2"])

    def test_json_null(self):
        path = self._write("t.json", json.dumps([{"a": None}, {"a": 5}]))
        table = io.read_table(path)
        self.assertIsNone(io.to_float(table.values("a")[0]))

    def test_column_not_found(self):
        path = self._write("t.csv", "a\n1\n")
        table = io.read_table(path)
        with self.assertRaises(KeyError):
            table.values("z")

    def test_grouped_numeric(self):
        path = self._write("t.csv", "g,v\nA,1\nA,2\nB,3\nB,\n")
        table = io.read_table(path)
        groups = io.grouped_numeric(table, "g", "v")
        self.assertEqual(groups, {"A": [1.0, 2.0], "B": [3.0]})

    def test_paired_numeric(self):
        path = self._write("t.csv", "a,b\n1,2\n3,\n4,5\n")
        table = io.read_table(path)
        xs, ys = io.paired_numeric(table, "a", "b")
        self.assertEqual(xs, [1.0, 4.0])
        self.assertEqual(ys, [2.0, 5.0])

    def test_parse_table_string_rows(self):
        self.assertEqual(io.parse_table_string("8,2;3,9"), [[8, 2], [3, 9]])

    def test_parse_table_string_flat(self):
        self.assertEqual(io.parse_table_string("8,2,3,9"), [[8, 2], [3, 9]])

    def test_contingency(self):
        path = self._write("t.csv", "r,c\nA,x\nA,x\nA,y\nB,y\n")
        table = io.read_table(path)
        mat, rows, cols = io.contingency_from_rows(table, "r", "c")
        self.assertEqual(rows, ["A", "B"])
        self.assertEqual(cols, ["x", "y"])
        self.assertEqual(mat, [[2, 1], [0, 1]])

    def test_empty_csv(self):
        path = self._write("t.csv", "")
        with self.assertRaises(ValueError):
            io.read_table(path)

    def test_to_float(self):
        self.assertEqual(io.to_float(" 1.5 "), 1.5)
        self.assertIsNone(io.to_float("abc"))
        self.assertIsNone(io.to_float(""))
        self.assertIsNone(io.to_float("NaN"))

    def test_parse_number_list(self):
        self.assertEqual(io.parse_number_list("1, 2,3"), [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
