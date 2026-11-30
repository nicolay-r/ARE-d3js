import sys
import unittest
from os.path import dirname, join, realpath

WEB_ROOT = dirname(dirname(realpath(__file__)))
sys.path.insert(0, WEB_ROOT)

from demo.providers.int_predict import IntPredictProvider


class TestIntPredictProvider(unittest.TestCase):

    def test_label_is_a_single_uint(self):
        rows = list(IntPredictProvider.handle_iter(
            data_it=[(7, 1), (8, 2), (9, 0)]))
        self.assertEqual(rows[0], [7, 1])
        self.assertEqual(rows[1], [8, 2])
        self.assertEqual(rows[2], [9, 0])

    def test_raw_out_is_cast_to_uint(self):
        rows = list(IntPredictProvider.handle_iter(
            data_it=[(7, " 1 "), (8, '"2"'), (9, "'0'")]))
        self.assertEqual(rows[0], [7, 1])
        self.assertEqual(rows[1], [8, 2])
        self.assertEqual(rows[2], [9, 0])

    def test_integral_float_is_cast_to_uint(self):
        # A blank cell makes pandas read the column back as float.
        rows = list(IntPredictProvider.handle_iter(
            data_it=[(7, 1.0), (8, "2.0")]))
        self.assertEqual(rows[0], [7, 1])
        self.assertEqual(rows[1], [8, 2])

    def test_unclassified_reply_is_left_blank(self):
        prose = (
            "Based on the given text, I would classify the sentiment attitude "
            "of [SUBJECT] (Украине, Ukraine) to [OBJECT] (США, USA) as 1, positive."
        )
        rows = list(IntPredictProvider.handle_iter(
            data_it=[(7, prose), (8, None), (9, "nan"), (10, 1)]))
        self.assertEqual(rows[0], [7, None])
        self.assertEqual(rows[1], [8, None])
        self.assertEqual(rows[2], [9, None])
        self.assertEqual(rows[3], [10, 1])


if __name__ == "__main__":
    unittest.main()
