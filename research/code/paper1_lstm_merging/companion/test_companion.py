"""Fast analytical checks. The original study tests remain independent."""
import csv
import unittest
from pathlib import Path

import numpy as np

from tables import errors


class CompanionTests(unittest.TestCase):
    def test_boundary_and_event_level_errors(self):
        h = np.zeros((2, 30, 4))
        y = np.zeros((2, 50, 2))
        forecast = y.copy()
        forecast[1, :, 1] = 1.0
        rows = errors(h, forecast, y)
        np.testing.assert_allclose(rows[0], 0)
        # A one-metre jump produces impulse trains at the observation boundary.
        np.testing.assert_allclose(rows[1], [10/50, 10/np.sqrt(50), 200/50,
                                             100*np.sqrt(2/50), 4000/50,
                                             1000*np.sqrt(6/50)])

    def test_nonfinite_input_rejected(self):
        f = np.zeros((1, 50, 2))
        f[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            errors(np.zeros((1, 30, 4)), f, np.zeros_like(f))

    def test_companion_counts_and_order(self):
        folder = Path(__file__).parent / "tables"
        with (folder / "table-7.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 5)
        self.assertEqual(sum(int(r["records"]) for r in rows), 2835)
        with (folder / "table-8.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(int(row["records"]), {"generated": 200, "reference": 1000}[row["source"]])
            self.assertLessEqual(float(row["Q25"]), float(row["median"]))
            self.assertLessEqual(float(row["median"]), float(row["Q75"]))


if __name__ == "__main__":
    unittest.main()
