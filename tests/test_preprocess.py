import unittest

import pandas as pd

from src.data.preprocess import (
    build_index_maps,
    cut_time_window,
    filter_positive,
    k_core,
)


class PreprocessTests(unittest.TestCase):
    def test_filter_positive_keeps_latest_positive_review_per_pair(self):
        reviews = pd.DataFrame([
            (7, 42, True, 1.0, "2021-01-01"),
            (7, 42, True, 4.0, "2021-03-01"),
            (7, 42, False, 8.0, "2021-04-01"),
        ], columns=["user_id", "app_id", "is_recommended", "hours", "date"])

        result = filter_positive(reviews)

        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "hours"], 4.0)

    def test_cut_time_window_keeps_cutoff_day(self):
        reviews = pd.DataFrame({
            "date": ["2020-12-31", "2021-01-01", "2021-01-02"],
            "user_id": [1, 1, 1],
            "app_id": [10, 11, 12],
        })

        result = cut_time_window(reviews, "2021-01-01")

        self.assertEqual(result["app_id"].tolist(), [11, 12])

    def test_k_core_repeats_until_cascade_is_removed(self):
        edges = [
            (1, "a"), (1, "x"),
            (2, "a"), (2, "b"),
            (3, "b"), (3, "c"),
            (4, "c"), (4, "d"),
            (5, "d"), (5, "e"),
            (6, "e"), (6, "f"),
            (7, "f"), (7, "g"),
            (8, "g"), (8, "h"),
        ]
        interactions = pd.DataFrame(edges, columns=["user_id", "app_id"])

        result = k_core(interactions, k=2)

        self.assertTrue(result.empty)

    def test_index_maps_are_contiguous_and_sorted_by_source_id(self):
        interactions = pd.DataFrame({
            "user_id": [20, 10, 20, 10],
            "app_id": [200, 200, 100, 100],
        })

        indexed, maps = build_index_maps(interactions)

        self.assertEqual(maps, {"n_users": 2, "n_items": 2})
        self.assertEqual(
            indexed[["user_id", "u_idx"]].drop_duplicates()
            .sort_values("user_id")["u_idx"].tolist(),
            [0, 1],
        )
        self.assertEqual(
            indexed[["app_id", "i_idx"]].drop_duplicates()
            .sort_values("app_id")["i_idx"].tolist(),
            [0, 1],
        )


if __name__ == "__main__":
    unittest.main()
