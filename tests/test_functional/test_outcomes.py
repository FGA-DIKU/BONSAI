import unittest
from datetime import datetime

import polars as pl
from omegaconf import OmegaConf

from bonsai.functional.outcomes import binarize_split, get_index_dates


class TestOutcomes(unittest.TestCase):
    def test_index_dates_match_drops_null_times(self):
        df = pl.DataFrame(
            {
                "subject_id": [1, 1, 2, 2],
                "code": ["SEX//MAND", "LABTEST//A", "SEX//MAND", "ETH//X"],
                "time": [None, datetime(2020, 1, 5), None, None],
            }
        )
        cfg = OmegaConf.create(
            {
                "mode": "match",
                "missing": "drop",
                "args": {
                    "occurrence": "first",
                    "criteria": {
                        "all": [
                            {
                                "column": "code",
                                "operator": "in",
                                "value": ["SEX//MAND"],
                            },
                            {
                                "column": "code",
                                "operator": "in",
                                "value": ["LABTEST//A", "ETH//X"],
                            },
                        ]
                    },
                },
            }
        )

        index_dates = get_index_dates(df, cfg)
        self.assertEqual(
            index_dates.to_dict(as_series=False),
            {"subject_id": [1], "index_date": [datetime(2020, 1, 5)]},
        )


if __name__ == "__main__":
    unittest.main()

    def test_binarize_split_keeps_one_split(self):
        outcomes = pl.DataFrame(
            {
                "subject_id": [1, 2, 3],
                "split": ["train", "held_out", "held_out"],
                "index_date": [datetime(2020, 1, 1)] * 3,
                "censor_date": [datetime(2020, 1, 1)] * 3,
                "outcome_date": [datetime(2020, 6, 1), datetime(2020, 6, 1), None],
            }
        )
        result = binarize_split(outcomes, "held_out", start_include={"days": 0})
        self.assertEqual(sorted(result), [2, 3])
        self.assertEqual([result[2]["label"], result[3]["label"]], [1, 0])
