import unittest
from datetime import datetime

import polars as pl
from omegaconf import OmegaConf

from bonsai.functional.outcomes import get_index_dates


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
