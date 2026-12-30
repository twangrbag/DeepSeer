"""禁选抽样的加权区间。只依赖 NumPy，不需要对战数据库。"""
import unittest
from unittest.mock import patch

import numpy as np
from draft import Rules


class CurriculumTest(unittest.TestCase):
    def setUp(self):
        with patch('draft.FILE') as rules_file:
            rules_file.read_text.return_value = '{"data":[]}'
            self.rules = Rules([10, 20])
        self.schedule = dict(pets=[20], boost=1.5, start_games=100, hold_games=20, decay_games=10)

    def test_no_boost_before_start(self):
        for games in (None, 0, 99):
            with self.subTest(games=games):
                self.assertIsNone(self.rules.curriculum_weights(games, self.schedule))

    def test_hold_then_decay(self):
        for games, weight in ((100, 1.5), (120, 1.5), (125, 1.25)):
            with self.subTest(games=games):
                np.testing.assert_allclose(self.rules.curriculum_weights(games, self.schedule), [1, weight])
        self.assertIsNone(self.rules.curriculum_weights(130, self.schedule))

    def test_implicit_start_is_zero(self):
        del self.schedule['start_games']
        np.testing.assert_allclose(self.rules.curriculum_weights(0, self.schedule), [1, 1.5])


if __name__ == '__main__':
    unittest.main()
