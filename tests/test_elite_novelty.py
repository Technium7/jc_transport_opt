"""Elite-cloud novelty radius follows the proposal scale."""

import unittest

from ion_npe.surrogate.novelty import elite_novelty_radius


class EliteNoveltyRadiusTests(unittest.TestCase):
    def test_tight_elite_scale_is_below_the_wide_cap(self):
        radius = elite_novelty_radius(0.05)
        self.assertLess(radius, 0.03)
        self.assertAlmostEqual(radius, min(0.03, max(0.003, 0.06 * 0.05)))

    def test_wide_elite_scale_stays_at_the_cap(self):
        self.assertAlmostEqual(elite_novelty_radius(0.5), 0.03)
        self.assertAlmostEqual(elite_novelty_radius(1.0), 0.03)


if __name__ == "__main__":
    unittest.main()
