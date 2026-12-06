import unittest

from inertia.sim.tyres import TyreSet, grip_at_wear


class TyresTest(unittest.TestCase):
    def test_grip_follows_compound_specs(self):
        self.assertGreater(grip_at_wear("soft", 0.0), grip_at_wear("medium", 0.0))
        self.assertGreater(grip_at_wear("medium", 0.0), grip_at_wear("hard", 0.0))
        self.assertAlmostEqual(grip_at_wear("medium", 1.0), 0.65 - 0.12)  # worn grip minus the full cliff
        self.assertGreater(grip_at_wear("hard", 1.0), grip_at_wear("soft", 1.0))

    def test_wear_grows_with_distance_load_and_compound(self):
        soft, hard = TyreSet("soft"), TyreSet("hard")
        for tyres in (soft, hard):
            tyres.run(100.0, 0.0, 0.001, 0.5, 1.0)
        self.assertAlmostEqual(hard.wear, 0.062)
        self.assertAlmostEqual(soft.wear, 0.155)
        cornering = TyreSet("hard")
        cornering.run(100.0, 4.0, 0.001, 0.5, 1.0)
        self.assertAlmostEqual(cornering.wear, 0.062 * 1.5)

    def test_change_resets_wear_and_records_compounds(self):
        tyres = TyreSet("medium")
        tyres.run(500.0, 2.0, 0.001, 0.5, 1.0)
        tyres.change("hard")
        self.assertEqual((tyres.compound, tyres.wear), ("hard", 0.0))
        self.assertEqual(tyres.compounds_used, ["medium", "hard"])
        with self.assertRaises(ValueError):
            tyres.change("wet")


if __name__ == "__main__":
    unittest.main()
