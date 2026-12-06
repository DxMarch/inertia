import unittest

from simulation.grand_prix.policy import Action

from inertia.driver import Driver
from inertia.sim.grand_prix import MechanicsConfig, RaceConfig, run_race


class GrandPrixTest(unittest.TestCase):
    def test_a_stop_on_a_second_compound_classifies_and_no_stop_disqualifies(self):
        # Our driver on the CPU camera; it pits when the window's last lap comes.
        driver = Driver()
        driver.load(None)
        mechanics = MechanicsConfig(pit_window_start_lap=1, pit_window_end_lap=1, tyre_wear_per_m=0.0006)
        config = RaceConfig(track="spielberg", laps=2, camera="cpu", mechanics=mechanics)

        def pit_at_once(observation):
            action = driver.drive(observation)
            return Action(action.steering_rad, action.target_speed_mps, pit_request=True, pit_compound="hard")

        result = run_race(pit_at_once, config, starting_tyre=lambda info: "medium").summary
        self.assertEqual(result["status"], "classified", result)
        self.assertEqual(result["compounds_used"], ["medium", "hard"])
        self.assertEqual(len(result["pit_stops"]), 1)
        self.assertGreater(result["lap_times_s"][0], 0)

        def never_pit(observation):
            action = driver.drive(observation)
            return Action(action.steering_rad, action.target_speed_mps)

        late = run_race(never_pit, RaceConfig(track="spielberg", laps=1, camera="cpu", mechanics=mechanics)).summary
        self.assertEqual((late["status"], late["reason"]), ("disqualified", "no_stop"))

    def test_barrier_hits_add_damage_and_full_damage_retires(self):
        config = RaceConfig(track="zandvoort", laps=1, camera="cpu", max_duration_s=60.0)
        result = run_race(lambda observation: Action(0.4, 4.0), config).summary
        self.assertGreater(result["barrier_hits"], 1)
        self.assertEqual((result["status"], result["reason"]), ("dnf", "damage"))
        self.assertEqual(result["damage_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
