import unittest

from ev_range import estimate_range_km


class RangeModelTests(unittest.TestCase):
    def test_applies_reserve_before_dividing_by_consumption(self):
        self.assertEqual(
            estimate_range_km(
                usable_battery_kwh=4,
                consumption_wh_per_km=200,
                reserve_pct=10,
            ),
            18.0,
        )

    def test_zero_reserve_uses_full_battery_energy(self):
        self.assertEqual(
            estimate_range_km(
                usable_battery_kwh=4,
                consumption_wh_per_km=200,
                reserve_pct=0,
            ),
            20.0,
        )

    def test_rejects_non_finite_result_from_finite_inputs(self):
        with self.assertRaisesRegex(ValueError, "outside the supported numeric range"):
            estimate_range_km(
                usable_battery_kwh=1e308,
                consumption_wh_per_km=1,
                reserve_pct=0,
            )


if __name__ == "__main__":
    unittest.main()
