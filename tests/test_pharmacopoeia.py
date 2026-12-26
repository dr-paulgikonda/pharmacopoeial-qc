"""Checked against hand-worked compendial examples."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import pharmacopoeia as p


def test_acceptance_value_hand_calculation():
    # mean inside 98.5-101.5, so M = mean and AV = k*s = 2.4 * s
    vals = [99.0, 101.0, 100.0, 100.0, 99.0, 101.0, 100.0, 100.0, 99.0, 101.0]
    d = p.acceptance_value(vals)
    s = np.std(vals, ddof=1)
    assert abs(d.values["acceptance value"] - 2.4 * s) < 1e-9
    assert d.passes


def test_being_off_target_enters_the_acceptance_value_directly():
    # Very uniform, but centred at 93%: M is pinned at 98.5 and the
    # 5.5-point offset enters the acceptance value directly.
    vals = [93.0] * 10
    d = p.acceptance_value(vals)
    assert abs(d.values["M (reference value)"] - 98.5) < 1e-9
    assert abs(d.values["acceptance value"] - 5.5) < 1e-9
    assert d.passes          # 5.5 <= 15, so it still passes <905>
    # The same 6-point offset with real spread on top of it does not pass:
    # AV = 6.0 + 2.4 * 6.35 = 21.2, well past L1.
    vals2 = [93.0, 86.0, 100.0, 88.0, 97.0, 84.0, 101.0, 87.0, 99.0, 90.0]
    d2 = p.acceptance_value(vals2)
    assert d2.values["acceptance value"] > 15.0
    assert not d2.passes


def test_a_single_unit_outside_75_125_is_an_automatic_failure():
    vals = [100.0] * 9 + [70.0]
    d = p.acceptance_value(vals)
    assert d.outcome == "fail"
    assert "75-125%" in d.note


def test_dissolution_s1_passes_only_when_every_unit_clears_q_plus_5():
    q = 80.0
    assert p.dissolution([86, 87, 88, 89, 90, 91], q, stage=1).passes
    assert p.dissolution([86, 87, 88, 89, 90, 84], q, stage=1).outcome == "continue"


def test_dissolution_s2_tolerates_a_dip_above_q_minus_15():
    q = 80.0
    units = [84, 86, 82, 88, 83, 85, 79, 81, 87, 84, 83, 86]
    d = p.dissolution(units, q, stage=2)
    assert d.passes
    assert np.mean(units) >= q


def test_dissolution_s3_fails_on_a_unit_below_q_minus_25():
    q = 80.0
    units = [85] * 23 + [50]            # mean still above Q
    d = p.dissolution(units, q, stage=3)
    assert np.mean(units) >= q
    assert d.outcome == "fail"
    assert d.values["units below Q-25%"] == 1


def test_staged_run_stops_at_the_first_resolved_stage():
    out = p.run_dissolution([86, 87, 88, 89, 90, 91], Q=80.0)
    assert len(out) == 1 and out[0].passes


def test_f2_of_identical_profiles_is_one_hundred():
    prof = [20.0, 45.0, 70.0, 85.0]
    assert abs(p.f2_similarity(prof, prof) - 100.0) < 1e-9
    assert abs(p.f1_difference(prof, prof)) < 1e-9


def test_f2_falls_below_fifty_for_clearly_different_profiles():
    ref = [25.0, 55.0, 80.0, 92.0]
    slow = [10.0, 25.0, 45.0, 62.0]
    assert p.f2_similarity(ref, slow) < 50.0
    assert p.f1_difference(ref, slow) > 15.0


def test_f2_applicability_rejects_too_many_points_above_85():
    ref = [30.0, 60.0, 88.0, 95.0, 99.0]
    test = [32.0, 62.0, 89.0, 96.0, 99.0]
    ok, problems = p.f2_is_applicable(ref, test, rsd_early=12.0, rsd_late=6.0)
    assert not ok
    assert any("85%" in msg for msg in problems)


def test_f2_applicability_rejects_excessive_variability():
    ref = [30.0, 60.0, 88.0]
    test = [32.0, 62.0, 89.0]
    ok, problems = p.f2_is_applicable(ref, test, rsd_early=25.0, rsd_late=6.0)
    assert not ok


def test_capability_detects_a_process_that_passes_but_should_not():
    # Every batch inside 95-105, yet the spread predicts failures.
    rng = np.random.default_rng(0)
    vals = rng.normal(100.0, 2.4, 40)
    cap = p.process_capability(vals, low=95.0, high=105.0)
    assert cap["Cpk"] < 1.0
    assert cap["predicted ppm"] > 1000


def test_tolerance_interval_is_wider_than_the_confidence_interval():
    rng = np.random.default_rng(1)
    vals = rng.normal(100.0, 1.5, 20)
    lo, hi = p.tolerance_interval(vals)
    assert hi - lo > 4 * np.std(vals, ddof=1)


def test_weight_variation_allows_two_outliers_but_not_a_gross_one():
    target = 250.0
    ok = [250.0] * 18 + [262.0, 238.0]          # two just beyond 5%
    assert p.weight_variation(ok, target).passes
    bad = [250.0] * 19 + [280.0]                # one beyond 10%
    assert not p.weight_variation(bad, target).passes


def test_assay_out_of_specification_triggers_an_oos_note():
    d = p.assay_result([93.1, 93.4, 92.8])
    assert not d.passes
    assert "OOS" in d.note


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("pass:", fn.__name__)
