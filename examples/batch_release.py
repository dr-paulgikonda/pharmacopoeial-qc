"""
A batch release decision worked through the compendial tests in the order a QC
laboratory performs them, plus the capability analysis that says whether the
process will keep passing.

    python examples/batch_release.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import pharmacopoeia as p

rng = np.random.default_rng(23)
Q = 80.0


def main() -> None:
    print("BATCH RELEASE - chloroquine phosphate tablets 250 mg, lot 24-117\n")

    # 1. Assay --------------------------------------------------------------
    assay = p.assay_result(rng.normal(99.4, 0.6, 3))
    print(assay, "\n")

    # 2. Uniformity of dosage units ------------------------------------------
    units = rng.normal(99.8, 2.6, 10)
    av = p.acceptance_value(units)
    print(av, "\n")
    if av.outcome == "continue":
        units30 = np.concatenate([units, rng.normal(99.8, 2.6, 20)])
        print(p.acceptance_value(units30, n_stage=30), "\n")

    # 3. Dissolution, staged --------------------------------------------------
    s1 = rng.normal(84.0, 3.5, 6)
    s2 = rng.normal(84.0, 3.5, 6)
    s3 = rng.normal(84.0, 3.5, 12)
    for d in p.run_dissolution(s1, s2, s3, Q=Q):
        print(d, "\n")

    # 4. Profile comparison against the reference product ---------------------
    print("DISSOLUTION PROFILE vs REFERENCE PRODUCT")
    times = [10, 20, 30, 45]
    reference = np.array([28.0, 58.0, 76.0, 88.0])
    test = np.array([24.0, 52.0, 72.0, 86.0])
    ok, problems = p.f2_is_applicable(reference, test,
                                      rsd_early=14.0, rsd_late=7.0)
    print(f"  {'min':>5} {'reference':>10} {'test':>8}")
    for t, r, s in zip(times, reference, test):
        print(f"  {t:5d} {r:10.1f} {s:8.1f}")
    print(f"\n  f1 (difference) {p.f1_difference(reference, test):6.2f}"
          f"   similar if < 15")
    print(f"  f2 (similarity) {p.f2_similarity(reference, test):6.2f}"
          f"   similar if 50-100")
    if ok:
        print("  f2 conditions met; the comparison is valid")
    else:
        for msg in problems:
            print(f"  f2 NOT applicable: {msg}")

    # 5. Trend across the last 30 batches -------------------------------------
    print("\nPROCESS CAPABILITY, last 30 batches (assay, % of label)")
    history = rng.normal(99.1, 1.9, 30)
    cap = p.process_capability(history, low=95.0, high=105.0)
    for k, v in cap.items():
        print(f"  {k:<32s} {v:12.4f}")
    lo, hi = p.tolerance_interval(history)
    print(f"  99/95 tolerance interval        {lo:7.2f} to {hi:.2f}")
    print(f"  specification                     95.00 to 105.00")

    if cap["Cpk"] < 1.0:
        print("\n  Cpk below 1.0: every batch has passed, but the spread "
              "predicts\n  out-of-specification material at a measurable rate. "
              "This is a\n  process problem, not a testing problem.")
    if lo < 95.0 or hi > 105.0:
        print("  The tolerance interval breaches the specification: individual "
              "units\n  are expected outside limits even though batch means are "
              "comfortable.")


if __name__ == "__main__":
    main()
