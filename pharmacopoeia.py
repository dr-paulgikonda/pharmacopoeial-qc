"""
pharmacopoeia.py - the compendial acceptance tests, implemented as the
pharmacopoeia writes them: staged, with the decision returned rather than a
bare statistic.

USP <905> uniformity of dosage units, USP <711> dissolution, and the f1/f2
similarity factors from the FDA dissolution guidance.

The staged tests are the point. A dissolution result is not a mean, it is a
decision at stage S1, S2 or S3, and each stage has its own criterion. Code that
averages six vessels and compares to Q has not performed the test.

Paul Gikonda
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------

@dataclass
class Decision:
    """The outcome of a compendial test: pass, fail, or continue to the next
    stage, with the numbers that produced it."""

    test: str
    stage: str
    outcome: str                                  # "pass", "fail", "continue"
    values: dict[str, float] = field(default_factory=dict)
    criterion: str = ""
    note: str = ""

    @property
    def passes(self) -> bool:
        return self.outcome == "pass"

    def report(self) -> str:
        lines = [f"{self.test} - {self.stage}: {self.outcome.upper()}"]
        if self.criterion:
            lines.append(f"  criterion: {self.criterion}")
        for k, v in self.values.items():
            lines.append(f"  {k:<28s} {v:10.3f}")
        if self.note:
            lines.append(f"  {self.note}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.report()


# ----------------------------------------------------------------------------
# USP <905> Uniformity of dosage units
# ----------------------------------------------------------------------------

# Acceptability constant: 2.4 for n = 10, 2.0 for n = 30.
K_CONSTANT = {10: 2.4, 30: 2.0}


def acceptance_value(values, target: float = 100.0,
                     n_stage: int | None = None) -> Decision:
    """USP <905> acceptance value for content uniformity.

    AV = |M - X| + k*s

    M is a reference value that depends on where the sample mean sits relative
    to the 98.5-101.5% band. Inside the band, M equals the mean and the first
    term vanishes, so the AV is driven entirely by spread. Outside it, the
    distance from the nearest band edge is added. This is why a batch with
    excellent uniformity can still fail: the AV punishes being off-target as
    well as being variable.

    L1 = 15.0 at stage 1 (n = 10); the test continues to 30 units if exceeded.
    """
    x = np.asarray(values, float)
    n = len(x)
    if n_stage is None:
        n_stage = 10 if n <= 10 else 30
    k = K_CONSTANT.get(n_stage, 2.4 if n <= 10 else 2.0)

    mean = float(x.mean())
    s = float(x.std(ddof=1))

    # Reference value M, for T = 100% of label claim.
    if 98.5 <= mean <= 101.5:
        M = mean
    elif mean < 98.5:
        M = 98.5
    else:
        M = 101.5

    av = abs(M - mean) + k * s
    l1 = 15.0

    stage = "stage 1 (n=10)" if n_stage == 10 else "stage 2 (n=30)"
    outcome = "pass" if av <= l1 else ("continue" if n_stage == 10 else "fail")

    d = Decision("Uniformity of dosage units (USP <905>)", stage, outcome)
    d.values = {"n": float(n), "mean % of label": mean, "SD": s,
                "%RSD": 100.0 * s / mean if mean else float("inf"),
                "M (reference value)": M, "k": k, "acceptance value": av,
                "L1 limit": l1,
                "min individual": float(x.min()),
                "max individual": float(x.max())}
    d.criterion = f"AV <= {l1}; no unit outside 75-125% of label claim"
    if np.any(x < 75.0) or np.any(x > 125.0):
        d.outcome = "fail"
        d.note = "a unit lies outside 75-125% of label claim: an automatic failure"
    elif outcome == "continue":
        d.note = ("AV exceeds L1 at stage 1; test 20 further units and apply "
                  "the stage 2 criteria")
    return d


def weight_variation(weights, target: float, limit_pct: float = 5.0,
                     outliers_allowed: int = 2,
                     absolute_pct: float = 10.0) -> Decision:
    """BP/EP uniformity of mass: at most two units beyond the percentage
    limit, none beyond twice it."""
    w = np.asarray(weights, float)
    dev = 100.0 * (w - target) / target
    beyond = int(np.sum(np.abs(dev) > limit_pct))
    far = int(np.sum(np.abs(dev) > absolute_pct))

    outcome = "pass" if (beyond <= outliers_allowed and far == 0) else "fail"
    d = Decision("Uniformity of mass", "single stage", outcome)
    d.values = {"n": float(len(w)), "mean mass": float(w.mean()),
                "%RSD": float(100.0 * w.std(ddof=1) / w.mean()),
                "max |deviation| %": float(np.abs(dev).max()),
                f"units beyond {limit_pct}%": float(beyond),
                f"units beyond {absolute_pct}%": float(far)}
    d.criterion = (f"at most {outliers_allowed} units beyond {limit_pct}%, "
                   f"none beyond {absolute_pct}%")
    return d


# ----------------------------------------------------------------------------
# USP <711> Dissolution
# ----------------------------------------------------------------------------

def dissolution(results, Q: float, stage: int = 1) -> Decision:
    """USP <711> acceptance table 2 for immediate-release dosage forms.

        S1 (6 units)  : every unit >= Q + 5%
        S2 (12 units) : mean of 12 >= Q, and no unit < Q - 15%
        S3 (24 units) : mean of 24 >= Q, at most 2 units < Q - 15%,
                        and no unit < Q - 25%

    `results` is the pooled set of units tested so far: 6 at S1, 12 at S2,
    24 at S3.
    """
    x = np.asarray(results, float)
    n = len(x)

    if stage == 1:
        ok = bool(np.all(x >= Q + 5.0))
        d = Decision("Dissolution (USP <711>)", "S1 (6 units)",
                     "pass" if ok else "continue")
        d.criterion = f"each unit >= Q+5% = {Q + 5.0:.1f}%"
        d.values = {"n": float(n), "mean": float(x.mean()),
                    "min": float(x.min()), "max": float(x.max()),
                    "units below Q+5%": float(np.sum(x < Q + 5.0))}
        if not ok:
            d.note = "test 6 further units and apply the S2 criteria"
        return d

    if stage == 2:
        mean_ok = float(x.mean()) >= Q
        none_low = bool(np.all(x >= Q - 15.0))
        ok = mean_ok and none_low
        d = Decision("Dissolution (USP <711>)", "S2 (12 units)",
                     "pass" if ok else "continue")
        d.criterion = (f"mean of 12 >= Q = {Q:.1f}% and no unit < Q-15% = "
                       f"{Q - 15.0:.1f}%")
        d.values = {"n": float(n), "mean": float(x.mean()),
                    "min": float(x.min()),
                    "units below Q-15%": float(np.sum(x < Q - 15.0))}
        if not ok:
            d.note = ("test 12 further units and apply the S3 criteria"
                      if not none_low or not mean_ok else "")
        return d

    mean_ok = float(x.mean()) >= Q
    below_15 = int(np.sum(x < Q - 15.0))
    below_25 = int(np.sum(x < Q - 25.0))
    ok = mean_ok and below_15 <= 2 and below_25 == 0
    d = Decision("Dissolution (USP <711>)", "S3 (24 units)",
                 "pass" if ok else "fail")
    d.criterion = (f"mean of 24 >= Q = {Q:.1f}%, at most 2 units < "
                   f"{Q - 15.0:.1f}%, none < {Q - 25.0:.1f}%")
    d.values = {"n": float(n), "mean": float(x.mean()), "min": float(x.min()),
                "units below Q-15%": float(below_15),
                "units below Q-25%": float(below_25)}
    return d


def run_dissolution(stage1, stage2=None, stage3=None, Q: float = 80.0
                    ) -> list[Decision]:
    """Walk the staged test, stopping as soon as a stage passes or fails."""
    out = [dissolution(stage1, Q, stage=1)]
    if out[-1].outcome != "continue":
        return out
    if stage2 is None:
        return out
    out.append(dissolution(list(stage1) + list(stage2), Q, stage=2))
    if out[-1].outcome != "continue":
        return out
    if stage3 is None:
        return out
    out.append(dissolution(list(stage1) + list(stage2) + list(stage3), Q,
                           stage=3))
    return out


# ----------------------------------------------------------------------------
# Dissolution profile comparison
# ----------------------------------------------------------------------------

def f1_difference(reference, test) -> float:
    """f1 = 100 * sum|R - T| / sum R. Below 15 means the profiles are close."""
    r = np.asarray(reference, float)
    t = np.asarray(test, float)
    return float(100.0 * np.sum(np.abs(r - t)) / np.sum(r))


def f2_similarity(reference, test) -> float:
    """f2 = 50 log10( 100 / sqrt(1 + mean((R-T)^2)) ). 50 to 100 is similar."""
    r = np.asarray(reference, float)
    t = np.asarray(test, float)
    mean_sq = float(np.mean((r - t) ** 2))
    return float(50.0 * np.log10(100.0 / np.sqrt(1.0 + mean_sq)))


def f2_is_applicable(reference, test, rsd_early: float, rsd_late: float
                     ) -> tuple[bool, list[str]]:
    """The conditions the FDA guidance attaches to f2, which are usually
    ignored and which decide whether the number means anything.

    - at least three time points, excluding zero
    - the same time points for both profiles, 12 units each
    - only one point beyond 85% dissolved may be used
    - %RSD at the first point <= 20%, at later points <= 10%
    """
    r = np.asarray(reference, float)
    t = np.asarray(test, float)
    problems = []
    if len(r) != len(t):
        problems.append("profiles have different numbers of time points")
    if len(r) < 3:
        problems.append("fewer than three time points")
    if int(np.sum(r > 85.0)) > 1 or int(np.sum(t > 85.0)) > 1:
        problems.append("more than one point beyond 85% dissolved; drop the "
                        "extra points before computing f2")
    if rsd_early > 20.0:
        problems.append(f"%RSD at the earliest point is {rsd_early:.1f}%, "
                        "above the 20% limit")
    if rsd_late > 10.0:
        problems.append(f"%RSD at later points is {rsd_late:.1f}%, above the "
                        "10% limit")
    if np.mean(np.abs(r - t)) < 1e-9:
        problems.append("profiles are identical; f2 is undefined in practice "
                        "and will return 100")
    return (len(problems) == 0, problems)


# ----------------------------------------------------------------------------
# Assay and trending
# ----------------------------------------------------------------------------

def assay_result(replicates, low: float = 95.0, high: float = 105.0,
                 max_rsd: float = 2.0) -> Decision:
    """Assay against a label-claim specification, with the replicate spread."""
    x = np.asarray(replicates, float)
    mean = float(x.mean())
    rsd = float(100.0 * x.std(ddof=1) / mean)
    ok = low <= mean <= high and rsd <= max_rsd
    d = Decision("Assay", "single stage", "pass" if ok else "fail")
    d.values = {"n": float(len(x)), "mean % of label": mean, "%RSD": rsd,
                "min": float(x.min()), "max": float(x.max())}
    d.criterion = f"{low}-{high}% of label claim, replicate %RSD <= {max_rsd}%"
    if not (low <= mean <= high):
        d.note = ("out of specification: initiate an OOS investigation before "
                  "any retest")
    return d


def process_capability(values, low: float, high: float) -> dict[str, float]:
    """Cp and Cpk against the specification limits.

    Cpk below 1.0 means the process is producing out-of-specification material
    at a measurable rate even when every batch tested has passed.
    """
    x = np.asarray(values, float)
    mu = float(x.mean())
    s = float(x.std(ddof=1))
    cp = (high - low) / (6.0 * s)
    cpk = min(high - mu, mu - low) / (3.0 * s)
    z_low = (mu - low) / s
    z_high = (high - mu) / s
    out_rate = float(stats.norm.cdf(-z_low) + stats.norm.cdf(-z_high))
    return {"mean": mu, "SD": s, "Cp": cp, "Cpk": cpk,
            "predicted out-of-spec fraction": out_rate,
            "predicted ppm": out_rate * 1e6}


def tolerance_interval(values, coverage: float = 0.99,
                       confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided normal tolerance interval.

    Covers `coverage` of the population with `confidence`. This, not the
    confidence interval on the mean, is what should be compared with a
    specification limit: the specification applies to units, not to averages.
    """
    x = np.asarray(values, float)
    n = len(x)
    mu, s = float(x.mean()), float(x.std(ddof=1))
    z = stats.norm.ppf(0.5 + coverage / 2.0)
    chi = stats.chi2.ppf(1.0 - confidence, n - 1)
    k = z * np.sqrt((n - 1) * (1.0 + 1.0 / n) / chi)
    return (mu - k * s, mu + k * s)
