# pharmacopoeial-qc

USP ⟨905⟩ uniformity of dosage units, USP ⟨711⟩ dissolution, and the f1/f2
profile comparison — implemented as staged tests that return a decision, not a
statistic.

A dissolution result is not a mean. It is a decision at S1, S2 or S3, and each
stage has its own criterion. Code that averages six vessels and compares the
answer to Q has not performed the test.

## Install

```
git clone https://github.com/dr-paulgikonda/pharmacopoeial-qc
cd pharmacopoeial-qc
pip install numpy scipy
```

## Use

```python
import pharmacopoeia as p

print(p.acceptance_value(ten_units))            # USP <905>
for d in p.run_dissolution(s1, s2, s3, Q=80):   # USP <711>, staged
    print(d)
p.f2_similarity(reference_profile, test_profile)
p.process_capability(batch_history, low=95, high=105)
```

Run the worked example:

```
python examples/batch_release.py
```

It takes one lot through assay, content uniformity, staged dissolution and
profile comparison, then looks at the last thirty batches — where every batch
has passed and the **Cpk is 0.67**, predicting roughly 23 000 ppm out of
specification. That is a process problem that no amount of further testing
will fix.

## USP ⟨905⟩ acceptance value

```
AV = |M − X̄| + k·s
```

M is a reference value, not the target. Inside the 98.5–101.5% band it equals
the sample mean, so the first term vanishes and the AV is driven entirely by
spread. Outside the band, the distance from the nearest band edge is added.

This is why a beautifully uniform batch can still fail: **being off-target
costs as much as being variable.** `test_being_off_target_enters_the_acceptance_value_directly`
shows both halves — ten units all at exactly 93.0% give an AV of 5.5 and pass,
while the same 6-point offset with real spread on top gives 21.2 and does not.

Any single unit outside 75–125% of label claim is an automatic failure
regardless of the AV.

## USP ⟨711⟩ staged dissolution

| Stage | Units | Criterion |
|---|---|---|
| S1 | 6 | every unit ≥ Q + 5% |
| S2 | 12 | mean of 12 ≥ Q **and** no unit < Q − 15% |
| S3 | 24 | mean of 24 ≥ Q, at most 2 units < Q − 15%, none < Q − 25% |

`run_dissolution` walks the stages and stops at the first that resolves.
Pooled units are carried forward, as the monograph requires — S2 is 12 units
including the original 6, not 12 fresh ones.

## f1 and f2, with the conditions attached

```python
p.f1_difference(reference, test)    # < 15 means close
p.f2_similarity(reference, test)    # 50-100 means similar
p.f2_is_applicable(reference, test, rsd_early=14.0, rsd_late=7.0)
```

f2 is quoted constantly and its conditions are ignored almost as often.
`f2_is_applicable` checks them: at least three time points, matched time
points, **only one point beyond 85% dissolved**, %RSD ≤ 20% at the first point
and ≤ 10% later. An f2 computed across four points that are all above 85% is
arithmetic, not evidence of similarity — the profiles have both finished, so of
course they agree.

## Capability and tolerance intervals

```python
p.process_capability(values, low=95, high=105)   # Cp, Cpk, predicted ppm
p.tolerance_interval(values, coverage=0.99, confidence=0.95)
```

The tolerance interval, not the confidence interval on the mean, is what
belongs next to a specification limit. The specification applies to units; a
confidence interval on the mean narrows with n and will eventually sit
comfortably inside limits that individual tablets are breaching.

## Tests

```
python tests/test_pharmacopoeia.py
```

Fifteen tests against hand-worked cases: AV computed by hand, a lot that
passes S1 outright, a lot that fails S3 on one low unit while its mean clears
Q, identical profiles giving f2 = 100, and a process whose Cpk exposes it while
every individual batch passes.

## Scope

Acceptance arithmetic and the decisions built on it. Sampling plans, OOS
investigation procedure, stability protocols and the quality system around all
of it are governed by your site's SOPs and your regulatory filing. **Confirm
every criterion against the current compendium before using any of this for a
release decision** — monographs and general chapters are revised, and the
numbers here are the general-chapter defaults, not your product's
specification.

## Licence

MIT.
