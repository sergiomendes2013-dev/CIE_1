# Annual production-profile robustness extension

This extension uses public USDA **monthly national ice-cream production** to
construct the expected seasonal shape of simulated daily requests. It does not
contain a plant's customer-order series, observed daily sales or policy trials
at an industrial plant. Daily requests and all operating outcomes are generated.

## Source and transformation

USDA NASS, *Dairy Products*, released 2 July 2026 (ISSN 1949-0399):
https://esmis.nal.usda.gov/publication/dairy-products/2026-07-02

The unchanged text release, extraction script and 34-row extract are in `data/`.
The units in that extract are **thousands of gallons of production**. Regular
hard and lowfat total ice cream each have 12 observations in 2025 and five in
2026. Only the 24 observations from 2025 determine the experimental profiles.
The five 2026 months are retained for provenance and are not a holdout test.
The release vintage is fixed; later USDA revisions can differ.

For each category, divide monthly volume by that month's calendar-day count,
then divide by annual volume/365. The resulting dimensionless factors multiply
the abstract products' annual means of 40 and 25 liters/day. These are chosen
simulation scales, not observed plant volumes or a conversion of national
production into this plant's demand. The two categories are profile proxies.

The within-month expected rate is constant, with independent mean-one lognormal
innovations at CV 0.2 or 0.5. These CVs are retained design choices. No daily
variability or customer demand is inferred from monthly production. The flat
control uses the same annual expected product means and innovation arrays.
Neither annual profile has an additional weekday factor or the main stress
test's 84-day wave and day-42 drop. Monthly boundaries can introduce artificial
changes in expected rates; this experiment does not test interpolation rules.

## Frozen design

`protocol.json` and `source_lock.json` were fixed before evaluation outcomes.
There are 64 conditions, 128 paired simulated annual shock paths per condition,
two profiles and four observer-frequency policies, totaling **65,536 policy
runs**. All conditions are retained. Coverage and the trained observer gains
transfer unchanged from the original experiment, without service recalibration.
This is a follow-up analysis, not a prospective preregistration.

Evaluation runs from 1 January through 31 December 2025, after 28 initialization
days and 28 additional demand-prehistory days. Initialization repeats the 2025
November-December monthly factors; it does not use observed 2024 data. Seeds
980000-980127, master seed 20261227, are separate from original evaluations.
The replication is a simulated shock path conditional on a fixed production
curve, not an independently observed plant or year.

All variants share exogenous innovations, supply delays, failures and sensor
normals; each daily-weekly pair receives identical demand and coverage. The
controller sees only past requests and received inventory packets. The
five within-profile contrasts give 640 comparisons, and paired differences in
frequency effects between profiles give 128 additional comparisons. Each of the
eight endpoints uses its own Bonferroni family of 768 intervals. Families from
earlier experiments remain separate. The practical raw-loss margin is 0.5
percentage point, and service comparability is a diagnostic accompanying all
frequency contrasts. It does not filter the denominator.

## Reproduction

Extract this extension into the root that contains `inventory_assimilation/`.
Install the complete package's `requirements.txt`. From that root:

```bash
python usda_extension/data/extract_usda_production.py
python usda_extension/tests.py
python usda_extension/analyze.py
```

The extraction reproduces the supplied production CSV. To regenerate all
policy runs, use a fresh working copy, remove only
`usda_extension/results/runs.csv`, then run:

```bash
python usda_extension/run.py --workers 8
python usda_extension/analyze.py
```

The runner refuses to overwrite existing replication data and verifies its
source lock. Sources and protocol must remain byte-identical for this check.
Tests cover annual expected totals, pairing across profiles, gain-one parity
and future-event noninterference. Every simulated factory step checks material
conservation. `status.json` records the completed run count and data checksum.

`results/` supplies all replication outcomes, 640 within-profile contrasts,
128 between-profile interactions, 512 policy means and a summary. The original
factory runs and results remain unchanged. This extension raises the combined
new factory-policy accounting from 260,096 to 325,632; those runs are not
mutually independent field observations. Annual classification counts are
not pooled with the original 56-day results. The original economic table's
48 extra updates belongs to its 56-day horizon and does not apply here.

The underlying government source is separately attributed. This package does
not assert a new license over it, industrial validation or an archival DOI.
