# Transferable Coefficients: Data Center Employment (per-MW / per-sq ft)

> **Status: secondary cross-check material, not the production source of truth.**
> [`../datacenter_employment/config/assumptions.yml`](../datacenter_employment/config/assumptions.yml)
> is now the authoritative parameter set for this pipeline — it is calibrated against three
> official state audits (Minnesota LBO, Virginia JLARC, Georgia DOAA) with line-number-pinned
> citations into [`../sources/txt/`](../sources/txt/), one tier above the industry-analyst/company
> sources this folder draws on. The production lifecycle construction coefficient is now the
> 0.962 / 1.374 / 1.786 job-years/MW-IT series specified in `SI-USA-CAN-DC.tex`; the Hamm Institute
> peak-worker data in this folder support its 0.70 / 1.00 / 1.30 audit inputs but are not multiplied
> again by the runtime model. Use this
> folder to spot-check `assumptions.yml` values against a wider literature base, or as a fallback
> when a parameter isn't covered there — not to override it.

Built from the raw sources in [`../sources/`](../sources/) (see `source_registry.md`'s
"Tier 4 — supplementary literature corpus" section), per the methodology formerly documented in
`../doc/Data Center Employment.md` (removed; superseded by
[`../Employment-deep-research-report.md`](../Employment-deep-research-report.md) and
[`../NE-SI-methodology.md`](../NE-SI-methodology.md)). Two files:

- `transferable_coefficients.csv` — the generalized estimator inputs (size-bucket
  workforce intensities, capex splits, multipliers, duration/ramp assumptions).
- `project_level_tuples.csv` — individual project disclosures used to derive/validate
  the generalized coefficients, with a `notes` column flagging peak-vs-cumulative and
  blended-jobs caveats.

## Recommended defaults (use these unless a region-specific tuple says otherwise)

**Construction (workers per MW, peak headcount basis):**

| Facility scale | Low | Mid | High |
|---|---|---|---|
| Hyperscale (>=100 MW) | 0.70 | 1.00 | 1.30 |
| Large (50-100 MW) | 0.80 | 1.15 | 1.50 |
| Medium (20-50 MW) | 1.00 | 1.30 | 1.70 |
| Small (5-15 MW) | 1.30 | 1.70 | 2.00 |

**Operations (FTE per MW, steady-state basis):**

| Facility scale | Low | Mid | High |
|---|---|---|---|
| Hyperscale (>=100 MW) | 0.18 | 0.24 | 0.32 |
| Large (50-100 MW) | 0.20 | 0.23 | 0.26 |
| Medium (20-50 MW) | 0.22 | 0.28 | 0.33 |
| Small (5-15 MW) | 0.25 | 0.30 | 0.35 |

Source: Hamm Institute / USC Zage (Ryu & Hiatt, Nov 2025), Appendix A2. The "Large"
operations mid/high values are linearly interpolated between Medium and Hyperscale
since the source PDF table did not render a clean mid value for that row after
text extraction — treat as approximate.

**Conversion rules (also from Hamm):**
- Construction duration `D` = 2 years.
- Average-to-peak ratio `alpha` = 0.6 (annual construction workforce ~= alpha x Wc x MW).
- Default total-employment multiplier = 2.0 (one off-site job per direct job). Defensible
  single-project range is 2.0-3.5; reserve PwC's 5.5-6.5 national multipliers for
  national-level framing only (flagged as advocacy-commissioned, ~3x overstatement risk
  per Brookings 2025).

**Per-square-foot anchors (operations phase):**
- ~1 job / 5,000 sq ft — large hyperscale (JLARC Virginia: "typical 250,000 sq ft
  facility ~50 FTE, about half contractors").
- ~1 job / 1,600 sq ft — smaller/enterprise facilities (Sage Policy Group, Maryland).

**Capex split (share that is in-state-retainable construction vs. imported equipment):**
- 20% construction / 68% equipment / 6% land / 6% other (JLARC Virginia).
- 32% construction / 68% equipment (Mangum Economics, Nebraska).
- Alternative: 8.5-9.1 total jobs per $1M of construction output (Georgia DOAA/Carl
  Vinson audit) — apply only to the construction-output share of capex, not total capex.

## How to read `project_level_tuples.csv`

These are point estimates from individual disclosed projects, not generalizable
coefficients on their own — several (Vantage NV1, Vantage Lighthouse, Stargate
Abilene) report construction headcounts that are almost certainly cumulative
job-counts over the build, not peak on-site workforce, which inflates the naive
`construction_jobs_per_mw` figure well above the Hamm size-bucket range. Use the
`notes` column before pulling any single row into a model as a calibration target;
prefer the size-bucket table above for forward projections and use these tuples only
for spot-checking or regional adjustment.

## Validation / caveats carried over from the source doc
- Brookings (2025, synthetic control, ~770 facilities): first data center in a county
  raises total private employment +4-5% over 5-6 years; naive treated-vs-control
  comparisons (as some industry studies do) overstate impact ~3x.
- Hicks (Ball State, 2025): causal net job flow from a single facility is close to
  zero; cites Thompson (2019) IMPLAN single-DC estimate of 154 construction + 37
  operations persons/year as a conservative floor.
- Do not sum construction and operations jobs into one "jobs created" figure -- keep
  the two phases separate at every step (most common error in promotional sources).
- Exclude induced power-generation jobs (modeled separately via JEDI in this repo).
