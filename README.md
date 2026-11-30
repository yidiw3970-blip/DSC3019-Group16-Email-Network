# DSC3019 Group 16 — Organizational Email Network Analysis

**Do Organizational Boundaries Shape Communication?**  
*A Network Analysis of Departmental Structure in Institutional Email*

This repository contains the code, public SNAP data, verification scripts, stored outputs and figure-generation scripts for our DSC3019 network analysis project. It supports two research questions:

- **RQ1 — Department mixing:** How do department labels align with directed email ties? We quantify categorical assortativity and compare it with 1,000 permutations of department labels.
- **RQ2 — Reciprocity:** Are directed links more often mutual within departments than across departments? We calculate edge-based reciprocity and summarize uncertainty using 10,000 exploratory linked-dyad resamples.

## Team and contributions

Group 16 project members: **Wang Yidi**, **Wang Yiming**, and **Wang Zhaoyuan**.

- **RQ1 — Departmental assortativity and label-permutation analysis:** **Wang Zhaoyuan (WZY)**.
- **RQ2 — Within- versus cross-department reciprocity analysis:** **Wang Yiming (WYM)**.
- **All other project components — Research framing, introduction, motivation, data preprocessing, network construction, employee-level network visualization, integrated discussion, limitations, conclusion, and final report assembly:** **Wang Yidi (WYD)**.

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for the contribution credits. These credits record the team's agreed division of responsibilities and do not alter the jointly authored final report.

## Results at a glance

| Quantity | Result |
|---|---:|
| Employees | 1,005 |
| Departments | 42 |
| Directed links after removing self-loops | 24,929 |
| Within-department links | 8,645 (34.68%) |
| Cross-department links | 16,284 (65.32%) |
| Directed categorical department assortativity | 0.314073 |
| RQ1 permutation p-value (1,000 label shuffles) | 0.000999 |
| Within-department edge-based reciprocity | 75.23% |
| Cross-department edge-based reciprocity | 68.94% |
| Reciprocity difference | +6.30 percentage points |

The permutation p-value pertains to the **specified random-label null**, not a causal claim. The dyad-resampling percentile ranges for RQ2 are **exploratory**, not independent-sample confidence intervals or a separate test of statistical significance.

## Getting started

Use Python **3.10+** in a terminal at the project root:

```bash
python -m pip install -r requirements.txt
python analysis/rq1/reproduce_rq1.py
python analysis/rq2/rq2_reciprocity.py
python analysis/rq2/verify_rq2.py
python analysis/rq2/generate_figure_c1.py
python analysis/network/plot_employee_network.py
```

**Reproduction order:** run RQ1 first to rebuild the cleaned data. RQ2 uses these same processed CSVs; it writes its counts and 10,000 resampling draws under `results/rq2/`. The verifier independently checks counts/rates against the inputs and saved outputs. Figure scripts render published measures without recalculating them.

The scripts have a fixed seed **3019** for the permutations, resampling and graph layout. Reproducing the visual layout exactly can depend on the versions of NetworkX and Matplotlib; numerical graph statistics should be checked separately from appearance.

### Expected artifacts

- **RQ1:** `results/rq1/verified_statistics.json`, `permutation_values.csv`, `figures/rq1/assortativity_comparison.svg`, `tie_composition.svg`, `department_network.svg`.
- **RQ2:** `results/rq2/rq2_reciprocity.json`, `rq2_bootstrap_summary.json`, `rq2_bootstrap_draws.tsv`, `figures/rq2/figure_c1_reciprocity.svg`.
- **Employee network visualization:** `figures/network/email_network_constellation.pdf` (and PNG/SVG). This figure uses the **white-background original layout** selected for the report.

For the employee-level visualization, Louvain communities are used **only to organize the drawing**, not as department assignments. Node colors highlight the six largest formal departments; other employees are muted. A genuine subset of undirected projections of observed ties is drawn without arrowheads for readability. All analyses use the full directed network and should **not** treat spacing of plotted groups as evidence of assortativity.

## Repository layout

```text
data/raw/                Original SNAP compressed files
data/processed/          Cleaned edges.csv and nodes.csv
analysis/rq1/           RQ1 assortativity and 1,000-label-permutation script
analysis/rq2/           RQ2 reciprocity, verification, and graph script
analysis/network/       Employee-level network figure script
results/rq1/            RQ1 tables, null distribution and reference values
results/rq2/            RQ2 statistics and 10,000 resampling draws
figures/rq1/            RQ1 statistical charts
figures/rq2/            RQ2 reciprocity chart
figures/network/        Employee-level network figure
```

## Data and references

Original public dataset: [SNAP email-Eu-core](https://snap.stanford.edu/data/email-Eu-core.html). The full report also cites Newman (2003) for mixing, Phipson & Smyth (2010) for permutation p-values, Garlaschelli & Loffredo (2004) for reciprocity, and Efron & Tibshirani (1993) for exploratory resampling.

## Reproducibility checks

See [VALIDATION.md](VALIDATION.md) for the numerical checks and generated outputs obtained from the uploaded files. GitHub Actions automatically reruns the statistical analysis after pushes and pull requests.

## Code availability

Use the URL of **this repository** as the code-availability link in the final group report after publishing it, and verify that a reviewer without collaborator access can open the link if you intend it to be public. Do not add a placeholder link to the PDF.

This repository reproduces analyses using the supplied dataset. It does not include private project communications, student IDs, presentation speaker notes, or unused slide assets.