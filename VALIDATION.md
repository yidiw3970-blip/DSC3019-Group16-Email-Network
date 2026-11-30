# Verification performed when preparing this repository

All scripts below were executed successfully on the uploaded processed CSV files (1,005 employee labels, 24,929 cleaned directed links):

1. `python analysis/rq1/reproduce_rq1.py` — **PASS**: independently reloaded raw gzip inputs, rebuilt processed CSVs and reproduced the bundled reference JSON. Observed assortativity `0.3140730733959005`, random-label mean `-0.0023024483018241632`, 1,000 permutations, exceedances `0`, plus-one p-value `0.000999000999000999`.
2. `python analysis/rq2/rq2_reciprocity.py` — **PASS**: within `6504/8645 = 0.752342394`, cross `11226/16284 = 0.689388357`, difference `0.062954038` (6.2954 percentage points), 10,000 dyad draws (seed 3019).
3. `python analysis/rq2/verify_rq2.py` — **PASS**: all independent count, rate and bootstrap consistency checks.
4. `python analysis/rq2/generate_figure_c1.py` — **PASS**: generated and verified vector/RGB outputs from saved numerical results.
5. `python analysis/network/plot_employee_network.py` — **PASS**: regenerated `email_network_constellation.png/.svg/.pdf` from the same processed data; the drawing displays 1,959 within-layout-group edges and 231 between-layout-group edges, genuine observed connections, drawn as undirected lines for clarity.

The network visualisation display groups are topology-based and **not** the formal departmental labels. Network analysis and statistics retain all original directed edges. The RQ2 bootstrap percentile ranges are exploratory and should **not** be presented as formal hypothesis tests.

The test environment used Python 3.13, NumPy 2.3.5, pandas 2.2.3, NetworkX 3.6.1, Matplotlib 3.10.8 and SciPy 1.17.0. Figure positions can vary slightly across library versions even with a fixed seed.
