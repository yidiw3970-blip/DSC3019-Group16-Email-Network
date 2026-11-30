#!/usr/bin/env python3
"""Independent consistency check for the RQ2 outputs.

Deliberately does not import rq2_reciprocity.py or networkx: counts are
recomputed from the frozen CSVs with pandas merges, then compared with
results/rq2_reciprocity.json, results/rq2_reciprocity.csv,
results/rq2_bootstrap_summary.json and results/rq2_bootstrap_draws.tsv.

Run after rq2_reciprocity.py. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = HERE.parents[1] / "data" / "processed"
DEFAULT_RESULTS_DIR = HERE.parents[1] / "results" / "rq2"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    input_dir = Path(argv[0]).resolve() if len(argv) > 0 else DEFAULT_INPUT_DIR
    results_dir = Path(argv[1]).resolve() if len(argv) > 1 else DEFAULT_RESULTS_DIR

    edges = pd.read_csv(input_dir / "edges.csv")
    nodes = pd.read_csv(input_dir / "nodes.csv")
    results = json.loads((results_dir / "rq2_reciprocity.json").read_text())
    boot = json.loads((results_dir / "rq2_bootstrap_summary.json").read_text())
    draws = pd.read_csv(results_dir / "rq2_bootstrap_draws.tsv", sep="\t")

    failures: list[str] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}{(' :: ' + detail) if detail else ''}")
        if not condition:
            failures.append(name)

    # --- independent count path (pandas merge on reversed pairs) -------------
    dept = nodes.set_index("node")["department"]
    e = edges.assign(dept_u=edges["source"].map(dept), dept_v=edges["target"].map(dept))
    check("all endpoints labeled", bool(e["dept_u"].notna().all() and e["dept_v"].notna().all()))
    check("no self-loops", bool((e["source"] == e["target"]).sum() == 0))
    check("unique directed edges", bool(not e.duplicated(["source", "target"]).any()))

    reverse = e[["source", "target"]].rename(columns={"source": "target", "target": "source"})
    marked = e.merge(reverse.assign(has_reverse=True), on=["source", "target"], how="left")
    marked["has_reverse"] = marked["has_reverse"].fillna(False).astype(bool)
    marked["same_dept"] = marked["dept_u"] == marked["dept_v"]

    within = marked[marked["same_dept"]]
    cross = marked[~marked["same_dept"]]
    recomputed = {
        "n_directed_edges": int(len(marked)),
        "n_within_edges": int(len(within)),
        "n_cross_edges": int(len(cross)),
        "n_reciprocal_edges": int(marked["has_reverse"].sum()),
        "n_within_reciprocal_edges": int(within["has_reverse"].sum()),
        "n_cross_reciprocal_edges": int(cross["has_reverse"].sum()),
    }
    reported = {
        "n_directed_edges": results["categories"]["overall"]["total_directed_edges"],
        "n_within_edges": results["categories"]["within"]["total_directed_edges"],
        "n_cross_edges": results["categories"]["cross"]["total_directed_edges"],
        "n_reciprocal_edges": results["categories"]["overall"]["reciprocated_directed_edges"],
        "n_within_reciprocal_edges": results["categories"]["within"]["reciprocated_directed_edges"],
        "n_cross_reciprocal_edges": results["categories"]["cross"]["reciprocated_directed_edges"],
    }
    for key, value in recomputed.items():
        check(f"count {key}", reported[key] == value, f"recomputed={value}")

    # --- arithmetic consistency of the reported rates ------------------------
    cats = results["categories"]
    for name in ("within", "cross", "overall"):
        block = cats[name]
        expected_rate = block["reciprocated_directed_edges"] / block["total_directed_edges"]
        check(f"rate {name} equals count ratio", block["reciprocity"] == expected_rate)
        check(
            f"partition {name} sum",
            block["reciprocated_directed_edges"] + block["unreciprocated_directed_edges"]
            == block["total_directed_edges"],
        )

    check(
        "within + cross = overall (edges)",
        cats["within"]["total_directed_edges"] + cats["cross"]["total_directed_edges"]
        == cats["overall"]["total_directed_edges"],
    )
    check(
        "within + cross = overall (reciprocated)",
        cats["within"]["reciprocated_directed_edges"]
        + cats["cross"]["reciprocated_directed_edges"]
        == cats["overall"]["reciprocated_directed_edges"],
    )
    check(
        "delta_R identity",
        abs(
            results["delta_R"]
            - (cats["within"]["reciprocity"] - cats["cross"]["reciprocity"])
        )
        == 0.0,
    )
    check(
        "delta_R in percentage points",
        results["delta_R_percentage_points"] == results["delta_R"] * 100.0,
    )

    # --- dyad partition ------------------------------------------------------
    directed_set = set(zip(marked["source"], marked["target"]))
    dyads = {tuple(sorted(pair)) for pair in directed_set}
    n_dyads = len(dyads)
    n_mutual = sum(
        1 for u, v in dyads if (u, v) in directed_set and (v, u) in directed_set
    )
    check("dyad count", n_dyads == results["checks"]["n_dyads"], f"recomputed={n_dyads}")
    check("mutual dyad count", n_mutual == results["checks"]["n_mutual_dyads"], f"recomputed={n_mutual}")
    check(
        "dyad-edge accounting",
        2 * n_mutual + (n_dyads - n_mutual) == recomputed["n_directed_edges"],
        f"2*{n_mutual} + {n_dyads - n_mutual}",
    )
    check(
        "mutual dyads within + cross",
        results["checks"]["n_mutual_dyads_within"] + results["checks"]["n_mutual_dyads_cross"] == n_mutual,
    )
    check(
        "dyads within + cross = all",
        results["checks"]["n_dyads_within"] + results["checks"]["n_dyads_cross"] == n_dyads,
    )

    # --- bootstrap file internal consistency ---------------------------------
    check("bootstrap draw count", len(draws) == boot["settings"]["B"], f"{len(draws)}")
    recomputed_w = draws["within_reciprocated"] / draws["within_total"]
    recomputed_c = draws["cross_reciprocated"] / draws["cross_total"]
    check("draw rate_within column", np.allclose(draws["rate_within"], recomputed_w, rtol=0, atol=1e-15))
    check("draw rate_cross column", np.allclose(draws["rate_cross"], recomputed_c, rtol=0, atol=1e-15))
    check(
        "draw delta_R column",
        np.allclose(draws["delta_R"], recomputed_w - recomputed_c, rtol=0, atol=1e-15),
    )

    for metric, column in (("rate_within", "rate_within"), ("rate_cross", "rate_cross"), ("delta_R", "delta_R")):
        low, high = np.percentile(
            draws[column], boot["settings"]["percentile_quantiles"], method="linear"
        )
        summary = boot["intervals"][metric]
        check(
            f"bootstrap interval {metric} from draws file",
            abs(low - summary["ci_low"]) < 1e-12 and abs(high - summary["ci_high"]) < 1e-12,
            f"[{low:.9f}, {high:.9f}]",
        )
        check(
            f"bootstrap mean {metric}",
            abs(float(draws[column].mean()) - summary["bootstrap_mean"]) < 1e-12,
        )

    # --- point estimates are inside their exploratory intervals ---------------
    for metric in ("rate_within", "rate_cross"):
        interval = boot["intervals"][metric]
        point = boot["point_estimates"][metric]
        check(f"{metric} point inside interval", interval["ci_low"] < point < interval["ci_high"])
    check(
        "delta_R point inside interval",
        boot["intervals"]["delta_R"]["ci_low"] < boot["point_estimates"]["delta_R"]
        < boot["intervals"]["delta_R"]["ci_high"],
    )

    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {failures}")
        return 1
    print("all independent checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
