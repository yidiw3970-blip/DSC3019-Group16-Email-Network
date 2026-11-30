#!/usr/bin/env python3
"""RQ2: within- versus cross-department reciprocity in the email-Eu-core graph.

Question (proposal): Is there reciprocity in within-department and
cross-department linkages?

Definition (edge-based, fixed for the whole project):

    A directed edge u -> v is reciprocated when the reverse edge v -> u also
    exists. Reciprocity of a category is

        (reciprocated directed edges in the category) / (all directed edges in
        the category)

    Each edge is first classified as within-department (both endpoints share a
    label) or cross-department (labels differ); the reverse-edge test is then
    applied inside that category. A mutual pair therefore contributes two
    reciprocated directed edges, one per direction. This is not a reply rate:
    the data record only that some email was sent, not which message was
    answered.

Inputs (frozen, read-only). Defaults are resolved relative to this file, so the
script runs from any working directory:

    data/processed/edges.csv   (source,target)
    data/processed/nodes.csv   (node,department)

Uncertainty interval: exploratory dyad-level resampling. The resampling unit is
the unordered dyad {u, v}. A one-way contact is one dyad with one directed edge;
a mutual pair {u, v} with both directions is one dyad carrying both directed
edges, kept together in every draw. Each draw samples n_dyads dyads with
replacement and recomputes R_within, R_cross and delta_R = R_within - R_cross.
The reported 95% percentile intervals describe variability under this chosen
network-resampling scheme. Because dyads can share nodes, they are not claimed
to be IID confidence intervals, significance tests, population-generalisation
claims, causal estimates, or permutation tests of a null hypothesis.

Outputs (default results/):
    rq2_reciprocity.json          deterministic counts and rates, full precision
    rq2_reciprocity.csv           same table, one row per category
    rq2_bootstrap_summary.json    point estimates, intervals, settings
    rq2_bootstrap_draws.tsv       one row per bootstrap draw (10000 rows)
    run_metadata.json             inputs, digests, versions, parameters

This script does not write figures and does not modify the inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = HERE.parents[1] / "data" / "processed"
DEFAULT_OUTPUT_DIR = HERE.parents[1] / "results" / "rq2"

DEFAULT_BOOTSTRAP_DRAWS = 10_000
DEFAULT_SEED = 3019
DEFAULT_CI_LEVEL = 0.95

# Secondary cross-check values from the frozen implementation checks
# (email_eucore_prep/data/processed/sanity_metrics.json). They are used only to
# report agreement after the formal calculation; they never enter it and are
# not the source of the research result.
CROSS_CHECK_TARGETS = {
    "n_directed_edges": 24_929,
    "n_within_edges": 8_645,
    "n_cross_edges": 16_284,
    "n_reciprocal_edges": 17_730,
    "n_within_reciprocal_edges": 6_504,
    "n_cross_reciprocal_edges": 11_226,
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_inputs(edges_path: Path, nodes_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the frozen CSVs and fail loudly on any structural deviation."""
    for path in (edges_path, nodes_path):
        require(path.is_file(), f"missing input file: {path}")

    edges = pd.read_csv(edges_path)
    nodes = pd.read_csv(nodes_path)

    require(
        list(edges.columns) == ["source", "target"],
        f"unexpected edges.csv columns: {list(edges.columns)}",
    )
    require(
        list(nodes.columns) == ["node", "department"],
        f"unexpected nodes.csv columns: {list(nodes.columns)}",
    )
    require(not edges.isna().any().any(), "edges.csv contains missing values")
    require(not nodes.isna().any().any(), "nodes.csv contains missing values")

    for column in ("source", "target"):
        require(
            pd.api.types.is_integer_dtype(edges[column]),
            f"edges.{column} is not integer typed ({edges[column].dtype})",
        )
    for column in ("node", "department"):
        require(
            pd.api.types.is_integer_dtype(nodes[column]),
            f"nodes.{column} is not integer typed ({nodes[column].dtype})",
        )

    require(nodes["node"].is_unique, "nodes.csv has duplicate node rows")
    require(
        pd.api.types.is_integer_dtype(nodes["department"]),
        "department labels must be integer categories",
    )

    n_duplicate_edges = int(edges.duplicated(subset=["source", "target"]).sum())
    require(n_duplicate_edges == 0, f"edges.csv has {n_duplicate_edges} duplicate directed edges")

    n_self_loops = int((edges["source"] == edges["target"]).sum())
    require(n_self_loops == 0, f"edges.csv has {n_self_loops} self-loops")

    labeled = set(int(x) for x in nodes["node"])
    endpoints = set(int(x) for x in edges["source"]) | set(int(x) for x in edges["target"])
    unlabeled_endpoints = sorted(endpoints - labeled)
    require(
        not unlabeled_endpoints,
        f"{len(unlabeled_endpoints)} edge endpoints lack a department label, e.g. {unlabeled_endpoints[:5]}",
    )

    return edges, nodes


def direction_sets(edges: pd.DataFrame) -> tuple[set[tuple[int, int]], list[tuple[int, int]]]:
    """Return the directed edge set and the sorted unordered dyad list."""
    directed = {(int(u), int(v)) for u, v in zip(edges["source"], edges["target"])}
    dyads = sorted({(min(u, v), max(u, v)) for u, v in directed})
    return directed, dyads


def count_category(
    directed: set[tuple[int, int]],
    dept: dict[int, int],
    same_department: bool,
) -> dict[str, int]:
    """Count directed edges and reciprocated ones for one category."""
    total = 0
    reciprocated = 0
    for u, v in directed:
        if (dept[u] == dept[v]) != same_department:
            continue
        total += 1
        if (v, u) in directed:
            reciprocated += 1
    return {"total": total, "reciprocated": reciprocated}


def compute_counts(directed, dept) -> dict[str, dict[str, int]]:
    within = count_category(directed, dept, same_department=True)
    cross = count_category(directed, dept, same_department=False)
    overall_total = within["total"] + cross["total"]
    overall_recip = within["reciprocated"] + cross["reciprocated"]
    return {
        "within": within,
        "cross": cross,
        "overall": {"total": overall_total, "reciprocated": overall_recip},
    }


def rates_from_counts(counts: dict[str, dict[str, int]]) -> dict[str, float]:
    def rate(category: str) -> float:
        total = counts[category]["total"]
        require(total > 0, f"category {category} has no directed edges")
        return counts[category]["reciprocated"] / total

    return {
        "within": rate("within"),
        "cross": rate("cross"),
        "overall": rate("overall"),
    }


def build_dyad_table(directed, dyads, dept) -> dict[str, np.ndarray]:
    """Per-dyad arrays: category, directed edge count, reciprocated edge count."""
    n = len(dyads)
    is_within = np.zeros(n, dtype=bool)
    n_edges = np.zeros(n, dtype=np.int64)
    n_recip = np.zeros(n, dtype=np.int64)

    for i, (a, b) in enumerate(dyads):
        is_within[i] = dept[a] == dept[b]
        forward = (a, b) in directed
        backward = (b, a) in directed
        n_edges[i] = int(forward) + int(backward)
        # A mutual dyad carries both directions; each direction is reciprocated.
        n_recip[i] = n_edges[i] if (forward and backward) else 0

    return {
        "is_within": is_within,
        "n_edges": n_edges,
        "n_recip": n_recip,
        "n_dyads": np.int64(n),
    }


def bootstrap_rates(
    table: dict[str, np.ndarray],
    draws: int,
    seed: int,
    ci_level: float,
) -> dict[str, object]:
    """Dyad-level bootstrap of R_within, R_cross and delta_R."""
    n = int(table["n_dyads"])
    is_within = table["is_within"]
    n_edges = table["n_edges"]
    n_recip = table["n_recip"]

    edges_w = np.where(is_within, n_edges, 0)
    edges_c = np.where(is_within, 0, n_edges)
    recip_w = np.where(is_within, n_recip, 0)
    recip_c = np.where(is_within, 0, n_recip)

    rng = np.random.default_rng(seed)
    out_rate_w = np.empty(draws, dtype=np.float64)
    out_rate_c = np.empty(draws, dtype=np.float64)
    out_delta = np.empty(draws, dtype=np.float64)
    out_totals = np.empty((draws, 4), dtype=np.int64)

    for b in range(draws):
        # One draw: sample n dyads with replacement, keeping a mutual dyad whole.
        idx = rng.integers(0, n, size=n)
        total_w = int(edges_w[idx].sum())
        total_c = int(edges_c[idx].sum())
        require(total_w > 0 and total_c > 0, f"degenerate bootstrap draw {b}")
        rate_w = recip_w[idx].sum() / total_w
        rate_c = recip_c[idx].sum() / total_c
        out_rate_w[b] = rate_w
        out_rate_c[b] = rate_c
        out_delta[b] = rate_w - rate_c
        out_totals[b] = (total_w, int(recip_w[idx].sum()), total_c, int(recip_c[idx].sum()))

    alpha = (1.0 - ci_level) / 2.0
    lower_q = round(100.0 * alpha, 12)
    upper_q = round(100.0 * (1.0 - alpha), 12)

    def summarise(values: np.ndarray) -> dict[str, float]:
        low, high = np.percentile(values, [lower_q, upper_q], method="linear")
        return {
            "bootstrap_mean": float(values.mean()),
            "bootstrap_sd": float(values.std(ddof=1)),
            "ci_low": float(low),
            "ci_high": float(high),
        }

    return {
        "settings": {
            "B": draws,
            "seed": seed,
            "resampling_unit": "unordered_dyad",
            "n_dyads": n,
        "interval_method": "exploratory_percentile_range",
            "ci_level": ci_level,
            "percentile_quantiles": [lower_q, upper_q],
            "rng": "numpy.random.default_rng(seed) -> PCG64; rng.integers per draw",
        },
        "rate_within": summarise(out_rate_w),
        "rate_cross": summarise(out_rate_c),
        "delta_R": summarise(out_delta),
        "draws": {
            "rate_within": out_rate_w,
            "rate_cross": out_rate_c,
            "delta_R": out_delta,
            "totals": out_totals,
        },
    }


def formatted_table(results: dict[str, object]) -> pd.DataFrame:
    rows = []
    for category in ("within", "cross", "overall"):
        block = results["categories"][category]
        rows.append(
            {
                "category": category,
                "total_directed_edges": block["total_directed_edges"],
                "reciprocated_directed_edges": block["reciprocated_directed_edges"],
                "unreciprocated_directed_edges": block["unreciprocated_directed_edges"],
                "reciprocity": block["reciprocity"],
                "share_of_all_directed_edges": block["share_of_all_directed_edges"],
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="RQ2 edge-based reciprocity, within vs cross department."
    )
    parser.add_argument("--edges", type=Path, default=DEFAULT_INPUT_DIR / "edges.csv")
    parser.add_argument("--nodes", type=Path, default=DEFAULT_INPUT_DIR / "nodes.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap-draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--ci-level", type=float, default=DEFAULT_CI_LEVEL)
    args = parser.parse_args(argv)

    require(args.bootstrap_draws > 0, "--bootstrap-draws must be positive")
    require(0.0 < args.ci_level < 1.0, "--ci-level must lie in (0, 1)")

    edges_path = args.edges.resolve()
    nodes_path = args.nodes.resolve()
    output_dir = args.output_dir.resolve()

    print(f"RQ2 edge-based reciprocity | inputs: {edges_path.parent}")
    edges, nodes = load_inputs(edges_path, nodes_path)

    dept = {int(n): int(d) for n, d in zip(nodes["node"], nodes["department"])}
    directed, dyads = direction_sets(edges)
    endpoints = {x for edge in directed for x in edge}

    # --- deterministic counts ------------------------------------------------
    counts = compute_counts(directed, dept)
    rates = rates_from_counts(counts)

    # --- explicit integrity checks ------------------------------------------
    within, cross, overall = counts["within"], counts["cross"], counts["overall"]
    require(
        within["total"] + cross["total"] == overall["total"],
        "within + cross total does not equal all directed edges",
    )
    require(
        within["reciprocated"] + cross["reciprocated"] == overall["reciprocated"],
        "within + cross reciprocated does not equal overall reciprocated",
    )
    require(
        len(directed) == overall["total"],
        "directed edge set size differs from classified total",
    )
    require(
        overall["reciprocated"] % 2 == 0,
        "reciprocated directed edges must be even (two per mutual pair)",
    )
    n_mutual_dyads = overall["reciprocated"] // 2
    require(
        n_mutual_dyads + (overall["total"] - overall["reciprocated"]) == len(dyads),
        "dyad partition check failed",
    )
    mutual_dyads_within = within["reciprocated"] // 2
    mutual_dyads_cross = cross["reciprocated"] // 2
    require(
        mutual_dyads_within + mutual_dyads_cross == n_mutual_dyads,
        "mutual dyad category split differs from reciprocated edge split",
    )

    delta = rates["within"] - rates["cross"]

    def category_block(name: str) -> dict[str, int | float]:
        total = counts[name]["total"]
        recip = counts[name]["reciprocated"]
        return {
            "total_directed_edges": total,
            "reciprocated_directed_edges": recip,
            "unreciprocated_directed_edges": total - recip,
            "reciprocity": rates[name],
            "share_of_all_directed_edges": total / overall["total"],
        }

    results: dict[str, object] = {
        "rq2": "Is there reciprocity in within-department and cross-department linkages?",
        "metric": "edge-based reciprocity (reciprocated directed edges / all directed edges)",
        "reciprocal_pair_convention": (
            "a mutual pair contributes two reciprocated directed edges, one per direction"
        ),
        "not_a_reply_rate": True,
        "categories": {
            "within": category_block("within"),
            "cross": category_block("cross"),
            "overall": category_block("overall"),
        },
        "delta_R": delta,
        "delta_R_percentage_points": delta * 100.0,
        "R_within_over_R_cross": rates["within"] / rates["cross"],
        "delta_R_relative_to_R_cross": delta / rates["cross"],
        "checks": {
            "n_directed_edges": overall["total"],
            "n_dyads": len(dyads),
            "n_mutual_dyads": n_mutual_dyads,
            "n_unidirectional_dyads": overall["total"] - overall["reciprocated"],
            "n_mutual_dyads_within": mutual_dyads_within,
            "n_mutual_dyads_cross": mutual_dyads_cross,
            "n_dyads_within": mutual_dyads_within + within["total"] - within["reciprocated"],
            "n_dyads_cross": mutual_dyads_cross + cross["total"] - cross["reciprocated"],
            "within_plus_cross_equals_all_edges": True,
            "within_plus_cross_equals_all_reciprocated": True,
            "reciprocated_edges_is_even": True,
            "dyad_partition_consistent": True,
        },
        "graph": {
            "n_nodes_in_nodes_csv": int(len(nodes)),
            "n_isolated_nodes": int(sum(1 for n in dept if n not in endpoints)),
            "n_departments": int(len(set(dept.values()))),
        },
    }

    observed_map = {
        "n_directed_edges": overall["total"],
        "n_within_edges": within["total"],
        "n_cross_edges": cross["total"],
        "n_reciprocal_edges": overall["reciprocated"],
        "n_within_reciprocal_edges": within["reciprocated"],
        "n_cross_reciprocal_edges": cross["reciprocated"],
    }
    results["sanity_cross_check"] = {
        key: {
            "expected_internal_check": expected,
            "observed": observed_map[key],
            "match": observed_map[key] == expected,
        }
        for key, expected in CROSS_CHECK_TARGETS.items()
    }

    # --- dyad bootstrap ------------------------------------------------------
    table = build_dyad_table(directed, dyads, dept)
    print(
        f"dyads: {len(dyads)} total, {n_mutual_dyads} mutual, "
        f"{len(dyads) - n_mutual_dyads} unidirectional"
    )
    print(f"bootstrap: B={args.bootstrap_draws}, seed={args.seed}, unit=unordered dyad")

    boot = bootstrap_rates(table, args.bootstrap_draws, args.seed, args.ci_level)
    boot_settings = boot["settings"]
    boot_draws = boot["draws"]

    bootstrap_summary = {
        "point_estimates": {
            "rate_within": rates["within"],
            "rate_cross": rates["cross"],
            "delta_R": delta,
            "delta_R_percentage_points": delta * 100.0,
        },
        "intervals": {
            "rate_within": boot["rate_within"],
            "rate_cross": boot["rate_cross"],
            "delta_R": boot["delta_R"],
            "delta_R_percentage_points": {
                "bootstrap_mean": boot["delta_R"]["bootstrap_mean"] * 100.0,
                "bootstrap_sd": boot["delta_R"]["bootstrap_sd"] * 100.0,
                "ci_low": boot["delta_R"]["ci_low"] * 100.0,
                "ci_high": boot["delta_R"]["ci_high"] * 100.0,
            },
        },
        "settings": {key: value for key, value in boot_settings.items()},
        "interpretation": (
            "Exploratory percentile intervals from dyad-level resampling. They "
            "describe variability under this network-resampling scheme. Dyads "
            "can share nodes, so these are not claimed to be IID confidence "
            "intervals, significance tests, population-generalisation claims, "
            "causal intervals, or permutation tests. Edges within a dyad stay "
            "together and the within/cross category never changes."
        ),
    }

    draws_df = pd.DataFrame(
        {
            "draw": np.arange(1, args.bootstrap_draws + 1),
            "within_total": boot_draws["totals"][:, 0],
            "within_reciprocated": boot_draws["totals"][:, 1],
            "rate_within": boot_draws["rate_within"],
            "cross_total": boot_draws["totals"][:, 2],
            "cross_reciprocated": boot_draws["totals"][:, 3],
            "rate_cross": boot_draws["rate_cross"],
            "delta_R": boot_draws["delta_R"],
        }
    )

    # --- metadata ------------------------------------------------------------
    metadata = {
        "script": str(Path(__file__).resolve()),
        "inputs": {
            "edges": {
                "path": str(edges_path),
                "sha256": sha256_of(edges_path),
                "bytes": edges_path.stat().st_size,
                "rows": int(len(edges)),
            },
            "nodes": {
                "path": str(nodes_path),
                "sha256": sha256_of(nodes_path),
                "bytes": nodes_path.stat().st_size,
                "rows": int(len(nodes)),
            },
        },
        "parameters": {
            "bootstrap_draws": args.bootstrap_draws,
            "seed": args.seed,
            "ci_level": args.ci_level,
            "resampling_unit": "unordered_dyad",
            "interval_method": "percentile",
            "random_generator": "numpy.random.default_rng(3019) -> PCG64",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "networkx": nx.__version__,
            "platform": platform.platform(),
        },
        "counts": {
            "n_nodes": int(len(nodes)),
            "n_edges": overall["total"],
            "n_dyads": len(dyads),
            "n_mutual_dyads": n_mutual_dyads,
            "n_unidirectional_dyads": len(dyads) - n_mutual_dyads,
            "n_dyads_within": results["checks"]["n_dyads_within"],
            "n_dyads_cross": results["checks"]["n_dyads_cross"],
            "n_departments": results["graph"]["n_departments"],
            "n_isolated_nodes": results["graph"]["n_isolated_nodes"],
        },
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cwd": str(Path.cwd()),
            "argv": sys.argv,
        },
    }

    # --- write outputs -------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rq2_reciprocity.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )
    formatted_table(results).to_csv(output_dir / "rq2_reciprocity.csv", index=False)
    (output_dir / "rq2_bootstrap_summary.json").write_text(
        json.dumps(bootstrap_summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )
    draws_df.to_csv(output_dir / "rq2_bootstrap_draws.tsv", sep="\t", index=False)
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )

    print(
        f"within  {within['reciprocated']:6d}/{within['total']:6d} = {rates['within']:.9f}\n"
        f"cross   {cross['reciprocated']:6d}/{cross['total']:6d} = {rates['cross']:.9f}\n"
        f"overall {overall['reciprocated']:6d}/{overall['total']:6d} = {rates['overall']:.9f}"
    )
    print(f"delta_R = {delta:.9f} ({delta * 100.0:.6f} pp)")
    print(
        "95% intervals: "
        f"within [{boot['rate_within']['ci_low']:.6f}, {boot['rate_within']['ci_high']:.6f}] "
        f"cross [{boot['rate_cross']['ci_low']:.6f}, {boot['rate_cross']['ci_high']:.6f}] "
        f"delta [{boot['delta_R']['ci_low']:.6f}, {boot['delta_R']['ci_high']:.6f}]"
    )
    mismatches = [k for k, v in results["sanity_cross_check"].items() if not v["match"]]
    if mismatches:
        print(f"WARNING: verification targets differ: {mismatches}", file=sys.stderr)
    else:
        print("sanity cross-check: all match")
    print(f"outputs: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
