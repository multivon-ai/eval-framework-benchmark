"""Recompute the figures in the README's 2026-12-15 kappa correction.

Read only: it opens the three gpt-4o-mini ragtruth-sum run0 result files and
the pilot dataset, and writes nothing. No model is called. Standard library
only, Python 3.10+.

    python3 checks/kappa_correction.py

Prints the flag counts, the RAGAS errored cases, kappa and its maximum for
the flag counts, the number of source documents, and the flip-rate intervals
(Wilson, cluster-robust over documents, document bootstrap).

A case counts as flagged when `flagged_hallucinated` is true and `error` is
empty, the same rule `analyze_task()` applies (an all-errored case counts as
not flagged, analyze.py:147).
"""

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw" / "gpt-4o-mini"
DATA = ROOT / "data" / "ragtruth_sum_pilot_100.json"
Z = NormalDist().inv_cdf(0.975)


def load(framework):
    rows = {}
    with open(RAW / f"{framework}_ragtruth-sum_run0.jsonl") as fh:
        for line in fh:
            row = json.loads(line)
            rows[row["case_id"]] = row
    return rows


def flagged(rows, case_id):
    row = rows[case_id]
    return bool(row["flagged_hallucinated"]) and not row["error"]


def kappa_for_counts(a, b, n, flips):
    """Cohen's kappa for two raters with a and b flags out of n."""
    p_o = (n - flips) / n
    p_e = (a * b + (n - a) * (n - b)) / n**2
    return (p_o - p_e) / (1 - p_e)


def wilson(k, n):
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return round(centre - half, 4), round(centre + half, 4)


def clustered(case_ids, rows_a, rows_b, doc_of, resamples=20000, seed=0):
    """Flip rate with a cluster-robust normal interval and a document bootstrap.

    Ratio estimator over K documents, sandwich variance with K/(K-1).
    """
    groups = defaultdict(lambda: [0, 0])  # document -> [flips, cases]
    for cid in case_ids:
        groups[doc_of[cid]][0] += flagged(rows_a, cid) != flagged(rows_b, cid)
        groups[doc_of[cid]][1] += 1
    k_docs, n = len(groups), len(case_ids)
    p = sum(f for f, _ in groups.values()) / n
    var = k_docs / (k_docs - 1) * sum((f - p * m) ** 2 for f, m in groups.values()) / n**2
    se = math.sqrt(var)
    deff = var / (p * (1 - p) / n)
    rng = random.Random(seed)
    vals = list(groups.values())
    boot = []
    for _ in range(resamples):
        draw = [rng.choice(vals) for _ in range(k_docs)]
        boot.append(sum(f for f, _ in draw) / sum(m for _, m in draw))
    boot.sort()
    lo_i, hi_i = int(resamples * 0.025), int(resamples * 0.975) - 1
    return {
        "flip_rate": round(p, 3),
        "documents": k_docs,
        "cluster_robust": (round(p - Z * se, 4), round(p + Z * se, 4)),
        "design_effect": round(deff, 2),
        "bootstrap": (round(boot[lo_i], 4), round(boot[hi_i], 4)),
    }


def main():
    mv, de, ra = load("multivon-eval"), load("deepeval"), load("ragas")
    ids = sorted(mv)
    assert set(ids) == set(de) == set(ra)

    with open(DATA) as fh:
        cases = json.load(fh)
    doc_of = {}
    for case in cases:
        cid = str(case["id"])
        doc_of[cid if cid.startswith("ragtruth_sum_") else "ragtruth_sum_" + cid] = case["context"]
    assert set(doc_of) == set(ids)

    counts = {name: sum(flagged(r, i) for i in ids) for name, r in
              [("multivon-eval", mv), ("deepeval", de), ("ragas", ra)]}
    print("flags on 100:", counts)

    errored = [i for i in ids if ra[i]["error"]]
    print("ragas errored:", len(errored), "of which multivon-eval flags",
          sum(flagged(mv, i) for i in errored))
    done = [i for i in ids if not ra[i]["error"]]

    def pair(name, a, b, subset):
        fa = sum(flagged(a, i) for i in subset)
        fb = sum(flagged(b, i) for i in subset)
        flips = sum(flagged(a, i) != flagged(b, i) for i in subset)
        n = len(subset)
        k = kappa_for_counts(fa, fb, n, flips)
        k_max = kappa_for_counts(fa, fb, n, abs(fa - fb))
        print(f"{name} n={n}: flags {fa} vs {fb}, flips {flips}, "
              f"kappa {k:.4f}, max kappa for these counts {k_max:.4f}")

    pair("multivon-eval vs deepeval", mv, de, ids)
    pair("multivon-eval vs ragas", mv, ra, ids)
    pair("deepeval vs ragas", de, ra, ids)
    pair("multivon-eval vs ragas (completed)", mv, ra, done)
    pair("deepeval vs ragas (completed)", de, ra, done)

    per_doc = defaultdict(int)
    for i in ids:
        per_doc[doc_of[i]] += 1
    print("source documents:", len(per_doc), "max cases per document:", max(per_doc.values()))

    print("wilson 33/100:", wilson(33, 100), "30/96:", wilson(30, 96))
    print("multivon-eval vs deepeval, clustered:", clustered(ids, mv, de, doc_of))
    print("multivon-eval vs ragas on completed, clustered:", clustered(done, mv, ra, doc_of))


if __name__ == "__main__":
    main()
