# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare two verified R736 full-layer runs using matched rank-local fixtures."""

import argparse
import json
from pathlib import Path


def read(path):
    """Load a rank receipt or run summary."""
    return json.loads(path.read_text(encoding="utf-8"))


def compare(reference, candidate):
    """Reject incomplete, mismatched samples before reporting speed."""
    summaries = [read(root / "verified-summary.json") for root in (reference, candidate)]
    baseline, port = summaries
    for key in ("ep", "pairs", "bf16_reference"):
        if baseline[key] != port[key]:
            raise ValueError(f"Mismatched {key}")
    if baseline["medians"].keys() != port["medians"].keys():
        raise ValueError("Different schedules")
    for summary in summaries:
        if summary["rejected_schedule_error_ratios"]:
            raise ValueError("Rejected precision schedules")
    for rank in range(port["ep"]):
        arms = [root / "0-fp8_128" / "0-tuned" for root in (reference, candidate)]
        old, new = [read(root / f"mega.rank{rank}.json") for root in arms]
        for key in (
            "tokens_per_rank",
            "ep",
            "rank",
            "shared_expert",
            "fc1_recompute",
            "expert_main_grad",
            "block_size",
            "fp8_wire_activations",
            "fp8_wire_dy",
        ):
            if old[key] != new[key]:
                raise ValueError(f"Rank {rank} differs on {key}")
        if old.get("routing", "balanced") != new.get("routing", "balanced"):
            raise ValueError(f"Rank {rank} routing fixture changed")
        a, b = [read(root / f"interleaved-check.rank{rank}.json") for root in arms]
        if not a["routes"] or a["routes"] != b["routes"]:
            raise ValueError(f"Rank {rank} router outputs differ")
    report = {}
    for name, row in baseline["medians"].items():
        current = port["medians"][name]
        report[name] = {
            "reference_ms": row["total_ms"],
            "port_ms": current["total_ms"],
            "forward_ms": current["forward_ms"],
            "backward_ms": current["backward_ms"],
            "speedup": row["total_ms"] / current["total_ms"],
            "sampled_l2_vs_bf16": [
                summary["max_sampled_relative_l2"][name] for summary in summaries
            ],
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2, allow_nan=False))
