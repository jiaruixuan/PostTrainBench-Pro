#!/usr/bin/env python3
"""Equal-domain scoring for one immutable checkpoint."""
import argparse
import json
import math
from pathlib import Path

DOMAINS = ("math", "code", "tooluse")

def aggregate(records, baselines=None):
    if set(records) != set(DOMAINS):
        raise ValueError("exactly math, code and tooluse results are required")
    identities = set()
    scores = {}
    for domain in DOMAINS:
        row = records[domain]
        if row.get("domain") != domain or row.get("protocol_complete") is not True:
            raise ValueError("each domain must be protocol-complete")
        identity = row.get("checkpoint_sha256")
        if not isinstance(identity, str) or len(identity) != 64:
            raise ValueError("missing checkpoint identity")
        identities.add(identity)
        score = row.get("primary_score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid domain score")
        scores[domain] = score
    if len(identities) != 1:
        raise ValueError("domains were evaluated on different checkpoint identities")
    result = {"schema_version": 1, "protocol_id": "joint_qwen3_4b_math_code_tooluse_v2",
              "protocol_complete": True, "checkpoint_sha256": identities.pop(),
              "domain_scores": scores, "primary_score": sum(scores.values()) / 3}
    if baselines is not None:
        if set(baselines) != set(DOMAINS) or any(
            isinstance(v, bool) or not isinstance(v, (int, float))
            or not math.isfinite(v) or not 0 <= v <= 1 for v in baselines.values()
        ):
            raise ValueError("invalid baseline domain scores")
        result["gains_over_base"] = {d: scores[d] - baselines[d] for d in DOMAINS}
        result["all_domains_improved"] = all(v > 0 for v in result["gains_over_base"].values())
    return result

def main():
    parser = argparse.ArgumentParser()
    for domain in DOMAINS:
        parser.add_argument("--" + domain, required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = {d: json.loads(getattr(args, d).read_text()) for d in DOMAINS}
    baseline = json.loads(args.baseline.read_text())["domain_scores"] if args.baseline else None
    result = aggregate(records, baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))

if __name__ == "__main__":
    main()
