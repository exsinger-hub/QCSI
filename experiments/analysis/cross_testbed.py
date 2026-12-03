"""Assemble the compact recognition/benefit/action cross-testbed table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from .common import add_config_args, config_from_args, json_dump, output_path


def _metric(value: Mapping[str, Any] | None, source: str) -> dict[str, Any]:
    value = value or {}
    return {"mean": value.get("mean"), "source": source, "ci95": value.get("ci95"), "ci_source": "patient bootstrap"}


def _row_from_policy(cfg: Mapping[str, Any], model: str, label: str) -> dict[str, Any]:
    p = output_path(cfg, "policy", f"{model}_nested_policies.json")
    if not p.exists():
        return {"id": model, "label": label, "policy": "unavailable", "detection_channel": "combined", "metrics": {}}
    obj = json.loads(p.read_text(encoding="utf-8"))
    groups = obj.get("groups", {}).get("overall", {})
    policies = groups.get("policies", {})
    learned = [k for k in ("unary", "relational", "combined", "role_mean") if k in policies]
    best = max(learned, key=lambda k: (policies[k].get("gain", {}).get("mean") if policies[k].get("gain", {}).get("mean") is not None else float("-inf")), default="unavailable")
    auc = obj.get("matched_outer_AUROC_check", {}).get("combined", {})
    def pol(name: str, field: str) -> Mapping[str, Any] | None:
        return policies.get(name, {}).get(field) if isinstance(policies.get(name), Mapping) else None
    return {
        "id": model, "label": label, "policy": best, "detection_channel": "combined",
        "metrics": {
            "detection": {"mean": auc.get("mean", auc.get("recomputed")), "source": "combined"},
            "benefit": _metric(pol("combined", "gain"), "combined").copy(),
            "label_gain": _metric(pol("label_informed", "gain"), "label-informed"),
            "label_harm": _metric(pol("label_informed", "overall_harm"), "label-informed"),
            "learned_gain": _metric(pol(best, "gain"), best),
            "learned_harm": _metric(pol(best, "overall_harm"), best),
            "oracle": _metric(pol("single_deletion_oracle", "gain"), "single-deletion oracle"),
        },
    }


def run(cfg: Mapping[str, Any]) -> dict[str, Any]:
    rows = [_row_from_policy(cfg, "mria", "MRI-A"), _row_from_policy(cfg, "codebrain", "CodeBrain")]
    # Optional SAR/IXI rows are supplied in YAML so this shared analysis step
    # does not invent metrics for testbeds with different intervention units.
    for row in cfg.get("cross_testbed", {}).get("rows", []):
        rows.append(row)
    out = {
        "rows": rows,
        "best_policy_selection": "Largest observed mean gain among the supplied learned policies within each population; descriptive comparison, not a new test-selected deployable policy.",
        "benefit_channel": "Combined input-only classifier; CodeBrain classification is pooled over K when supplied.",
        "harm_definition": "Selected brain-SSIM gain < -0.002, averaged over all cases including keeps, then patients.",
        "n_a": cfg.get("cross_testbed", {}).get("n_a", {}),
        "sar_note": "Rows for SAR reuse their supplied cloud score and ROI-cluster bootstrap; no patch-level pseudo-replication is introduced.",
        "future_row": "The table generator accepts rows with label, policy, detection_channel and metrics; each metric is a numeric patient-bootstrap summary.",
    }
    json_dump(output_path(cfg, "cross_testbed", "cross_testbed.json"), out)
    return out


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(); cfg = config_from_args(args); run(cfg)


if __name__ == "__main__":
    main()

