"""Prepare the evaluation and clean-training panels from BraTS slice files.

The calibration panel matches ``results/cohort224/codebrain/calibration_selection.json``.
See README for the required original NIfTI-to-slice preprocessing dependency.
"""
from .cases import SliceDataset, clean_panel, validate_cohorts
from .config import artifact, load_config, read_json, write_json, write_rows


def prepare(config):
    cohorts = read_json(config["cohort_file"])
    validate_cohorts(cohorts)
    expected = config.get("expected_patients")
    if expected:
        for name, count in expected.items():
            if len(cohorts[name]) != count:
                raise ValueError(f"expected {count} {name} patients")
    dataset = SliceDataset(config)
    reference = read_json(config["reference_roles"]) if config.get("reference_roles") else {}
    calibration, evaluation, selected_roles = [], [], {}
    for split, destination in (("train", calibration), ("evaluation", evaluation)):
        for subject in sorted(cohorts[split]):
            roles, eligible = dataset.selection(subject)
            if subject in reference and roles != reference[subject]:
                raise ValueError(f"slice selection differs from the published panel for {subject}")
            selected_roles[subject] = roles
            destination.extend(clean_panel(subject, roles, eligible))
    # Calibration retains subject/target/K order; evaluation is sorted by case ID.
    evaluation.sort(key=lambda row: row["case_id"])
    write_rows(artifact(config, "manifest"), evaluation)
    write_rows(artifact(config, "calibration_manifest"), calibration)
    write_json(artifact(config, "slice_roles"), selected_roles)
    print(f"Prepared {len(evaluation)} evaluation and {len(calibration)} clean-training cases.")
    return evaluation, calibration


def main(argv=None):
    prepare(load_config(argv, __doc__))


if __name__ == "__main__":
    main()
