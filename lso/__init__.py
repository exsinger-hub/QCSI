"""Source value by intervention for multi-source image reconstruction.

Core, generator-agnostic tools from "Recognized Is Not Removable":
signed interventional utility, the harm-information decomposition,
leave-source-out (LSO) target-free utility estimates, input-only evidence,
thresholded deletion policies and patient-level statistics.
"""
from .estimator import lso_scores, pseudo_target_effects
from .intervention import (DELTA, Decomposition, SubsetGenerator, action_losses, classify, harm_information,
                           leave_one_out_utility, signed_utilities)
from .lattice import deletion_actions, leave_one_out, nonempty_subsets
from .metrics import brain_support, reconstruction_metrics, ssim_loss, ssim_map
from .policy import THRESHOLD_GRID, apply_threshold, best_source, policy_outcomes, select_threshold

__version__ = "1.0.0"

__all__ = [
    "DELTA", "Decomposition", "SubsetGenerator", "THRESHOLD_GRID", "action_losses", "apply_threshold",
    "best_source", "brain_support", "classify", "deletion_actions", "harm_information", "leave_one_out",
    "leave_one_out_utility", "lso_scores", "nonempty_subsets", "policy_outcomes", "pseudo_target_effects",
    "reconstruction_metrics", "select_threshold", "signed_utilities", "ssim_loss", "ssim_map",
]
