import torch

from models.Helper.utils_SAMMOO import (
    compute_present_group_losses,
)


__all__ = [
    "compute_present_group_losses",
    "fw_lmo_vertex",
    "fw_online_update",
]


def _group_id_to_int(group_id):
    if torch.is_tensor(group_id):
        return int(group_id.item())

    return int(group_id)


def fw_lmo_vertex(
    num_groups,
    present_group_ids,
    present_losses,
):
    """
    Frank-Wolfe Linear Maximization Oracle.

    Select the simplex vertex corresponding to
    the present group with the largest loss.
    """

    if len(present_group_ids) == 0:
        raise ValueError(
            "present_group_ids cannot be empty."
        )

    if (
        len(present_group_ids)
        != len(present_losses)
    ):
        raise ValueError(
            "present_group_ids and "
            "present_losses must have "
            "the same length."
        )

    stacked_losses = torch.stack([
        loss.detach().reshape(())
        for loss in present_losses
    ])

    if not torch.isfinite(
        stacked_losses
    ).all():
        raise RuntimeError(
            "Group losses contain NaN or Inf "
            "before the Frank-Wolfe update."
        )

    winner_local_index = int(
        torch.argmax(
            stacked_losses
        ).item()
    )

    winner_group = _group_id_to_int(
        present_group_ids[
            winner_local_index
        ]
    )

    if (
        winner_group < 0
        or winner_group >= num_groups
    ):
        raise ValueError(
            f"Invalid group ID: "
            f"{winner_group}. "
            f"Expected 0 to "
            f"{num_groups - 1}."
        )

    vertex = torch.zeros(
        num_groups,
        device=stacked_losses.device,
        dtype=stacked_losses.dtype,
    )

    vertex[winner_group] = 1.0

    return vertex


def fw_online_update(
    beta,
    vertex,
    gamma,
):
    """
    One online Frank-Wolfe update:

        beta_{t+1}
        = (1-gamma_t) beta_t
          + gamma_t vertex_t
    """

    gamma = float(gamma)

    if gamma < 0.0 or gamma > 1.0:
        raise ValueError(
            "Frank-Wolfe gamma must be "
            "between 0 and 1."
        )

    vertex = vertex.to(
        device=beta.device,
        dtype=beta.dtype,
    )

    updated_beta = (
        (1.0 - gamma) * beta
        + gamma * vertex
    )

    if not torch.isfinite(
        updated_beta
    ).all():
        raise RuntimeError(
            "Beta became NaN or Inf during "
            "the Frank-Wolfe update."
        )

    return updated_beta
