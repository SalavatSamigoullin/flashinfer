# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch compiler custom op boundary for prepared PCIeWireMxfp8RSAG."""

from __future__ import annotations

import torch

from b12x.preparation.types import Plan, plan_from_handle, require_prepared


@torch.library.custom_op(
    "b12x::pcie_wire_mxfp8_rsag",
    mutates_args=(
        "out_values",
        "out_scale_rows",
        "out_scale_mma",
        "residual_out",
    ),
)
def pcie_wire_mxfp8_rsag_op(
    plan_handle: int,
    inp: torch.Tensor,
    norm_weight: torch.Tensor,
    out_values: torch.Tensor,
    out_scale_rows: torch.Tensor | None,
    out_scale_mma: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    eps: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "comm.pcie", inp.device)
    state.runtime._run_prepared(
        state,
        inp,
        norm_weight,
        eps=eps,
        residual=residual,
        out_values=out_values,
        out_scale_rows=out_scale_rows,
        out_scale_mma=out_scale_mma,
        residual_out=residual_out,
    )


@pcie_wire_mxfp8_rsag_op.register_fake
def _pcie_wire_mxfp8_rsag_fake(
    plan_handle: int,
    inp: torch.Tensor,
    norm_weight: torch.Tensor,
    out_values: torch.Tensor,
    out_scale_rows: torch.Tensor | None,
    out_scale_mma: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    eps: float,
) -> None:
    if isinstance(plan_handle, int):
        plan = plan_from_handle(plan_handle)
        if not isinstance(plan, Plan) or plan.component_id != "comm.pcie":
            raise ValueError("pcie_wire_mxfp8_rsag requires a comm.pcie Plan")
        if plan._prepared is not None and plan._prepared.closed:
            raise RuntimeError("pcie_wire_mxfp8_rsag plan has been closed")


def run_wire_mxfp8_rsag(
    plan: Plan,
    inp: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    out_values: torch.Tensor,
    out_scale_rows: torch.Tensor | None = None,
    out_scale_mma: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> None:
    """Execute a prepared PCIeWireMxfp8RSAG plan through its AOT custom op."""
    pcie_wire_mxfp8_rsag_op(
        plan.handle,
        inp,
        norm_weight,
        out_values,
        out_scale_rows,
        out_scale_mma,
        residual,
        residual_out,
        float(eps),
    )
