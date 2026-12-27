# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, AOT tracing, and SM120 GPU PreparationSession tests for the SM120 fusion trio (#372/#377/#382) and PCIeWireMxfp8RSAG."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import b12x
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.preparation import PreparationSession, PreparedCall


def _requires_sm12x() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cap = torch.cuda.get_device_capability()
    if cap not in ((12, 0), (12, 1)):
        pytest.skip(f"SM120/SM121 required, got SM{cap[0]}{cap[1]}")


def test_bundle_restore_tolerates_unannotated_aot_placeholders() -> None:
    from b12x._lib.compile_plan import program_keys
    from b12x.attention._fused_rope_fp8_kv_write import (
        _restore_fused_rope_fp8_kv_write_bundle,
    )
    from b12x.quantization.nvfp4._fused_gated_rmsnorm_nvfp4 import (
        _restore_fused_gated_rmsnorm_nvfp4_bundle,
    )

    class _UnavailablePlaceholder:
        pass

    ph = _UnavailablePlaceholder()
    b_gated = _restore_fused_gated_rmsnorm_nvfp4_bundle(
        (ph,),
        {
            "max_m": 128,
            "num_heads": 16,
            "head_dim": 128,
            "gate_activation": "silu",
            "norm_before_gate": True,
            "weight_per_head": False,
            "weight_dtype": "bfloat16",
            "round_normalized": False,
            "bf16_weight": False,
            "has_weight_offset": False,
            "scale_layout": "swizzled_128x4",
            "emit_normed": False,
            "dynamic_global_scale": False,
            "per_row_global_scale": False,
            "has_live_rows": False,
            "fp64_norm": False,
            "fast_math": False,
            "use_pdl": True,
            "device_ordinal": 0,
        },
    )
    assert b_gated.programs == (ph,)
    assert getattr(b_gated, "__b12x_programs__", None) is None

    b_rope = _restore_fused_rope_fp8_kv_write_bundle(
        (ph,),
        {
            "max_tokens": 128,
            "num_q_heads": 8,
            "num_kv_heads": 2,
            "head_dim_k": 128,
            "head_dim_v": 128,
            "page_size": 16,
            "rotary_dim": 128,
            "rope_style": "neox",
            "kv_dtype": "float8_e4m3fn",
            "has_q_norm": True,
            "has_k_norm": True,
            "has_v_norm": False,
            "q_norm_weight_dtype": "bfloat16",
            "k_norm_weight_dtype": "bfloat16",
            "emit_q_bf16": True,
            "emit_q_fp8": False,
            "emit_k_bf16": False,
            "emit_v_bf16": False,
            "positions_i64": True,
            "slot_mapping_i64": True,
            "fp64_norm": False,
            "use_pdl": True,
            "device_ordinal": 0,
        },
    )
    assert b_rope.programs == (ph,)
    assert getattr(b_rope, "__b12x_programs__", None) is None

    b_gated_mock = _restore_fused_gated_rmsnorm_nvfp4_bundle(
        (lambda *a, **k: None,),
        {
            "max_m": 128,
            "num_heads": 16,
            "head_dim": 128,
            "gate_activation": "silu",
            "norm_before_gate": True,
            "weight_per_head": False,
            "weight_dtype": "bfloat16",
            "round_normalized": False,
            "bf16_weight": False,
            "has_weight_offset": False,
            "scale_layout": "swizzled_128x4",
            "emit_normed": False,
            "dynamic_global_scale": False,
            "per_row_global_scale": False,
            "has_live_rows": False,
            "fp64_norm": False,
            "fast_math": False,
            "use_pdl": True,
            "device_ordinal": 0,
        },
    )
    assert program_keys(b_gated_mock) == ()


def test_fusion_trio_and_wire_mxfp8_registry_and_pdl_cpu(monkeypatch) -> None:
    assert "attention.fused_rope_fp8_kv" in b12x._OPS
    assert (
        b12x.find_op("attention.fused_rope_fp8_kv").qualname
        == "attention.fused_rope_fp8_kv"
    )

    from b12x.attention import fused_rope_fp8_kv
    from b12x.comm import pcie
    from b12x.quantization import mxfp8, nvfp4

    assert mxfp8.SUPPORTS_FUSED_RMSNORM_MXFP8 is True
    assert nvfp4.SUPPORTS_FUSED_GATED_RMSNORM_NVFP4 is True
    assert fused_rope_fp8_kv.SUPPORTS_FUSED_ROPE_FP8_KV is True
    assert pcie.SUPPORTS_WIRE_MXFP8_RSAG is True
    assert callable(pcie.run_wire_mxfp8_rsag)

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    monkeypatch.delenv("B12X_FUSED_RMSNORM_MXFP8_PDL", raising=False)
    p_rms_off = mxfp8.plan_fused_rmsnorm(
        mxfp8.FusedRmsNormCaps(device="cuda:0", k=2048)
    )
    p_gated_off = nvfp4.plan_fused_gated_rmsnorm(
        nvfp4.FusedGatedRmsNormCaps(
            device="cuda:0", max_m=128, num_heads=16, head_dim=128
        )
    )
    p_rope_off = fused_rope_fp8_kv.plan(
        fused_rope_fp8_kv.Caps(
            device="cuda:0",
            max_tokens=128,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim_k=128,
        )
    )
    assert p_rms_off.query.use_pdl is False
    assert p_gated_off.query.use_pdl is False
    assert p_rope_off.query.use_pdl is False

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    p_rms_on = mxfp8.plan_fused_rmsnorm(mxfp8.FusedRmsNormCaps(device="cuda:0", k=2048))
    p_gated_on = nvfp4.plan_fused_gated_rmsnorm(
        nvfp4.FusedGatedRmsNormCaps(
            device="cuda:0", max_m=128, num_heads=16, head_dim=128
        )
    )
    p_rope_on = fused_rope_fp8_kv.plan(
        fused_rope_fp8_kv.Caps(
            device="cuda:0",
            max_tokens=128,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim_k=128,
        )
    )
    assert p_rms_on.query.use_pdl is True
    assert p_gated_on.query.use_pdl is True
    assert p_rope_on.query.use_pdl is True

    # Fake-op registration checks for all four custom ops (no GPU required).
    assert hasattr(torch.ops.b12x, "fused_rmsnorm_mxfp8")
    assert hasattr(torch.ops.b12x, "fused_gated_rmsnorm_nvfp4")
    assert hasattr(torch.ops.b12x, "fused_rope_fp8_kv_write")
    assert hasattr(torch.ops.b12x, "pcie_wire_mxfp8_rsag")

    # PCIeWireMxfp8RSAG CPU metadata query + owner_plan contract.
    from b12x.comm.pcie._tuning import SURFACES

    assert "WireMxfp8RSAG.rs_rmsnorm_mxfp8_ag" in SURFACES


def test_sm120_fusion_trio_prepared_compile_and_parity_gpu() -> None:
    _requires_sm12x()
    device = torch.device("cuda", torch.cuda.current_device())

    from b12x.attention import fused_rope_fp8_kv
    from b12x.quantization import mxfp8, nvfp4

    # 1. Fused RMSNorm + MXFP8 (#372)
    m, k = 64, 2048
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    residual = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((k,), dtype=torch.bfloat16, device=device)
    residual_out = torch.empty_like(x)
    normed_out = torch.empty_like(x)
    q_out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    scale_shape = mxfp8.mxfp8_scale_shape(m, k, scale_layout="swizzled_128x4")
    scale_out = torch.empty(scale_shape, dtype=torch.uint8, device=device)
    scale_rows_out = torch.empty((m, k // 32), dtype=torch.uint8, device=device)

    p_rms = mxfp8.plan_fused_rmsnorm(
        mxfp8.FusedRmsNormCaps(
            device=device,
            k=k,
            act_dtype="bfloat16",
            weight_dtype="bfloat16",
            scale_layout="swizzled_128x4",
            fuse_residual=True,
            emit_normed=True,
            emit_scale_rows=True,
        )
    )

    # 2. Fused Gated RMSNorm + NVFP4 (#377)
    gm, gheads, gdim = 32, 16, 128
    ghidden = torch.randn((gm, gheads, gdim), dtype=torch.bfloat16, device=device)
    ggate = torch.randn((gm, gheads, gdim), dtype=torch.bfloat16, device=device)
    gweight = torch.randn((gdim,), dtype=torch.bfloat16, device=device)
    gfp4 = torch.empty((gm, gheads * gdim // 2), dtype=torch.uint8, device=device)
    gsf_shape = nvfp4.fused_gated_rmsnorm_nvfp4_scale_shape(gm, gheads, gdim)
    gscale = torch.empty(gsf_shape, dtype=torch.uint8, device=device)
    ggs = torch.tensor([1.0], dtype=torch.float32, device=device)
    glive = torch.tensor([gm], dtype=torch.int32, device=device)

    p_gated = nvfp4.plan_fused_gated_rmsnorm(
        nvfp4.FusedGatedRmsNormCaps(
            device=device,
            max_m=gm,
            num_heads=gheads,
            head_dim=gdim,
            gate_activation="silu",
            norm_before_gate=True,
            weight_per_head=False,
            weight_dtype="bfloat16",
            has_live_rows=True,
        )
    )

    # 3. Fused QK(V)-Norm + RoPE + FP8-Q + Paged FP8 KV Write (#382)
    rt, rhq, rhkv, rdk, rdv, rps = 16, 8, 2, 128, 128, 16
    rq = torch.randn((rt, rhq, rdk), dtype=torch.bfloat16, device=device)
    rk = torch.randn((rt, rhkv, rdk), dtype=torch.bfloat16, device=device)
    rv = torch.randn((rt, rhkv, rdv), dtype=torch.bfloat16, device=device)
    rq_out = torch.empty_like(rq)
    rq_fp8 = torch.empty((rt, rhq, rdk), dtype=torch.float8_e4m3fn, device=device)
    rk_cache = torch.zeros(
        (4, rps, rhkv, rdk), dtype=torch.float8_e4m3fn, device=device
    )
    rv_cache = torch.zeros(
        (4, rps, rhkv, rdv), dtype=torch.float8_e4m3fn, device=device
    )
    rq_w = torch.randn((rdk,), dtype=torch.bfloat16, device=device)
    rk_w = torch.randn((rdk,), dtype=torch.bfloat16, device=device)
    rcos_sin = torch.randn((64, rdk), dtype=torch.float32, device=device)
    rpos = torch.arange(rt, dtype=torch.int64, device=device)
    rslots = torch.arange(rt, dtype=torch.int64, device=device)
    rq_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    rk_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    rv_scale = torch.tensor([1.0], dtype=torch.float32, device=device)

    p_rope = fused_rope_fp8_kv.plan(
        fused_rope_fp8_kv.Caps(
            device=device,
            max_tokens=rt,
            num_q_heads=rhq,
            num_kv_heads=rhkv,
            head_dim_k=rdk,
            head_dim_v=rdv,
            page_size=rps,
            rotary_dim=rdk,
            rope_style="neox",
            kv_dtype="float8_e4m3fn",
            has_q_norm=True,
            has_k_norm=True,
            has_v_norm=True,
            q_norm_weight_dtype="bfloat16",
            k_norm_weight_dtype="bfloat16",
            emit_q_bf16=True,
            emit_q_fp8=True,
            positions_i64=True,
            slot_mapping_i64=True,
        )
    )

    with PreparationSession(device=device) as session:
        session.prepare(
            (
                p_rms.request(
                    name="rms_mxfp8",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            x,
                            weight,
                            q_out,
                            scale_out,
                            residual=residual,
                            residual_out=residual_out,
                            normed_out=normed_out,
                            scale_rows_out=scale_rows_out,
                            eps=1e-6,
                            weight_offset=1.0,
                        )
                    ),
                ),
                p_gated.request(
                    name="gated_nvfp4",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            ghidden,
                            ggate,
                            gweight,
                            gfp4,
                            gscale,
                            global_scale=ggs,
                            live_rows=glive,
                            eps=1e-6,
                        )
                    ),
                ),
                p_rope.request(
                    name="rope_fp8_kv",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            q=rq,
                            k=rk,
                            v=rv,
                            k_cache=rk_cache,
                            v_cache=rv_cache,
                            slot_mapping=rslots,
                            q_out=rq_out,
                            q_fp8_out=rq_fp8,
                            q_norm_weight=rq_w,
                            k_norm_weight=rk_w,
                            cos_sin_cache=rcos_sin,
                            positions=rpos,
                            q_scale=rq_scale,
                            k_scale=rk_scale,
                            v_scale=rv_scale,
                            eps=1e-6,
                            weight_offset=1.0,
                        )
                    ),
                ),
            )
        )

        def _compiled_step(
            x_,
            w_,
            res_,
            q_o_,
            s_o_,
            r_o_,
            n_o_,
            sr_o_,
            gh_,
            gg_,
            gw_,
            gfp4_,
            gsf_,
            ggs_,
            glive_,
            rq_,
            rk_,
            rv_,
            rkc_,
            rvc_,
            rsl_,
            rqo_,
            rqf_,
            rqw_,
            rkw_,
            rcs_,
            rpos_,
            rqs_,
            rks_,
            rvs_,
        ):
            mxfp8.run_fused_rmsnorm(
                plan=p_rms,
                x=x_,
                weight=w_,
                q_out=q_o_,
                scale_out=s_o_,
                residual=res_,
                residual_out=r_o_,
                normed_out=n_o_,
                scale_rows_out=sr_o_,
                eps=1e-6,
                weight_offset=1.0,
            )
            nvfp4.run_fused_gated_rmsnorm(
                plan=p_gated,
                hidden=gh_,
                gate=gg_,
                weight=gw_,
                fp4_out=gfp4_,
                scale_out=gsf_,
                global_scale=ggs_,
                live_rows=glive_,
                eps=1e-6,
            )
            fused_rope_fp8_kv.run(
                p_rope,
                q=rq_,
                k=rk_,
                v=rv_,
                k_cache=rkc_,
                v_cache=rvc_,
                slot_mapping=rsl_,
                q_out=rqo_,
                q_fp8_out=rqf_,
                q_norm_weight=rqw_,
                k_norm_weight=rkw_,
                cos_sin_cache=rcs_,
                positions=rpos_,
                q_scale=rqs_,
                k_scale=rks_,
                v_scale=rvs_,
                eps=1e-6,
                weight_offset=1.0,
            )
            return q_o_, gfp4_, rqo_

        compiled = torch.compile(_compiled_step, fullgraph=True)

        # Execute under kernel_resolution_guard() to confirm zero runtime resolution/compile.
        with kernel_resolution_guard():
            compiled(
                x,
                weight,
                residual,
                q_out,
                scale_out,
                residual_out,
                normed_out,
                scale_rows_out,
                ghidden,
                ggate,
                gweight,
                gfp4,
                gscale,
                ggs,
                glive,
                rq,
                rk,
                rv,
                rk_cache,
                rv_cache,
                rslots,
                rq_out,
                rq_fp8,
                rq_w,
                rk_w,
                rcos_sin,
                rpos,
                rq_scale,
                rk_scale,
                rv_scale,
            )
        torch.cuda.synchronize(device)

    # Bit-exact parity against direct kernel entry points.
    ref_rms = mxfp8.fused_rmsnorm_mxfp8(
        x,
        weight,
        residual=residual,
        eps=1e-6,
        weight_offset=1.0,
        emit_normed=True,
        emit_scale_rows=True,
    )
    torch.testing.assert_close(q_out.view(torch.uint8), ref_rms.q_out.view(torch.uint8))
    torch.testing.assert_close(scale_out, ref_rms.scale_out)
    torch.testing.assert_close(residual_out, ref_rms.residual_out)
    torch.testing.assert_close(normed_out, ref_rms.normed_out)
    torch.testing.assert_close(scale_rows_out, ref_rms.scale_rows_out)

    ref_gfp4 = torch.empty_like(gfp4)
    ref_gscale = torch.empty_like(gscale)
    nvfp4.launch_fused_gated_rmsnorm_nvfp4(
        ghidden,
        ggate,
        gweight,
        ref_gfp4,
        ref_gscale,
        global_scale=ggs,
        live_rows=glive,
        eps=1e-6,
    )
    torch.testing.assert_close(gfp4, ref_gfp4)
    torch.testing.assert_close(gscale, ref_gscale)

    ref_rq_out = torch.empty_like(rq_out)
    ref_rq_fp8 = torch.empty_like(rq_fp8)
    ref_rk_cache = torch.zeros_like(rk_cache)
    ref_rv_cache = torch.zeros_like(rv_cache)
    fused_rope_fp8_kv.launch_fused_rope_fp8_kv_write(
        rq,
        rk,
        rv,
        ref_rk_cache,
        ref_rv_cache,
        rslots,
        q_out=ref_rq_out,
        q_fp8_out=ref_rq_fp8,
        q_norm_weight=rq_w,
        k_norm_weight=rk_w,
        v_norm=True,
        cos_sin_cache=rcos_sin,
        positions=rpos,
        q_scale=rq_scale,
        k_scale=rk_scale,
        v_scale=rv_scale,
        eps=1e-6,
        weight_offset=1.0,
    )
    torch.testing.assert_close(rq_out, ref_rq_out)
    torch.testing.assert_close(rq_fp8.view(torch.uint8), ref_rq_fp8.view(torch.uint8))
    torch.testing.assert_close(
        rk_cache.view(torch.uint8), ref_rk_cache.view(torch.uint8)
    )
    torch.testing.assert_close(
        rv_cache.view(torch.uint8), ref_rv_cache.view(torch.uint8)
    )


def _wire_mxfp8_tp2_worker(rank: int, world_size: int, store_path: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    try:
        from b12x.comm import pcie

        rows, hidden = 16, 1024
        shard_rows = rows // world_size
        rt = pcie.WireMxfp8RSAG.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_rows=rows,
            row_elems=hidden,
            rs_wire="bf16",
        )
        try:
            torch.manual_seed(100 + rank)
            inp = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device)
            torch.manual_seed(999)
            norm_weight = torch.randn((hidden,), dtype=torch.bfloat16, device=device)
            torch.manual_seed(200 + rank)
            residual = torch.randn(
                (shard_rows, hidden), dtype=torch.bfloat16, device=device
            )
            residual_out = torch.empty_like(residual)
            out_values = torch.empty(
                (rows, hidden), dtype=torch.float8_e4m3fn, device=device
            )
            out_scale_rows = torch.empty(
                (rows, hidden // 32), dtype=torch.uint8, device=device
            )
            out_scale_mma = torch.empty(
                (pcie.scale_mma_num_bytes(rows, hidden),),
                dtype=torch.uint8,
                device=device,
            )

            plan = rt.plan(
                inp,
                norm_weight,
                residual=residual,
                out_values=out_values,
                out_scale_rows=out_scale_rows,
                out_scale_mma=out_scale_mma,
                residual_out=residual_out,
                write_scale_rows=True,
                write_scale_mma=True,
                zero_centered=False,
            )
            call_kwargs = dict(
                inp=inp,
                norm_weight=norm_weight,
                residual=residual,
                out_values=out_values,
                out_scale_rows=out_scale_rows,
                out_scale_mma=out_scale_mma,
                residual_out=residual_out,
                eps=1e-6,
            )

            def barrier(key, ranks) -> None:
                del key, ranks
                dist.barrier()

            with PreparationSession(
                device=device,
                autotune=False,
                compile_workers=1,
                collective_barrier=barrier,
            ) as session:
                session.prepare(
                    (
                        plan.request(
                            name="wire_mxfp8_rsag",
                            prepare_call=lambda st: pcie.owner_prepared_call(
                                st, **call_kwargs
                            ),
                            collective=pcie.owner_collective(rt, key="wire_mxfp8_rsag"),
                        ),
                    ),
                    coordinator=lambda state: (
                        state.ready_collectives[0].key
                        if state.ready_collectives
                        else None
                    ),
                )

                def _step(inp_, w_, res_, ov_, osr_, osm_, ro_):
                    pcie.run_wire_mxfp8_rsag(
                        plan,
                        inp_,
                        w_,
                        out_values=ov_,
                        out_scale_rows=osr_,
                        out_scale_mma=osm_,
                        residual=res_,
                        residual_out=ro_,
                        eps=1e-6,
                    )
                    return ov_, ro_

                compiled = torch.compile(_step, fullgraph=True)

                with kernel_resolution_guard():
                    compiled(
                        inp,
                        norm_weight,
                        residual,
                        out_values,
                        out_scale_rows,
                        out_scale_mma,
                        residual_out,
                    )
                torch.cuda.synchronize(device)

                # CUDA graph capture + replay under kernel_resolution_guard().
                g = torch.cuda.CUDAGraph()
                with rt.capture(), torch.cuda.graph(g), kernel_resolution_guard():
                    pcie.run_wire_mxfp8_rsag(
                        plan,
                        inp,
                        norm_weight,
                        out_values=out_values,
                        out_scale_rows=out_scale_rows,
                        out_scale_mma=out_scale_mma,
                        residual=residual,
                        residual_out=residual_out,
                        eps=1e-6,
                    )
                out_values.zero_()
                out_scale_rows.zero_()
                out_scale_mma.zero_()
                residual_out.zero_()
                g.replay()
                torch.cuda.synchronize(device)

            # Compare against torch reference gathered across both ranks.
            all_inps = [torch.empty_like(inp.cpu()) for _ in range(world_size)]
            all_res = [torch.empty_like(residual.cpu()) for _ in range(world_size)]
            dist.all_gather(all_inps, inp.cpu())
            dist.all_gather(all_res, residual.cpu())
            from b12x.comm.pcie.pcie_wire_mxfp8 import rs_rmsnorm_mxfp8_ag_reference

            ref_val, ref_sr, ref_sm, ref_ro = rs_rmsnorm_mxfp8_ag_reference(
                all_inps,
                norm_weight.cpu(),
                eps=1e-6,
                residuals=all_res,
            )
            torch.testing.assert_close(
                out_values.cpu().view(torch.uint8), ref_val.view(torch.uint8)
            )
            torch.testing.assert_close(out_scale_rows.cpu(), ref_sr)
            torch.testing.assert_close(out_scale_mma.cpu(), ref_sm)
            torch.testing.assert_close(residual_out.cpu(), ref_ro[rank])
            dist.barrier()
        finally:
            rt.close()
    finally:
        dist.destroy_process_group()


def test_sm120_wire_mxfp8_rsag_prepared_tp2_gpu(tmp_path) -> None:
    _requires_sm12x()
    if torch.cuda.device_count() < 2:
        pytest.skip("2 CUDA devices required for TP2 WireMxfp8RSAG test")
    store_path = str(tmp_path / "wire_mxfp8_tp2_store")
    mp.spawn(_wire_mxfp8_tp2_worker, args=(2, store_path), nprocs=2, join=True)
