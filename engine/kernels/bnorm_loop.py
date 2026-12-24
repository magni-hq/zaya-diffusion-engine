"""The post-MoE residual norm on persistent programs, for many rows (kernels/batched.py::_brnm_kernel has one program per
row and reloads the parameter vectors in each): every one of G programs keeps them in registers and walks rows p, p + G,
..., the next row's loads issued before the current row is computed. Same expressions (_brnm_row): bitwise identical."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from .batched import _brnm_row, _cgrow


@triton.jit
def _nrow(r, m, part_ptr, route_ptr, rw_ptr, src_ptr, rp, N: tl.constexpr):
    offs = tl.arange(0, N)
    p0 = tl.load(part_ptr + rp * N + offs, mask=m, other=0.0)
    res0 = tl.load(src_ptr + r * N + offs, mask=m, other=0.0)
    rt0 = tl.load(route_ptr + r, mask=m, other=16)
    w0 = tl.load(rw_ptr + r, mask=m, other=0.0)
    return p0, res0, rt0, w0


@triton.jit(do_not_specialize=['QC', 'M'])
def _brnm_loop_kernel(part_ptr, route_ptr, rw_ptr, res_ptr, hs_ptr, hb_ptr, rs_ptr, rb_ptr, w_ptr, out_ptr, inv_ptr, perm_ptr,
                      M, G: tl.constexpr, N: tl.constexpr, PDL: tl.constexpr, gm_ptr=None, sm_ptr=None, QC=0,
                      CG: tl.constexpr = False, SM: tl.constexpr = False, CC: tl.constexpr = 16):
    p = tl.program_id(0)
    offs = tl.arange(0, N)
    hb = tl.load(hb_ptr + offs).to(tl.float32)
    hs = tl.load(hs_ptr + offs).to(tl.float32)
    rb = tl.load(rb_ptr + offs).to(tl.float32)
    rsc = tl.load(rs_ptr + offs).to(tl.float32)
    wn = tl.load(w_ptr + offs).to(tl.float32)
    sm0 = wn
    if SM:
        sm0 = tl.load(sm_ptr + offs)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    pa = tl.maximum(tl.load(perm_ptr + p), 0)
    pb = tl.maximum(tl.load(perm_ptr + p + G, mask=p + G < M, other=0), 0)
    p0, res0, rt0, w0 = _nrow(p, p < M, part_ptr, route_ptr, rw_ptr, res_ptr, pa, N)
    gm = wn
    if CG:
        gm = _cgrow(gm_ptr, p, QC, N, offs, CC)
    for r in range(p, M, G):
        rn = r + G
        pc = tl.maximum(tl.load(perm_ptr + rn + G, mask=rn + G < M, other=0), 0)
        p1, res1, rt1, w1 = _nrow(rn, rn < M, part_ptr, route_ptr, rw_ptr, res_ptr, pb, N)
        gm1 = wn
        if CG:
            gm1 = tl.load(gm_ptr + ((rn - QC) % CC) * N + offs, mask=(rn >= QC) & (rn < M), other=0.0)
        sm = sm0
        if SM:
            sm = tl.where(r >= QC, sm0, 0.0)
        _brnm_row(r, p0.to(tl.float32), rt0, w0.to(tl.bfloat16).to(tl.float32), res0, hb, hs, rb, rsc, wn, res_ptr, out_ptr,
                  inv_ptr, N, False, None, None, 0, gm, sm, CG, SM)
        p0, res0, rt0, w0, gm, pb = p1, res1, rt1, w1, gm1, pc
