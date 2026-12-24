"""On-device verification and sampling (static shapes, CUDA-graph capturable, also runs on CPU for tests).

block_verify implements block verification (Sun et al. 2024, arXiv 2403.10444) exactly as the reference sampler
(vLLM fork rejection_sampler_utils.py, see docs/reference_algorithm.md 5.4):
  w_0 = 1, w_i = min(1, w_{i-1} P_{i-1}(X_i) / Q_{i-1}(X_i))
  h_i = S_i / (S_i + 1 - w_i), S_i = sum_x max(w_i P_i(x) - Q_i(x), 0)   (i < g);   h_g = w_g
  tau = max{i : eta_i <= h_i} (0 if none)
  Y ~ P_g if tau = g, else normalize(max(w_tau P_tau - Q_tau, 0))
"""

from __future__ import annotations

import torch


def gumbel_argmax(logits: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
    """Sample index ~ softmax(logits) along the last dim via Gumbel-max. Returns int64 [..., 1]."""
    if u is None:
        u = torch.rand(logits.shape, device=logits.device, dtype=torch.float32)
    u = u.clamp(1e-20, 1.0)
    return torch.argmax(logits - torch.log(-torch.log(u)), -1, keepdim=True)


def block_verify(target_logits: torch.Tensor, draft_logits: torch.Tensor, drafts: torch.Tensor, temperature: float,
                 eta: torch.Tensor | None = None, u: torch.Tensor | None = None):
    """target_logits [g+1, V] (row j = target for the token after draft j), draft_logits [g, V] (pre-temperature,
    already divided by the draft temperature scale), drafts int64 [g]. Returns (tau int64 [1], Y int64 [1])."""
    g, V = draft_logits.shape
    dev = target_logits.device
    if temperature == 0.0:
        tgt = target_logits.argmax(-1)
        tau = torch.cumprod((drafts == tgt[:g]).long(), 0).sum(0, keepdim=True)
        return tau, tgt.gather(0, tau)
    Pt = torch.softmax(target_logits.float() / temperature, -1)
    Qd = torch.softmax(draft_logits.float() / temperature, -1)
    idx = drafts.view(-1, 1)
    r = Pt[:g].gather(1, idx)[:, 0] / Qd.gather(1, idx)[:, 0].clamp_min(1e-30)
    ws = [torch.ones(1, device=dev)]
    for i in range(g):
        ws.append(torch.clamp(ws[-1] * r[i:i + 1], max=1.0))
    w = torch.cat(ws)                                                   # w_0..w_g
    S = torch.clamp(w[1:g, None] * Pt[1:g] - Qd[1:g], min=0).sum(-1)    # S_1..S_{g-1}
    den = S + 1.0 - w[1:g]
    h = torch.where(den > 0, S / den.clamp_min(1e-30), torch.ones_like(S))
    h = torch.cat([h, w[g:]])                                           # h_1..h_g
    if eta is None:
        eta = torch.rand(g, device=dev)
    ok = (eta <= h).long() * torch.arange(1, g + 1, device=dev)
    tau = ok.max(0, keepdim=True).values
    Qpad = torch.cat([Qd, torch.zeros(1, V, device=dev)])
    dist = torch.clamp(w.gather(0, tau) * Pt.index_select(0, tau)[0] - Qpad.index_select(0, tau)[0], min=0)
    dist = torch.where(dist.sum() > 0, dist, Pt.index_select(0, tau)[0])
    Y = gumbel_argmax(torch.log(dist), u)
    return tau, Y
