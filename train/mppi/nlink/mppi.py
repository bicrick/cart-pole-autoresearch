"""Batched MPPI for the n-link plant (the algorithm of ``mppi/mppi.py``).

B plants replan together, K samples each: AR(1)-colored noise around the
residual plan, rollout costs from the n-link kernel (CUDA f32 or CPU f64), an
ESS-targeted softmax, and the cheapest of the previous plan, the weighted mean
and the best sample. Plants quiet at the target replan with ``hold_samples``.
Noise, weights and plans stay in torch on ``device``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from mppi.nlink.costs import Packed

LAMBDAS = torch.logspace(-4, 0, 25)


@dataclass
class NLinkMPPIConfig:
    n_samples: int = 16384
    n_knots: int = 45
    knot: int = 4
    sigma: float = 8.0
    sigma_wide: float = 25.0
    wide_frac: float = 0.25
    noise_beta: float = 0.7
    ess: float = 32.0
    # MPPI passes per replan; each pass samples around the previous pass's plan.
    n_iters: int = 1
    gate_in: float = 0.02
    gate_out: float = 0.10
    hold_samples: int = 128
    hold_d: float = 0.01
    hold_spin: float = 0.5
    backend: str = "cuda"  # or "cpu"
    seed: int = 0
    # Guided importance sampling: mix motion primitives + elite archive with AR(1) noise.
    guided: bool = False
    # Annealed importance sampling (DIAL-MPPI): decay sigma across n_iters passes.
    anneal: bool = False
    anneal_start: float = 1.4
    anneal_decay: float = 0.45


class NLinkMPPI:
    def __init__(self, pk: Packed, n: int, force_limit: float, cfg: NLinkMPPIConfig, device: str | torch.device):
        self.cfg = cfg
        self.n = n
        self.fmax = float(force_limit)
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
        self.K = torch.tensor(pk.K, dtype=torch.float32, device=self.device)
        self.targets = torch.tensor(pk.links[4], dtype=torch.float32, device=self.device)
        self._pk = pk
        if cfg.backend == "cuda":
            f = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=self.device)
            self._dev = (f(pk.scal), f(pk.links), f(pk.K), f(pk.P))
        self.uff: torch.Tensor | None = None
        self._tick = 0
        self._guided = None
        if cfg.guided:
            from mppi.nlink.costs import IDX, ROW_L, ROW_M
            from mppi.nlink.proposals import GuidedSampler

            self._guided = GuidedSampler(
                n_links=n,
                n_knots=cfg.n_knots,
                knot_dt=float(cfg.knot * pk.scal[IDX["dt"]]),
                fmax=self.fmax,
                sigma=cfg.sigma,
                sigma_wide=cfg.sigma_wide,
                noise_beta=cfg.noise_beta,
                e_target=float(pk.scal[IDX["e_target"]]),
                links_m=torch.tensor(pk.links[ROW_M], dtype=torch.float32),
                links_l=torch.tensor(pk.links[ROW_L], dtype=torch.float32),
                targets=self.targets,
                g=float(pk.scal[IDX["g"]]),
                device=self.device,
                gen=self.gen,
            )

    # --- dynamics-side pieces (execution uses the true plant; these mirror the kernel)
    def errors(self, s: torch.Tensor) -> torch.Tensor:
        e = s.clone()
        e[:, 2::2] = torch.remainder(s[:, 2::2] - self.targets + math.pi, 2 * math.pi) - math.pi
        return e

    def distance(self, s: torch.Tensor) -> torch.Tensor:
        return (1 - torch.cos(s[:, 2::2] - self.targets)).sum(-1)

    def anchor(self, s: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        gate = ((c.gate_out - self.distance(s)) / (c.gate_out - c.gate_in)).clamp(0.0, 1.0)
        return -gate * (self.errors(s) * self.K).sum(-1)

    def holding(self, s: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        if not c.hold_samples:
            return torch.zeros(s.shape[0], dtype=torch.bool, device=s.device)
        return (self.distance(s) < c.hold_d) & ((s[:, 3::2] ** 2).sum(-1) < c.hold_spin)

    # --- sampling
    def rollout_costs(self, starts: torch.Tensor, plans: torch.Tensor, per_start: int) -> torch.Tensor:
        """starts [B, dim], plans [B * per_start, T] -> [B * per_start]."""
        pk = self._pk
        if self.cfg.backend == "cuda":
            from numba import cuda

            from mppi.nlink.kernel_cuda import rollout_costs

            st = starts.float().contiguous()
            pl = plans.float().contiguous()
            out = torch.empty(pl.shape[0], dtype=torch.float32, device=self.device)
            rollout_costs(*self._dev, cuda.as_cuda_array(st), cuda.as_cuda_array(pl), per_start,
                          cuda.as_cuda_array(out))
            cuda.synchronize()
            return out
        from mppi.nlink.kernel_cpu import rollout_costs

        out = rollout_costs(pk.scal, pk.links, pk.K, pk.P, starts.double().cpu().numpy(),
                            np.ascontiguousarray(plans.double().cpu().numpy()), per_start)
        return torch.from_numpy(out).float().to(self.device)

    def _noise(self, b: int, k: int, scale_mult: float = 1.0) -> torch.Tensor:
        c = self.cfg
        z = torch.randn(b, k, c.n_knots, device=self.device, generator=self.gen)
        scale = (1.0 - c.noise_beta ** 2) ** 0.5
        out = torch.empty_like(z)
        out[..., 0] = z[..., 0]
        for t in range(1, c.n_knots):
            out[..., t] = c.noise_beta * out[..., t - 1] + scale * z[..., t]
        sig = torch.full((k,), c.sigma * scale_mult, device=self.device)
        n_wide = int(round(c.wide_frac * k))
        if n_wide:
            sig[-n_wide:] = c.sigma_wide * scale_mult
        out = out * sig.view(1, -1, 1)
        out[:, 0] = 0.0
        return out

    def _weights(self, S: torch.Tensor) -> torch.Tensor:
        d = S - S.min(dim=1, keepdim=True).values
        ref = torch.quantile(d, 0.5, dim=1, keepdim=True).clamp_min(1e-6)
        lams = ref.unsqueeze(1) * LAMBDAS.to(S.device).view(1, -1, 1)
        w = torch.softmax(-d.unsqueeze(1) / lams, dim=-1)
        ess = 1.0 / (w * w).sum(-1)
        pick = (ess - self.cfg.ess).abs().argmin(dim=1)
        return w[torch.arange(S.shape[0], device=S.device), pick]

    def _mode_mean(self, samples: torch.Tensor, S: torch.Tensor, modes: torch.Tensor) -> torch.Tensor:
        """ESS-targeted weighted mean restricted to each plant's winning proposal mode."""
        b = samples.shape[0]
        rows = torch.arange(b, device=self.device)
        win_mode = modes[S.argmin(dim=1)]  # [B]
        mask = modes.unsqueeze(0) == win_mode.unsqueeze(1)  # [B, K]
        S_masked = S.masked_fill(~mask, 1e30)
        w_mode = self._weights(S_masked)
        w_mode = w_mode * mask.float()
        w_mode = w_mode / w_mode.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return (w_mode.unsqueeze(-1) * samples).sum(dim=1)

    def _optimize(self, s0: torch.Tensor, U: torch.Tensor, k: int, use_guided: bool = True) -> torch.Tensor:
        b = s0.shape[0]
        lim = 2.0 * self.fmax
        rows = torch.arange(b, device=self.device)
        guided = self._guided if (use_guided and self._guided is not None) else None
        for it in range(self.cfg.n_iters):
            mult = (self.cfg.anneal_start * (self.cfg.anneal_decay ** it)) if self.cfg.anneal else 1.0
            if guided is not None:
                samples, modes, is_pen = guided.sample(s0, U, k, lim)
                S = self.rollout_costs(s0, samples.reshape(b * k, -1), k).view(b, k)
                S_is = S + is_pen
                w = self._weights(S_is)
                mean_global = (w.unsqueeze(-1) * samples).sum(1)
                mean_mode = self._mode_mean(samples, S_is, modes)
                best = samples[rows, S.argmin(1)]
                cand = torch.stack((mean_global, mean_mode, best), 1)
                Sc = self.rollout_costs(s0, cand.reshape(b * 3, -1), 3).view(b, 3)
                guided.update_archive(samples, S, modes)
            else:
                samples = (U.unsqueeze(1) + self._noise(b, k, scale_mult=mult)).clamp(-lim, lim)
                S = self.rollout_costs(s0, samples.reshape(b * k, -1), k).view(b, k)
                w = self._weights(S)
                mean = (w.unsqueeze(-1) * samples).sum(1)
                best = samples[rows, S.argmin(1)]
                cand = torch.stack((mean, best), 1)
                Sc = self.rollout_costs(s0, cand.reshape(b * 2, -1), 2).view(b, 2)
            # samples[:, 0] is the unperturbed plan U.
            pick = torch.cat((S[:, :1], Sc), 1).argmin(1)
            new = cand[rows, (pick - 1).clamp_min(0)]
            U = torch.where((pick == 0).unsqueeze(1), U, new)
        return U

    def optimize(self, s0: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        hold = self.holding(s0)
        if not hold.any():
            return self._optimize(s0, U, self.cfg.n_samples, use_guided=True)
        out = U.clone()
        out[hold] = self._optimize(s0[hold], U[hold], self.cfg.hold_samples, use_guided=False)
        if (~hold).any():
            # Slice archive for non-holding subset if guided is active.
            if self._guided is not None and self._guided.archive is not None:
                full_arch = self._guided.archive
                self._guided.archive = full_arch[~hold]
                out[~hold] = self._optimize(s0[~hold], U[~hold], self.cfg.n_samples, use_guided=True)
                full_arch[~hold] = self._guided.archive
                self._guided.archive = full_arch
            else:
                out[~hold] = self._optimize(s0[~hold], U[~hold], self.cfg.n_samples, use_guided=True)
        return out

    # --- episode interface
    def reset(self, batch: int) -> None:
        self.uff = torch.zeros(batch, self.cfg.n_knots, device=self.device)
        self._tick = 0
        if self._guided is not None:
            self._guided.reset(batch)

    @torch.no_grad()
    def act(self, states: torch.Tensor) -> torch.Tensor:
        s = states.to(self.device, torch.float32)
        if self.uff is None or self.uff.shape[0] != s.shape[0]:
            self.reset(s.shape[0])
        if self._tick % self.cfg.knot == 0:
            if self._tick > 0:
                self.uff = torch.cat((self.uff[:, 1:], torch.zeros_like(self.uff[:, -1:])), 1)
                if self._guided is not None:
                    self._guided.shift()
            self.uff = self.optimize(s, self.uff)
        self._tick += 1
        return (self.anchor(s) + self.uff[:, 0]).clamp(-self.fmax, self.fmax)
