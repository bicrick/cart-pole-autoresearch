"""Guided Importance Sampling proposals for n-link MPPI.

Replaces pure AR(1) Gaussian sampling around a single plan with a structured
mixture of:
  0. Exploitation: local AR(1) perturbations around the current plan U
  1. Wide exploration: wide AR(1) perturbations around U
  2. Elite archive: perturbations around top distinct shifted plans from prior replans
  3. Motion primitives (state-conditioned, cart-centering biased):
     - Resonant energy-pump sinusoids with arrival taper
     - 3-segment whip-and-brake (shove -> coast -> counter-brake) pulses
     - Energy-bleed / cart-centering braking profiles

All generation is batched in PyTorch with no Python per-sample loops, so it runs
fast on CPU, MPS, and CUDA and mirrors cleanly to WGSL/JS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class GuidedConfig:
    # Base mixture fractions when far from target (d >= 1.5).
    frac_fine: float = 0.20
    frac_local: float = 0.45
    frac_wide: float = 0.15
    frac_archive: float = 0.05
    # Remaining fraction (0.15) is split across the 3 primitive families,
    # and smoothly blended into fine/local refinement as the plant approaches the target.
    fine_sigma_scale: float = 0.35
    archive_size: int = 3
    archive_sigma_scale: float = 0.45
    prim_noise_scale: float = 0.25
    # Importance-sampling temperature for proposal-variance correction (0 = off).
    is_beta: float = 0.02


def _ar1(z: torch.Tensor, beta: float) -> torch.Tensor:
    """In-place-style AR(1) filter along the last dimension [..., T]."""
    scale = math.sqrt(max(1e-8, 1.0 - beta * beta))
    out = torch.empty_like(z)
    out[..., 0] = z[..., 0]
    for t in range(1, z.shape[-1]):
        out[..., t] = beta * out[..., t - 1] + scale * z[..., t]
    return out


class GuidedSampler:
    """State-conditioned mixture proposal + rolling elite archive for NLinkMPPI."""

    def __init__(
        self,
        n_links: int,
        n_knots: int,
        knot_dt: float,
        fmax: float,
        sigma: float,
        sigma_wide: float,
        noise_beta: float,
        e_target: float,
        links_m: torch.Tensor,
        links_l: torch.Tensor,
        targets: torch.Tensor,
        g: float,
        device: torch.device,
        gen: torch.Generator,
        cfg: GuidedConfig | None = None,
    ):
        self.n = n_links
        self.T = n_knots
        self.kdt = knot_dt
        self.fmax = float(fmax)
        self.sigma = float(sigma)
        self.sigma_wide = float(sigma_wide)
        self.beta = float(noise_beta)
        self.e_target = float(e_target)
        self.m = links_m.to(device=device, dtype=torch.float32)
        self.l = links_l.to(device=device, dtype=torch.float32)
        self.targets = targets.to(device=device, dtype=torch.float32)
        self.g = float(g)
        self.device = device
        self.gen = gen
        self.cfg = cfg or GuidedConfig()

        # Precomputed time grid [1, 1, T] in seconds and normalized [0, 1].
        t_sec = torch.arange(n_knots, device=device, dtype=torch.float32) * knot_dt
        self.t_sec = t_sec.view(1, 1, n_knots)
        self.t_norm = (torch.arange(n_knots, device=device, dtype=torch.float32) / max(1, n_knots - 1)).view(1, 1, n_knots)
        self.archive: torch.Tensor | None = None  # [B, M, T]

    def reset(self, batch: int) -> None:
        self.archive = torch.zeros(batch, self.cfg.archive_size, self.T, device=self.device)

    def shift(self) -> None:
        if self.archive is not None:
            self.archive = torch.cat(
                (self.archive[:, :, 1:], torch.zeros_like(self.archive[:, :, -1:])), dim=2
            )

    def _pole_energy(self, s0: torch.Tensor) -> torch.Tensor:
        """Current pole KE + PE in cart frame for states [B, 2 + 2n] -> [B]."""
        th = s0[:, 2::2]
        w = s0[:, 3::2]
        sn, cs = torch.sin(th), torch.cos(th)
        vx = torch.cumsum(self.l * cs * w, dim=-1)
        vy = torch.cumsum(-self.l * sn * w, dim=-1)
        y = torch.cumsum(self.l * cs, dim=-1)
        return (self.m * (0.5 * (vx * vx + vy * vy) + self.g * y)).sum(dim=-1)

    def _sinusoid_primitives(self, s0: torch.Tensor, k: int, e_ratio: torch.Tensor) -> torch.Tensor:
        """Resonant energy-pump sinusoids with arrival taper and cart-centering bias."""
        b = s0.shape[0]
        # Log-uniform frequencies in [0.4, 2.2] Hz covering 4-6 link chain modes.
        u_f = torch.rand(b, k, 1, device=self.device, generator=self.gen)
        freq = 0.4 * torch.pow(2.2 / 0.4, u_f)
        phase = torch.rand(b, k, 1, device=self.device, generator=self.gen) * (2.0 * math.pi)
        amp_u = torch.rand(b, k, 1, device=self.device, generator=self.gen)
        # Scale amplitude with energy deficit (stronger when low energy, gentler near target).
        e_scale = (1.15 - 0.55 * e_ratio.clamp(0.0, 1.5)).clamp(0.35, 1.0).view(b, 1, 1)
        amp = (0.30 + 0.70 * amp_u) * self.fmax * e_scale
        # Smooth taper over the last 30% of horizon so LQR can catch the arrival.
        taper = (1.0 - 0.65 * torch.clamp((self.t_norm - 0.65) / 0.35, 0.0, 1.0))
        x = s0[:, 0].view(b, 1, 1)
        xd = s0[:, 1].view(b, 1, 1)
        center_bias = (-6.0 * x - 1.5 * xd).clamp(-0.5 * self.fmax, 0.5 * self.fmax)
        base = amp * torch.sin(2.0 * math.pi * freq * self.t_sec + phase) * taper + center_bias
        noise = _ar1(torch.randn(b, k, self.T, device=self.device, generator=self.gen), self.beta)
        return base + (self.cfg.prim_noise_scale * self.sigma) * noise

    def _whip_brake_primitives(self, s0: torch.Tensor, k: int) -> torch.Tensor:
        """3-segment shove -> coast/mid -> counter-brake pulses."""
        b = s0.shape[0]
        t1 = 0.12 + 0.35 * torch.rand(b, k, 1, device=self.device, generator=self.gen)
        t2 = t1 + 0.15 + 0.35 * torch.rand(b, k, 1, device=self.device, generator=self.gen)
        t2 = t2.clamp(max=0.92)

        # Bias first shove away from the nearer track boundary so cart stays safe.
        x = s0[:, 0].view(b, 1, 1)
        rand_sign = torch.where(
            torch.rand(b, k, 1, device=self.device, generator=self.gen) < 0.5,
            torch.ones(b, k, 1, device=self.device),
            -torch.ones(b, k, 1, device=self.device),
        )
        safe_sign = torch.where(x.abs() > 1.0, -torch.sign(x), rand_sign)
        mag1 = (0.45 + 0.55 * torch.rand(b, k, 1, device=self.device, generator=self.gen)) * self.fmax
        a1 = safe_sign * mag1
        # Middle segment: coast or gentle transition.
        a2 = (torch.rand(b, k, 1, device=self.device, generator=self.gen) * 2.0 - 1.0) * (0.4 * self.fmax)
        # Final segment: counter-brake opposite to a1 to stall tip links into LQR basin.
        mag3 = (0.25 + 0.65 * torch.rand(b, k, 1, device=self.device, generator=self.gen)) * self.fmax
        a3 = -safe_sign * mag3

        tn = self.t_norm
        base = torch.where(tn < t1, a1, torch.where(tn < t2, a2, a3))
        noise = _ar1(torch.randn(b, k, self.T, device=self.device, generator=self.gen), self.beta)
        return base + (self.cfg.prim_noise_scale * self.sigma) * noise

    def _brake_center_primitives(self, s0: torch.Tensor, k: int) -> torch.Tensor:
        """Exponentially decaying cart-centering & velocity-bleed profiles."""
        b = s0.shape[0]
        x = s0[:, 0].view(b, 1, 1)
        xd = s0[:, 1].view(b, 1, 1)
        th_mean = s0[:, 2::2].mean(dim=-1).view(b, 1, 1)
        w_mean = s0[:, 3::2].mean(dim=-1).view(b, 1, 1)

        kx = 4.0 + 14.0 * torch.rand(b, k, 1, device=self.device, generator=self.gen)
        kxd = 1.5 + 8.0 * torch.rand(b, k, 1, device=self.device, generator=self.gen)
        kw = (torch.rand(b, k, 1, device=self.device, generator=self.gen) * 2.0 - 1.0) * 3.0
        tau = 0.15 + 0.65 * torch.rand(b, k, 1, device=self.device, generator=self.gen)
        decay = torch.exp(-self.t_sec / tau)
        u0 = (-kx * x - kxd * xd + kw * (torch.sin(th_mean) + 0.1 * w_mean)).clamp(-self.fmax, self.fmax)
        base = u0 * decay
        noise = _ar1(torch.randn(b, k, self.T, device=self.device, generator=self.gen), self.beta)
        return base + (0.35 * self.sigma) * noise

    def _distance(self, s0: torch.Tensor) -> torch.Tensor:
        return (1.0 - torch.cos(s0[:, 2::2] - self.targets)).sum(dim=-1)

    def sample(
        self,
        s0: torch.Tensor,
        U: torch.Tensor,
        k: int,
        lim: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate [B, K, T] proposals, [K] mode IDs, and [B, K] IS log-prior penalties."""
        b = s0.shape[0]
        if self.archive is None or self.archive.shape[0] != b:
            self.reset(b)

        c = self.cfg
        # Partition K samples cleanly (always >=1 for unperturbed U).
        k_fine = max(1, int(round(c.frac_fine * k)))
        k_local = max(2, int(round(c.frac_local * k)))
        k_wide = max(1, int(round(c.frac_wide * k)))
        k_arch = max(0, int(round(c.frac_archive * k)))
        k_prim = max(0, k - k_fine - k_local - k_wide - k_arch)
        if k_prim < 3 and k >= 16:
            k_prim = 3
            k_local = max(2, k - k_fine - k_wide - k_arch - k_prim)

        k_sin = k_prim // 3
        k_whip = k_prim // 3
        k_brk = k_prim - k_sin - k_whip

        # Per-plant proximity gate: near target (d < 0.8), repurpose open-loop
        # primitive slots into fine local refinement around U so we thread the
        # narrow LQR catch basin cleanly without wasting samples.
        dist = self._distance(s0)  # [B]
        near = (dist < 0.8).view(b, 1, 1)
        # Scale local sigma down smoothly as we approach the catch basin.
        prox_scale = (0.45 + 0.55 * (dist / 1.5).clamp(0.0, 1.0)).view(b, 1, 1)

        parts: list[torch.Tensor] = []
        mode_ids: list[torch.Tensor] = []
        is_penalties: list[torch.Tensor] = []

        # 0. Fine local exploitation around U (slot 0 is unperturbed U).
        z_fine = _ar1(torch.randn(b, k_fine, self.T, device=self.device, generator=self.gen), self.beta)
        z_fine[:, 0] = 0.0
        fine = U.unsqueeze(1) + (c.fine_sigma_scale * self.sigma) * prox_scale * z_fine
        parts.append(fine)
        mode_ids.append(torch.zeros(k_fine, dtype=torch.long, device=self.device))
        is_penalties.append(torch.zeros(b, k_fine, device=self.device))

        # 1. Standard local exploitation around U.
        z_loc = _ar1(torch.randn(b, k_local, self.T, device=self.device, generator=self.gen), self.beta)
        loc = U.unsqueeze(1) + self.sigma * prox_scale * z_loc
        parts.append(loc)
        mode_ids.append(torch.zeros(k_local, dtype=torch.long, device=self.device))
        is_penalties.append(torch.zeros(b, k_local, device=self.device))

        # 2. Wide exploration around U.
        z_wide = _ar1(torch.randn(b, k_wide, self.T, device=self.device, generator=self.gen), self.beta)
        wide = U.unsqueeze(1) + self.sigma_wide * prox_scale * z_wide
        parts.append(wide)
        mode_ids.append(torch.ones(k_wide, dtype=torch.long, device=self.device))
        is_penalties.append(c.is_beta * (z_wide * z_wide).mean(dim=-1))

        # 3. Elite archive perturbations (near target: fall back to fine U refinement).
        if k_arch > 0:
            m = self.archive.shape[1]
            idx = torch.arange(k_arch, device=self.device) % m
            base_arch = self.archive[:, idx, :]
            z_arch = _ar1(torch.randn(b, k_arch, self.T, device=self.device, generator=self.gen), self.beta)
            z_arch[:, : min(m, k_arch)] = 0.0
            arch = base_arch + (c.archive_sigma_scale * self.sigma) * z_arch
            arch_near = U.unsqueeze(1) + (c.fine_sigma_scale * self.sigma) * z_arch
            parts.append(torch.where(near, arch_near, arch))
            mode_ids.append(torch.full((k_arch,), 2, dtype=torch.long, device=self.device))
            is_penalties.append(torch.zeros(b, k_arch, device=self.device))

        # 4-6. State-conditioned motion primitives (far from target -> explore;
        # near target -> fine refinement around U so catch-basin accuracy stays sharp).
        if k_prim > 0:
            e_curr = self._pole_energy(s0)
            denom = max(1.0, abs(self.e_target))
            e_ratio = e_curr / denom
            if k_sin > 0:
                p_sin = self._sinusoid_primitives(s0, k_sin, e_ratio)
                z_fb = _ar1(torch.randn(b, k_sin, self.T, device=self.device, generator=self.gen), self.beta)
                parts.append(torch.where(near, U.unsqueeze(1) + (c.fine_sigma_scale * self.sigma) * z_fb, p_sin))
                mode_ids.append(torch.full((k_sin,), 3, dtype=torch.long, device=self.device))
                is_penalties.append(torch.zeros(b, k_sin, device=self.device))
            if k_whip > 0:
                p_whip = self._whip_brake_primitives(s0, k_whip)
                z_fb = _ar1(torch.randn(b, k_whip, self.T, device=self.device, generator=self.gen), self.beta)
                parts.append(torch.where(near, U.unsqueeze(1) + (0.6 * self.sigma) * z_fb, p_whip))
                mode_ids.append(torch.full((k_whip,), 4, dtype=torch.long, device=self.device))
                is_penalties.append(torch.zeros(b, k_whip, device=self.device))
            if k_brk > 0:
                p_brk = self._brake_center_primitives(s0, k_brk)
                z_fb = _ar1(torch.randn(b, k_brk, self.T, device=self.device, generator=self.gen), self.beta)
                parts.append(torch.where(near, U.unsqueeze(1) + (c.fine_sigma_scale * self.sigma) * z_fb, p_brk))
                mode_ids.append(torch.full((k_brk,), 5, dtype=torch.long, device=self.device))
                is_penalties.append(torch.zeros(b, k_brk, device=self.device))

        samples = torch.cat(parts, dim=1).clamp(-lim, lim)
        modes = torch.cat(mode_ids, dim=0)
        is_pen = torch.cat(is_penalties, dim=1)
        return samples, modes, is_pen

    def update_archive(self, samples: torch.Tensor, costs: torch.Tensor, modes: torch.Tensor) -> None:
        """Keep the best sample from each distinct mode (up to archive_size)."""
        if self.archive is None:
            return
        b = samples.shape[0]
        m = self.cfg.archive_size
        rows = torch.arange(b, device=self.device)
        # Pick the best sample overall, plus the best from distinct modes.
        chosen: list[torch.Tensor] = []
        # Always include global best.
        best_idx = costs.argmin(dim=1)
        chosen.append(samples[rows, best_idx])
        # Pick best from each primitive / exploration mode that exists.
        for mid in (3, 4, 5, 1, 2):
            if len(chosen) >= m:
                break
            mask = modes == mid
            if not mask.any():
                continue
            sub_costs = costs[:, mask]
            sub_samples = samples[:, mask, :]
            idx = sub_costs.argmin(dim=1)
            chosen.append(sub_samples[rows, idx])
        while len(chosen) < m:
            chosen.append(chosen[0])
        self.archive = torch.stack(chosen[:m], dim=1)
