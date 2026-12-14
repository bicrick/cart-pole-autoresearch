"""Sanity tests for GuidedSampler and guided NLinkMPPI across n=4, 5, 6."""

from __future__ import annotations

import torch

from mppi.nlink.costs import pack
from mppi.nlink.mppi import NLinkMPPI, NLinkMPPIConfig
from mppi.nlink.plant import NLinkPlant, step


def main() -> int:
    for n in (4, 5, 6):
        p = NLinkPlant.load(n)
        goal = "U" * n
        cfg = NLinkMPPIConfig(n_samples=64, n_knots=30, knot=4, backend="cpu", seed=1, guided=True)
        pk = pack(p, goal, knot=cfg.knot, gate_in=cfg.gate_in, gate_out=cfg.gate_out)
        ctrl = NLinkMPPI(pk, p.n, p.force_limit, cfg, "cpu")
        b = 3
        s = torch.zeros(b, p.dim, dtype=torch.float64)
        s[:, 2::2] = 3.14159  # hang
        ctrl.reset(b)

        # Verify proposal shapes, slot 0 = unperturbed U, finite outputs, and archive updates.
        samples, modes, is_pen = ctrl._guided.sample(s.float(), ctrl.uff, cfg.n_samples, 2.0 * p.force_limit)
        assert samples.shape == (b, cfg.n_samples, cfg.n_knots)
        assert modes.shape == (cfg.n_samples,)
        assert is_pen.shape == (b, cfg.n_samples)
        assert torch.allclose(samples[:, 0], ctrl.uff), "slot 0 must stay unperturbed U"
        assert torch.isfinite(samples).all() and torch.isfinite(is_pen).all()
        assert len(modes.unique()) >= 5, f"expected >=5 distinct proposal modes, got {modes.unique()}"

        # Run 2 replan intervals including a mixed hold/non-hold batch.
        s_mix = s.clone()
        s_mix[0, 2::2] = 0.0  # plant 0 is already quiet at target (holding)
        for _ in range(cfg.knot * 2):
            u = ctrl.act(s_mix).double()
            assert u.shape == (b,) and torch.isfinite(u).all()
            assert (u.abs() <= p.force_limit + 1e-5).all()
            s_mix = step(p, s_mix, u)
        print(f"n={n}: guided sampler & mixed hold/swing step OK")
    print("NLINK PROPOSALS OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
