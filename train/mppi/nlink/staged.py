"""Staged equilibrium climbing wrapper around NLinkMPPI.

For hard high-link equilibria (e.g. UUUU, UUUUU, UUUUUU), swinging all links up
simultaneously from a hang requires exponentially many samples. StagedMPPI
climbs through an ordered chain of easier intermediate equilibria (e.g.
DDUU -> UDUU -> UUUU) and advances each plant to the next stage once it settles
near the current waypoint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mppi.nlink.costs import pack
from mppi.nlink.mppi import NLinkMPPI, NLinkMPPIConfig
from mppi.nlink.plant import NLinkPlant


def default_stages(goal: str) -> list[str]:
    """Build a bottom-up / tip-first stage sequence ending at `goal`.

    Links closer to the tip (higher index) are gentler to balance first (lower
    open-loop divergence rate). For example:
      UUUU   -> [DDUU, UDUU, UUUU]
      UUUUU  -> [DDDUU, DDUUU, UDUUU, UUUUU]
      UUUUUU -> [DDDDUU, DDDUUU, DDUUUU, UDUUUU, UUUUUU]
    For goals with <= 2 links up, returns [goal] (no staging needed).
    """
    n = len(goal)
    up_idx = [i for i, ch in enumerate(goal) if ch == "U"]
    if len(up_idx) <= 2:
        return [goal]
    stages: list[str] = []
    # Start with the 2 outermost U links, then add remaining U links one at a time.
    active = set(up_idx[-2:])
    stages.append("".join("U" if i in active else "D" for i in range(n)))
    for idx in reversed(up_idx[:-2]):
        active.add(idx)
        stages.append("".join("U" if i in active else "D" for i in range(n)))
    if stages[-1] != goal:
        stages.append(goal)
    return stages


@dataclass
class StageConfig:
    # Angle-distance threshold sum(1 - cos e_i) and spin threshold sum(w^2) to advance stage.
    advance_d: float = 0.06
    advance_spin: float = 2.0
    # Hold at intermediate stage for this many steps before advancing (lets transients settle).
    settle_steps: int = 30


class StagedNLinkMPPI:
    """Runs a sequence of NLinkMPPI controllers, advancing per-plant on settle."""

    def __init__(
        self,
        plant: NLinkPlant,
        stages: list[str],
        cfg: NLinkMPPIConfig,
        device: str | torch.device,
        stage_cfg: StageConfig | None = None,
    ):
        self.plant = plant
        self.stages = list(stages)
        self.cfg = cfg
        self.device = torch.device(device)
        self.scfg = stage_cfg or StageConfig()
        self.ctrls: list[NLinkMPPI] = []
        for g in self.stages:
            pk = pack(plant, g, knot=cfg.knot, gate_in=cfg.gate_in, gate_out=cfg.gate_out)
            self.ctrls.append(NLinkMPPI(pk, plant.n, plant.force_limit, cfg, device))
        self.stage_idx: torch.Tensor | None = None
        self.settle_cnt: torch.Tensor | None = None
        self._tick = 0

    def reset(self, batch: int) -> None:
        self.stage_idx = torch.zeros(batch, dtype=torch.long, device=self.device)
        self.settle_cnt = torch.zeros(batch, dtype=torch.long, device=self.device)
        self._tick = 0
        for c in self.ctrls:
            c.reset(batch)

    @torch.no_grad()
    def act(self, states: torch.Tensor) -> torch.Tensor:
        s = states.to(self.device, torch.float32)
        b = s.shape[0]
        if self.stage_idx is None or self.stage_idx.shape[0] != b:
            self.reset(b)
        assert self.stage_idx is not None and self.settle_cnt is not None

        # Check stage advancement on knot boundaries.
        last = len(self.stages) - 1
        for si in range(last):
            mask = self.stage_idx == si
            if not mask.any():
                continue
            ctrl = self.ctrls[si]
            d = ctrl.distance(s[mask])
            spin = (s[mask, 3::2] ** 2).sum(-1)
            ok = (d < self.scfg.advance_d) & (spin < self.scfg.advance_spin)
            cnt = self.settle_cnt[mask]
            cnt = torch.where(ok, cnt + 1, torch.zeros_like(cnt))
            adv = cnt >= self.scfg.settle_steps
            if adv.any():
                idx = mask.nonzero(as_tuple=False).squeeze(-1)[adv]
                self.stage_idx[idx] = si + 1
                self.settle_cnt[idx] = 0
                # Clear next stage's feedforward plan for newly promoted plants.
                nxt = self.ctrls[si + 1]
                if nxt.uff is not None:
                    nxt.uff[idx] = 0.0
            self.settle_cnt[mask] = torch.where(adv, torch.zeros_like(cnt), cnt)

        # Compute action for each active stage's subset.
        u_out = torch.zeros(b, device=self.device, dtype=torch.float32)
        for si, ctrl in enumerate(self.ctrls):
            mask = self.stage_idx == si
            if not mask.any():
                continue
            idx = mask.nonzero(as_tuple=False).squeeze(-1)
            if self._tick % self.cfg.knot == 0:
                if self._tick > 0 and ctrl.uff is not None:
                    ctrl.uff[idx] = torch.cat(
                        (ctrl.uff[idx, 1:], torch.zeros_like(ctrl.uff[idx, -1:])), dim=1
                    )
                sub_u = ctrl.optimize(s[idx], ctrl.uff[idx])
                ctrl.uff[idx] = sub_u
            u_out[idx] = (ctrl.anchor(s[idx]) + ctrl.uff[idx, 0]).clamp(-ctrl.fmax, ctrl.fmax)
        self._tick += 1
        return u_out


def main() -> int:
    import argparse
    import time
    from mppi.nlink.plant import step
    from mppi.nlink.sweep import starts_for, swing_metrics

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--goal", default="")
    ap.add_argument("--stages", default="", help="comma-separated stage chain, else default_stages(goal)")
    ap.add_argument("--samples", type=int, default=32768)
    ap.add_argument("--horizon", type=float, default=1.25)
    ap.add_argument("--knot", type=int, default=4)
    ap.add_argument("--force", type=float, default=40.0)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--swing-s", type=float, default=25.0)
    ap.add_argument("--hold-s", type=float, default=6.0)
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    goal = args.goal or ("U" * args.n)
    stages = [x.strip() for x in args.stages.split(",") if x.strip()] if args.stages else default_stages(goal)
    p = NLinkPlant.load(args.n, force_limit=args.force)
    n_knots = max(2, round(args.horizon / (args.knot * p.dt)))
    sigma = 8.0 * args.force / 40.0
    cfg = NLinkMPPIConfig(
        n_samples=args.samples, n_knots=n_knots, knot=args.knot,
        sigma=sigma, sigma_wide=sigma * 25.0 / 8.0, backend=args.backend, seed=args.seed,
    )
    device = "cuda" if (args.backend == "cuda" and torch.cuda.is_available()) else "cpu"
    ctrl = StagedNLinkMPPI(p, stages, cfg, device)
    gen = torch.Generator().manual_seed(args.seed)
    s = starts_for(goal, p, args.episodes, gen).to(device)
    ctrl.reset(args.episodes)
    swing, hold = round(args.swing_s / p.dt), round(args.hold_s / p.dt)
    out = [s.cpu()]
    t0 = time.time()
    for _ in range(swing + hold):
        u = ctrl.act(s).double()
        s = step(p, s, u)
        out.append(s.cpu())
    wall = time.time() - t0
    m = swing_metrics(goal, torch.stack(out), p, hold)
    reached = ctrl.stage_idx.cpu().tolist()
    print(
        f"n={args.n} K={args.samples} stages={'->'.join(stages)}: "
        f"swing-up {m['swing_success']:.0%} (enter {m['swing_enter']:.0%}, fell {m['swing_fell']:.0%}, "
        f"oob {m['swing_oob']:.0%}, med {m['swing_median_enter_s']:.1f}s, min_err {m['min_final_err']:.2f}) "
        f"final_stage={reached} | {wall:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
