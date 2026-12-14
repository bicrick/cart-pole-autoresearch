"""Learned multi-mode Proposal Prior for Guided Importance Sampling in n-link MPPI.

Why a multi-mode proposal prior instead of direct policy distillation (DAgger):
  Earlier DAgger experiments failed because the MPPI teacher is multimodal:
  the same state can have two valid swing-up plans ~22 N apart, so standard MSE
  averages them into a useless 0 N command.

  With a Best-of-M (Multiple-Choice Learning) MLP, M output heads specialize in
  distinct candidate knot plans `u_ff` [M, n_knots]. At control time, MPPI
  evaluates all M proposed plans (plus local AR(1) perturbations around them)
  using the exact rollout kernel, letting MPPI pick and refine the best mode.

CLI:
  # 1. Collect successful teacher trajectories on GPU:
  python -m mppi.nlink.prior collect --n 4 --goal UUUU --samples 32768 --episodes 24 \
      --out ../policies/mppi/quad/prior-uuuu-data.pt

  # 2. Train Best-of-M proposal prior:
  python -m mppi.nlink.prior train --data ../policies/mppi/quad/prior-uuuu-data.pt \
      --modes 4 --epochs 40 --out ../policies/mppi/quad/prior-uuuu.pt

  # 3. Evaluate Baseline vs Prior-Guided MPPI at low mobile sample count (K=4096):
  python -m mppi.nlink.prior eval --n 4 --goal UUUU --prior ../policies/mppi/quad/prior-uuuu.pt \
      --samples 4096 --episodes 10
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from mppi.nlink.costs import pack
from mppi.nlink.goals import goal_angles
from mppi.nlink.mppi import NLinkMPPI, NLinkMPPIConfig
from mppi.nlink.plant import NLinkPlant, step
from mppi.nlink.proposals import _ar1
from mppi.nlink.sweep import starts_for, swing_metrics


def encode_state(s: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """State [..., 2 + 2n] -> normalized obs [..., 2 + 3n]."""
    x = s[..., 0:1] / 2.4
    xd = s[..., 1:2] / 10.0
    th = s[..., 2::2] - targets
    w = s[..., 3::2] / 20.0
    return torch.cat((x, xd, torch.cos(th), torch.sin(th), w), dim=-1)


class PlanPriorNet(nn.Module):
    """Lightweight MLP: encoded state [2 + 3n] -> M candidate knot plans [M, n_knots]."""

    def __init__(self, n_links: int, n_knots: int, n_modes: int = 4, hidden: int = 128, fmax: float = 40.0, residual: bool = False):
        super().__init__()
        self.n_links = n_links
        self.n_knots = n_knots
        self.n_modes = n_modes
        self.fmax = float(fmax)
        self.residual = residual
        in_dim = 2 + 3 * n_links
        if residual:
            self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
            self.block1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            self.out_proj = nn.Linear(hidden, n_modes * n_knots)
            self.net = None
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, n_modes * n_knots),
            )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.residual:
            h = self.in_proj(obs)
            h = h + self.block1(h)
            h = h + self.block2(h)
            raw = self.out_proj(h).view(*obs.shape[:-1], self.n_modes, self.n_knots)
        else:
            raw = self.net(obs).view(*obs.shape[:-1], self.n_modes, self.n_knots)
        return torch.tanh(raw) * (1.5 * self.fmax)


def load_prior(path: str | Path) -> tuple[PlanPriorNet, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = PlanPriorNet(
        ckpt["n"], ckpt["n_knots"], ckpt["n_modes"], ckpt["hidden"], ckpt["force"],
        residual=bool(ckpt.get("residual", False)),
    )
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt


class PriorGuidedMPPI(NLinkMPPI):
    """NLinkMPPI augmented with a learned multi-mode proposal prior."""

    def __init__(
        self,
        pk,
        n: int,
        force_limit: float,
        cfg: NLinkMPPIConfig,
        device: str | torch.device,
        prior: PlanPriorNet,
        prior_frac: float = 0.25,
        prior_sigma_scale: float = 0.65,
    ):
        super().__init__(pk, n, force_limit, cfg, device)
        self.prior = prior.to(self.device).eval()
        self.prior_frac = float(prior_frac)
        self.prior_sigma_scale = float(prior_sigma_scale)

    def _optimize(self, s0: torch.Tensor, U: torch.Tensor, k: int, use_guided: bool = True) -> torch.Tensor:
        if not use_guided or self.prior_frac <= 0.0:
            return super()._optimize(s0, U, k, use_guided=False)

        b = s0.shape[0]
        lim = 2.0 * self.fmax
        rows = torch.arange(b, device=self.device)
        k_prior = max(self.prior.n_modes, int(round(self.prior_frac * k)))
        k_base = k - k_prior

        # Proximity gate: once near the LQR catch basin (d < 0.6), use 100% local
        # refinement around U instead of injecting global prior modes.
        near = (self.distance(s0) < 0.6).view(b, 1, 1)

        # Predict M candidate plans once per replan (<0.05 ms on GPU).
        obs = encode_state(s0, self.targets)
        mu_plans = self.prior(obs)  # [B, M, T]
        m = mu_plans.shape[1]
        idx = torch.arange(k_prior, device=self.device) % m
        prior_base = mu_plans[:, idx, :]  # [B, k_prior, T]

        for it in range(self.cfg.n_iters):
            mult = (self.cfg.anneal_start * (self.cfg.anneal_decay ** it)) if self.cfg.anneal else 1.0
            base_samples = U.unsqueeze(1) + self._noise(b, k_base, scale_mult=mult)
            z_p = _ar1(torch.randn(b, k_prior, self.cfg.n_knots, device=self.device, generator=self.gen), self.cfg.noise_beta)
            # Keep the M exact predicted plans unperturbed in the first M prior slots.
            z_p_near = z_p.clone()
            z_p[:, :m] = 0.0
            prior_far = prior_base + (self.prior_sigma_scale * self.cfg.sigma * mult) * z_p
            prior_near = U.unsqueeze(1) + (0.5 * self.cfg.sigma * mult) * z_p_near
            prior_samples = torch.where(near, prior_near, prior_far)
            samples = torch.cat((base_samples, prior_samples), dim=1).clamp(-lim, lim)

            S = self.rollout_costs(s0, samples.reshape(b * k, -1), k).view(b, k)
            # Mode-safe aggregation: global weighted mean, winning-branch mean, and best sample.
            w = self._weights(S)
            mean_global = (w.unsqueeze(-1) * samples).sum(1)
            modes = torch.cat((
                torch.zeros(k_base, dtype=torch.long, device=self.device),
                torch.ones(k_prior, dtype=torch.long, device=self.device),
            ))
            mean_mode = self._mode_mean(samples, S, modes)
            best = samples[rows, S.argmin(1)]
            cand = torch.stack((mean_global, mean_mode, best), 1)
            Sc = self.rollout_costs(s0, cand.reshape(b * 3, -1), 3).view(b, 3)
            pick = torch.cat((S[:, :1], Sc), 1).argmin(1)
            new = cand[rows, (pick - 1).clamp_min(0)]
            U = torch.where((pick == 0).unsqueeze(1), U, new)
        return U


@torch.no_grad()
def cmd_collect(args) -> int:
    device = "cuda" if (args.backend == "cuda" and torch.cuda.is_available()) else "cpu"
    p = NLinkPlant.load(args.n, force_limit=args.force)
    n_knots = max(2, round(args.horizon / (args.knot * p.dt)))
    sigma = 8.0 * args.force / 40.0
    cfg = NLinkMPPIConfig(
        n_samples=args.samples, n_knots=n_knots, knot=args.knot,
        sigma=sigma, sigma_wide=sigma * 25.0 / 8.0,
        backend=args.backend, seed=args.seed,
    )
    pk = pack(p, args.goal, knot=args.knot, gate_in=cfg.gate_in, gate_out=cfg.gate_out)
    if args.init_prior:
        init_model, _ = load_prior(args.init_prior)
        ctrl = PriorGuidedMPPI(pk, p.n, args.force, cfg, device, init_model, prior_frac=args.prior_frac)
        print(f"Bootstrapping collection with prior {args.init_prior} (frac={args.prior_frac})", flush=True)
    else:
        ctrl = NLinkMPPI(pk, p.n, args.force, cfg, device)

    swing_steps = round(args.swing_s / p.dt)
    hold_steps = round(args.hold_s / p.dt)
    total_steps = swing_steps + hold_steps

    all_states: list[torch.Tensor] = []
    all_plans: list[torch.Tensor] = []
    n_ok_total = 0
    t0 = time.time()

    # Collect in batches so GPU memory stays bounded.
    batch = min(args.episodes, args.batch)
    n_rounds = math.ceil(args.episodes / batch)
    for r in range(n_rounds):
        b = min(batch, args.episodes - r * batch)
        gen = torch.Generator().manual_seed(args.seed + r * 100)
        s = starts_for(args.goal, p, b, gen).to(device)
        ctrl.reset(b)
        ep_states = [s.cpu()]
        knot_s: list[torch.Tensor] = []
        knot_u: list[torch.Tensor] = []
        for t in range(total_steps):
            u = ctrl.act(s).double()
            if t % args.knot == 0 and ctrl.uff is not None:
                knot_s.append(s.float().cpu())
                knot_u.append(ctrl.uff.float().cpu())
            s = step(p, s, u)
            ep_states.append(s.cpu())
        st_stack = torch.stack(ep_states)  # [T+1, b, dim]
        m = swing_metrics(args.goal, st_stack, p, hold_steps)
        # Filter to successful episodes only (or episodes that entered quiet box).
        tgt = torch.tensor(goal_angles(args.goal), dtype=st_stack.dtype)
        err = (torch.remainder(st_stack[..., 2::2] - tgt + math.pi, 2 * math.pi) - math.pi).abs()
        rate = st_stack[..., 3::2].abs()
        quiet = (err <= 0.03).all(-1) & (rate <= 0.01).all(-1)
        entered = quiet.any(0)
        first = torch.where(entered, quiet.float().argmax(0), torch.full((b,), st_stack.shape[0]))
        oob = (st_stack[..., 0].abs() > p.track_limit).any(0)
        ok = entered & ~oob
        n_ok = int(ok.sum().item())
        n_ok_total += n_ok
        ks = torch.stack(knot_s)  # [Nk, b, dim]
        ku = torch.stack(knot_u)  # [Nk, b, n_knots]
        for j in range(b):
            if not ok[j]:
                continue
            # Keep swing-up knots up to 2s after entering quiet box (skip redundant steady hold).
            k_end = min(ks.shape[0], int(first[j].item() // args.knot) + 60)
            all_states.append(ks[:k_end, j])
            all_plans.append(ku[:k_end, j])
        print(f"round {r+1}/{n_rounds}: ok={n_ok}/{b} (swing_success={m['swing_success']:.0%}, median={m['swing_median_enter_s']:.1f}s)", flush=True)

    if not all_states:
        raise SystemExit("No successful episodes collected! Increase --samples or --swing-s.")
    S = torch.cat(all_states, dim=0)
    U = torch.cat(all_plans, dim=0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "n": args.n, "goal": args.goal, "n_knots": n_knots, "knot": args.knot,
        "horizon": args.horizon, "force": args.force,
        "states": S, "plans": U,
    }, out)
    print(f"Saved {S.shape[0]} (state, plan) pairs from {n_ok_total}/{args.episodes} episodes to {out} in {time.time()-t0:.1f}s")
    return 0


def cmd_train(args) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.data, map_location="cpu", weights_only=True)
    n, goal, n_knots, force = ckpt["n"], ckpt["goal"], ckpt["n_knots"], ckpt["force"]
    targets = torch.tensor(goal_angles(goal), dtype=torch.float32, device=device)
    S = ckpt["states"].to(device)
    U = ckpt["plans"].to(device)
    if args.mirror:
        # Exact left-right mirror symmetry: negate x, xd, angles (about 0/pi), angular velocities, and forces.
        S_mir = -S
        U_mir = -U
        S = torch.cat((S, S_mir), dim=0)
        U = torch.cat((U, U_mir), dim=0)
        print(f"Mirror augmentation enabled: {S.shape[0]} total (state, plan) pairs", flush=True)
    obs = encode_state(S, targets)

    N = obs.shape[0]
    perm = torch.randperm(N, device=device)
    n_val = max(1, int(0.1 * N))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    model = PlanPriorNet(n, n_knots, n_modes=args.modes, hidden=args.hidden, fmax=force, residual=args.residual).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # Weight earlier knots slightly higher since they have the biggest immediate impact.
    kw = torch.linspace(1.5, 0.7, n_knots, device=device).view(1, 1, n_knots)

    def mcl_loss(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pred: [B, M, T], target: [B, T]
        diff = (pred - target.unsqueeze(1)) ** 2 * kw
        per_mode = diff.mean(dim=-1)  # [B, M]
        best = per_mode.min(dim=1).values.mean()
        # Small 5% pull on all heads so no head dies (standard relaxed WTA / MCL).
        loss = 0.95 * best + 0.05 * per_mode.mean()
        rmse = best.sqrt()
        return loss, rmse

    t0 = time.time()
    best_val = float("inf")
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = tr_idx[torch.randperm(tr_idx.numel(), device=device)]
        for i in range(0, order.numel(), args.batch_size):
            idx = order[i : i + args.batch_size]
            pred = model(obs[idx])
            loss, _ = mcl_loss(pred, U[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                _, tr_rmse = mcl_loss(model(obs[tr_idx]), U[tr_idx])
                _, va_rmse = mcl_loss(model(obs[val_idx]), U[val_idx])
            if va_rmse.item() < best_val:
                best_val = va_rmse.item()
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"epoch {ep:3d}/{args.epochs}: train_bestM_rmse={tr_rmse.item():.2f} N, val_bestM_rmse={va_rmse.item():.2f} N", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "n": n, "goal": goal, "n_knots": n_knots, "knot": ckpt["knot"],
        "horizon": ckpt["horizon"], "force": force,
        "n_modes": args.modes, "hidden": args.hidden, "residual": args.residual,
        "val_rmse": best_val, "state_dict": best_state or model.state_dict(),
    }, out)
    print(f"Saved prior to {out} (best val RMSE {best_val:.2f} N) in {time.time()-t0:.1f}s")
    return 0


@torch.no_grad()
def cmd_eval(args) -> int:
    device = "cuda" if (args.backend == "cuda" and torch.cuda.is_available()) else "cpu"
    prior, ckpt = load_prior(args.prior)
    p = NLinkPlant.load(args.n, force_limit=ckpt["force"])

    sigma = 8.0 * ckpt["force"] / 40.0
    cfg = NLinkMPPIConfig(
        n_samples=args.samples, n_knots=ckpt["n_knots"], knot=ckpt["knot"],
        sigma=sigma, sigma_wide=sigma * 25.0 / 8.0, backend=args.backend, seed=args.seed,
    )
    pk = pack(p, args.goal, knot=ckpt["knot"], gate_in=cfg.gate_in, gate_out=cfg.gate_out)
    swing_steps = round(args.swing_s / p.dt)
    hold_steps = round(args.hold_s / p.dt)

    for label, ctrl in [
        ("baseline", NLinkMPPI(pk, p.n, ckpt["force"], cfg, device)),
        (f"prior(frac={args.prior_frac:g})", PriorGuidedMPPI(pk, p.n, ckpt["force"], cfg, device, prior, prior_frac=args.prior_frac)),
    ]:
        gen = torch.Generator().manual_seed(args.seed)
        s = starts_for(args.goal, p, args.episodes, gen).to(device)
        ctrl.reset(args.episodes)
        out = [s.cpu()]
        t0 = time.time()
        for _ in range(swing_steps + hold_steps):
            u = ctrl.act(s).double()
            s = step(p, s, u)
            out.append(s.cpu())
        wall = time.time() - t0
        m = swing_metrics(args.goal, torch.stack(out), p, hold_steps)
        print(f"{args.goal} K={args.samples} [{label}]: swing-up {m['swing_success']:.0%} "
              f"(enter {m['swing_enter']:.0%}, fell {m['swing_fell']:.0%}, oob {m['swing_oob']:.0%}, "
              f"median {m['swing_median_enter_s']:.1f}s) | {wall:.1f}s", flush=True)
    return 0


def cmd_export_json(args) -> int:
    import json

    model, ckpt = load_prior(args.prior)
    if ckpt.get("residual"):
        raise SystemExit("export-json currently supports standard 3-layer MLP priors (non-residual)")
    layers = []
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            # Round to 4 decimals (~1e-4 precision) to keep JSON compact (~120 KB).
            layers.append({
                "w": [[round(float(x), 4) for x in row] for row in mod.weight.detach().tolist()],
                "b": [round(float(x), 4) for x in mod.bias.detach().tolist()],
            })
    payload = {
        "n_links": ckpt["n"],
        "goal": ckpt["goal"],
        "n_knots": ckpt["n_knots"],
        "n_modes": ckpt["n_modes"],
        "hidden": ckpt["hidden"],
        "force_limit": ckpt["force"],
        "val_rmse": round(float(ckpt.get("val_rmse", 0.0)), 3),
        "layers": layers,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Exported browser prior to {out} ({out.stat().st_size / 1024:.1f} KB)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect")
    c.add_argument("--n", type=int, default=4)
    c.add_argument("--goal", default="UUUU")
    c.add_argument("--samples", type=int, default=65536)
    c.add_argument("--horizon", type=float, default=1.25)
    c.add_argument("--knot", type=int, default=4)
    c.add_argument("--force", type=float, default=40.0)
    c.add_argument("--episodes", type=int, default=20)
    c.add_argument("--batch", type=int, default=10)
    c.add_argument("--swing-s", type=float, default=30.0)
    c.add_argument("--hold-s", type=float, default=6.0)
    c.add_argument("--backend", default="cuda")
    c.add_argument("--seed", type=int, default=101)
    c.add_argument("--init-prior", default="", help="optional prior ckpt to bootstrap data collection")
    c.add_argument("--prior-frac", type=float, default=0.25)
    c.add_argument("--out", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--modes", type=int, default=4)
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--residual", action="store_true")
    t.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--out", required=True)

    e = sub.add_parser("eval")
    e.add_argument("--n", type=int, default=4)
    e.add_argument("--goal", default="UUUU")
    e.add_argument("--prior", required=True)
    e.add_argument("--samples", type=int, default=4096)
    e.add_argument("--prior-frac", type=float, default=0.25)
    e.add_argument("--episodes", type=int, default=10)
    e.add_argument("--swing-s", type=float, default=25.0)
    e.add_argument("--hold-s", type=float, default=8.0)
    e.add_argument("--backend", default="cuda")
    e.add_argument("--seed", type=int, default=7)

    x = sub.add_parser("export-json")
    x.add_argument("--prior", required=True)
    x.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "collect":
        return cmd_collect(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "export-json":
        return cmd_export_json(args)
    return cmd_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
