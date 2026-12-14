"""Phase 2 (Gated Experiment): Knot-level neural surrogate dynamics for n-link MPPI.

Instead of predicting 1 Euler step (dt = 1/120 s), predicts a full MPPI knot
jump (k_steps = 4 steps = 1/30 s) in a single batched matrix multiply:

    (s_t, u_knot) -> s_{t + k_steps}  (residual on state)

Benchmarks head-to-head against the exact Cholesky CUDA/CPU kernel on:
  1. 1-knot and full-horizon (1.25 s = 38 knots) rollout drift
  2. Batched rollout latency for K = 4,096 and 32,768 samples
  3. Actual G2 swing-up rate when plugged into MPPI (pure surrogate vs exact)

CLI:
  python -m mppi.nlink.surrogate collect --n 4 --transitions 120000 --out /workspace/surr-n4-data.pt
  python -m mppi.nlink.surrogate train --data /workspace/surr-n4-data.pt --hidden 128 --epochs 40 --out /workspace/surr-n4.pt
  python -m mppi.nlink.surrogate bench --model /workspace/surr-n4.pt --goal DDUU --samples 4096 --episodes 10
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from mppi.nlink.costs import IDX, ROW_L, ROW_M, pack
from mppi.nlink.goals import goal_angles
from mppi.nlink.mppi import NLinkMPPI, NLinkMPPIConfig
from mppi.nlink.plant import MAX_ANG_VEL, MAX_CART_VEL, NLinkPlant, step
from mppi.nlink.sweep import starts_for, swing_metrics

TWO_PI = 2.0 * math.pi


def encode_dyn(s: torch.Tensor, u: torch.Tensor, fmax: float) -> torch.Tensor:
    """State [..., 2 + 2n] + force [...] -> [..., 3 + 3n]."""
    x = s[..., 0:1] / 2.4
    xd = s[..., 1:2] / 10.0
    th = s[..., 2::2]
    w = s[..., 3::2] / 20.0
    un = u.unsqueeze(-1) / fmax
    return torch.cat((x, xd, torch.cos(th), torch.sin(th), w, un), dim=-1)


def wrap_angles(th: torch.Tensor) -> torch.Tensor:
    return torch.remainder(th + math.pi, TWO_PI) - math.pi


class KnotSurrogateNet(nn.Module):
    """Residual MLP predicting Δs over `knot` physics steps."""

    def __init__(self, n_links: int, hidden: int = 128, fmax: float = 40.0, knot: int = 4):
        super().__init__()
        self.n_links = n_links
        self.dim = 2 + 2 * n_links
        self.fmax = float(fmax)
        self.knot = int(knot)
        in_dim = 3 + 3 * n_links
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.dim),
        )
        # Scale factors for residual outputs (typical 1-knot deltas).
        scale = [0.25, 2.5] + [0.4, 4.0] * n_links
        self.register_buffer("out_scale", torch.tensor(scale, dtype=torch.float32))

    def forward(self, s: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Predict next state after `knot` steps (autograd-safe, no in-place writes)."""
        ds = self.net(encode_dyn(s, u, self.fmax)) * self.out_scale
        raw = s + ds
        x = raw[..., 0:1]
        xd = raw[..., 1:2].clamp(-MAX_CART_VEL, MAX_CART_VEL)
        th = raw[..., 2::2]
        w = raw[..., 3::2].clamp(-MAX_ANG_VEL, MAX_ANG_VEL)
        # Interleave [th1, w1, th2, w2, ...].
        pairs = torch.stack((th, w), dim=-1).reshape(*raw.shape[:-1], 2 * self.n_links)
        return torch.cat((x, xd, pairs), dim=-1)


class SurrogateMPPI(NLinkMPPI):
    """NLinkMPPI that scores rollouts with KnotSurrogateNet in batched PyTorch."""

    def __init__(self, pk, n: int, force_limit: float, cfg: NLinkMPPIConfig, device: str | torch.device, model: KnotSurrogateNet):
        super().__init__(pk, n, force_limit, cfg, device)
        self.model = model.to(self.device).eval()
        self._m = torch.tensor(pk.links[ROW_M], dtype=torch.float32, device=self.device)
        self._l = torch.tensor(pk.links[ROW_L], dtype=torch.float32, device=self.device)
        self._P = torch.tensor(pk.P, dtype=torch.float32, device=self.device)
        self._sc = {k: float(pk.scal[i]) for k, i in IDX.items()}

    def _pole_energy(self, s: torch.Tensor) -> torch.Tensor:
        th = s[:, 2::2]
        w = s[:, 3::2]
        sn, cs = torch.sin(th), torch.cos(th)
        vx = torch.cumsum(self._l * cs * w, dim=-1)
        vy = torch.cumsum(-self._l * sn * w, dim=-1)
        y = torch.cumsum(self._l * cs, dim=-1)
        return (self._m * (0.5 * (vx * vx + vy * vy) + self._sc["g"] * y)).sum(dim=-1)

    @torch.no_grad()
    def rollout_costs(self, starts: torch.Tensor, plans: torch.Tensor, per_start: int) -> torch.Tensor:
        """Batched knot-level neural surrogate rollout."""
        sc = self._sc
        kdt = sc["knot"] * sc["dt"]
        B = starts.shape[0]
        N = B * per_start
        T = plans.shape[1]
        s = starts.float().repeat_interleave(per_start, dim=0)  # [N, dim]
        acc = torch.zeros(N, dtype=torch.float32, device=self.device)
        alive = torch.ones(N, dtype=torch.bool, device=self.device)

        for j in range(T):
            u = (self.anchor(s) + plans[:, j]).clamp(-self.fmax, self.fmax)
            s_nxt = self.model(s, u)
            s = torch.where(alive.unsqueeze(-1), s_nxt, s)

            e = self.errors(s)
            d = (1.0 - torch.cos(e[:, 2::2])).sum(dim=-1)
            spin = (s[:, 3::2] ** 2).sum(dim=-1)
            near_w = torch.exp(-d / sc["near_scale"])
            x = s[:, 0]
            xd = s[:, 1]
            over = (x.abs() - sc["x_soft"]).clamp_min(0.0)
            de = self._pole_energy(s) - sc["e_target"]

            step_cost = (
                sc["w_angle"] * d
                + (sc["w_vel"] + sc["w_vel_near"] * near_w) * spin
                + sc["w_x"] * x * x
                + sc["w_xd"] * xd * xd
                + sc["w_barrier"] * over * over
                + sc["w_energy"] * de * de
                + sc["w_u"] * u * u
            ) * kdt
            dead_now = alive & (x.abs() > sc["x_dead"])
            rem = (T - j) * kdt
            acc = acc + torch.where(alive, step_cost, torch.zeros_like(step_cost))
            acc = acc + torch.where(dead_now, sc["w_dead"] * rem, torch.zeros_like(acc))
            alive = alive & ~dead_now

        # Terminal cost + smoothness cost.
        e = self.errors(s)
        d = (1.0 - torch.cos(e[:, 2::2])).sum(dim=-1)
        quad = ((e @ self._P) * e).sum(dim=-1)
        de = self._pole_energy(s) - sc["e_target"]
        term = torch.where(d < 0.25, sc["w_terminal_lqr"] * quad, sc["w_terminal_energy"] * de * de)
        acc = acc + torch.where(alive, term, torch.zeros_like(term))
        if T > 1:
            du = (plans[:, 1:] - plans[:, :-1]) / kdt
            acc = acc + (sc["w_du"] * du * du * kdt).sum(dim=-1)
        return acc


@torch.no_grad()
def cmd_collect(args) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = NLinkPlant.load(args.n, force_limit=args.force)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    B = args.batch
    n_steps = max(1, args.transitions // B)

    # Mix random-angle states (wide coverage) + near-hang + near-upright states.
    s = torch.zeros(B, p.dim, dtype=torch.float64, device=device)
    s[:, 0] = (torch.rand(B, device=device, generator=gen, dtype=torch.float64) * 2 - 1) * 1.8
    s[:, 1] = (torch.rand(B, device=device, generator=gen, dtype=torch.float64) * 2 - 1) * 4.0
    s[:, 2::2] = (torch.rand(B, p.n, device=device, generator=gen, dtype=torch.float64) * 2 - 1) * math.pi
    s[:, 3::2] = (torch.rand(B, p.n, device=device, generator=gen, dtype=torch.float64) * 2 - 1) * 8.0

    S0, U0, S1 = [], [], []
    t0 = time.time()
    for t in range(n_steps):
        # Reset 5% of envs periodically (mix of hang, upright, random) to stay diverse & in-bounds.
        reset_mask = (s[:, 0].abs() > p.track_limit) | (torch.rand(B, device=device, generator=gen) < 0.05)
        if reset_mask.any():
            nr = int(reset_mask.sum().item())
            ns = torch.zeros(nr, p.dim, dtype=torch.float64, device=device)
            ns[:, 0] = (torch.rand(nr, device=device, generator=gen, dtype=torch.float64) * 2 - 1) * 1.5
            ns[:, 1] = (torch.rand(nr, device=device, generator=gen, dtype=torch.float64) * 2 - 1) * 3.0
            ns[:, 2::2] = (torch.rand(nr, p.n, device=device, generator=gen, dtype=torch.float64) * 2 - 1) * math.pi
            ns[:, 3::2] = (torch.rand(nr, p.n, device=device, generator=gen, dtype=torch.float64) * 2 - 1) * 8.0
            # Make 20% near upright so the catch basin is densely covered.
            nu = nr // 5
            if nu > 0:
                ns[:nu, 2::2] *= 0.08
                ns[:nu, 3::2] *= 0.1
            s[reset_mask] = ns

        u = (torch.rand(B, device=device, generator=gen, dtype=torch.float64) * 2 - 1) * p.force_limit
        s_start = s.clone()
        s_start[:, 2::2] = wrap_angles(s_start[:, 2::2])
        for _ in range(args.knot):
            s = step(p, s, u)
        s_end = s.clone()
        S0.append(s_start.float().cpu())
        U0.append(u.float().cpu())
        S1.append(s_end.float().cpu())

    S0_t = torch.cat(S0, dim=0)
    U0_t = torch.cat(U0, dim=0)
    S1_t = torch.cat(S1, dim=0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"n": args.n, "knot": args.knot, "force": args.force, "s0": S0_t, "u": U0_t, "s1": S1_t}, out)
    print(f"Collected {S0_t.shape[0]} knot transitions (n={args.n}, knot={args.knot}) -> {out} in {time.time()-t0:.1f}s")
    return 0


def cmd_train(args) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = torch.load(args.data, map_location="cpu", weights_only=True)
    n, knot, force = d["n"], d["knot"], d["force"]
    S0, U, S1 = d["s0"].to(device), d["u"].to(device), d["s1"].to(device)
    # Mirror symmetry augmentation.
    S0 = torch.cat((S0, -S0), dim=0)
    U = torch.cat((U, -U), dim=0)
    S1 = torch.cat((S1, -S1), dim=0)

    N = S0.shape[0]
    perm = torch.randperm(N, device=device)
    n_val = max(1, int(0.05 * N))
    va, tr = perm[:n_val], perm[n_val:]

    model = KnotSurrogateNet(n, hidden=args.hidden, fmax=force, knot=knot).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # Weight angle errors highest since angular drift drives chaotic divergence.
    w_dim = torch.tensor([2.0, 0.5] + [5.0, 0.3] * n, device=device).view(1, -1)

    def loss_fn(pred, tgt):
        raw_err = pred - tgt
        ang_err = wrap_angles(raw_err[:, 2::2])
        pairs = torch.stack((ang_err, raw_err[:, 3::2]), dim=-1).reshape(-1, 2 * n)
        err = torch.cat((raw_err[:, :2], pairs), dim=-1)
        return ((err ** 2) * w_dim).mean(), ang_err.abs().mean()

    t0 = time.time()
    best_val = float("inf")
    best_sd = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = tr[torch.randperm(tr.numel(), device=device)]
        for i in range(0, order.numel(), args.batch_size):
            idx = order[i : i + args.batch_size]
            pred = model(S0[idx], U[idx])
            loss, _ = loss_fn(pred, S1[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                _, tr_ang = loss_fn(model(S0[tr[:8192]], U[tr[:8192]]), S1[tr[:8192]])
                va_l, va_ang = loss_fn(model(S0[va], U[va]), S1[va])
            if va_l.item() < best_val:
                best_val = va_l.item()
                best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"epoch {ep:3d}/{args.epochs}: train_ang_mae={tr_ang.item():.4f} rad, val_ang_mae={va_ang.item():.4f} rad", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "n": n, "knot": knot, "force": force, "hidden": args.hidden,
        "state_dict": best_sd or model.state_dict(),
    }, out)
    print(f"Saved surrogate to {out} in {time.time()-t0:.1f}s")
    return 0


@torch.no_grad()
def cmd_bench(args) -> int:
    device = torch.device("cuda" if (args.backend == "cuda" and torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    n, knot, force = ckpt["n"], ckpt["knot"], ckpt["force"]
    p = NLinkPlant.load(n, force_limit=force)
    model = KnotSurrogateNet(n, hidden=ckpt["hidden"], fmax=force, knot=knot).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])

    # 1. Horizon rollout drift test (38 knots = 1.25s) from hang with random forces.
    T = round(args.horizon / (knot * p.dt))
    gen = torch.Generator(device=device).manual_seed(args.seed)
    s_true = starts_for(args.goal, p, 64, torch.Generator().manual_seed(args.seed)).to(device)
    s_pred = s_true.float().clone()
    drifts = {}
    for j in range(1, T + 1):
        u = (torch.rand(64, device=device, generator=gen, dtype=torch.float64) * 2 - 1) * force
        for _ in range(knot):
            s_true = step(p, s_true, u)
        s_pred = model(s_pred, u.float())
        if j in (1, 5, 10, 20, T):
            ang_err = wrap_angles(s_pred[:, 2::2] - s_true[:, 2::2].float()).abs().median().item()
            drifts[j] = ang_err
    print("Rollout median angle drift (rad) by knot:", ", ".join(f"k={k} ({k*knot*p.dt:.2f}s): {v:.4f}" for k, v in drifts.items()), flush=True)

    # 2. Single-replan latency comparison (exact CUDA/CPU vs surrogate).
    cfg = NLinkMPPIConfig(n_samples=args.samples, n_knots=T, knot=knot, backend=args.backend, seed=args.seed)
    pk = pack(p, args.goal, knot=knot)
    ctrl_exact = NLinkMPPI(pk, n, force, cfg, device)
    ctrl_surr = SurrogateMPPI(pk, n, force, cfg, device, model)
    s0 = starts_for(args.goal, p, 1, torch.Generator().manual_seed(args.seed)).to(device).float()
    plans = torch.randn(args.samples, T, device=device) * 8.0
    for name, c in [("exact", ctrl_exact), ("surrogate", ctrl_surr)]:
        _ = c.rollout_costs(s0, plans, args.samples)  # warmup
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        iters = 20
        for _ in range(iters):
            _ = c.rollout_costs(s0, plans, args.samples)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - t0) / iters
        print(f"Latency K={args.samples} H={args.horizon}s [{name}]: {ms:.2f} ms/replan", flush=True)

    # 3. G2 swing-up gate comparison (exact vs surrogate).
    swing, hold = round(args.swing_s / p.dt), round(args.hold_s / p.dt)
    for name, c in [("exact", ctrl_exact), ("surrogate", ctrl_surr)]:
        g = torch.Generator().manual_seed(args.seed)
        s = starts_for(args.goal, p, args.episodes, g).to(device)
        c.reset(args.episodes)
        out = [s.cpu()]
        t0 = time.time()
        for _ in range(swing + hold):
            u = c.act(s).double()
            s = step(p, s, u)
            out.append(s.cpu())
        wall = time.time() - t0
        m = swing_metrics(args.goal, torch.stack(out), p, hold)
        print(f"G2 {args.goal} K={args.samples} [{name}]: swing-up {m['swing_success']:.0%} "
              f"(enter {m['swing_enter']:.0%}, med {m['swing_median_enter_s']:.1f}s) | {wall:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect")
    c.add_argument("--n", type=int, default=4)
    c.add_argument("--knot", type=int, default=4)
    c.add_argument("--force", type=float, default=40.0)
    c.add_argument("--transitions", type=int, default=120000)
    c.add_argument("--batch", type=int, default=512)
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--out", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--batch-size", type=int, default=1024)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--out", required=True)

    b = sub.add_parser("bench")
    b.add_argument("--model", required=True)
    b.add_argument("--goal", default="DDUU")
    b.add_argument("--samples", type=int, default=4096)
    b.add_argument("--horizon", type=float, default=1.25)
    b.add_argument("--episodes", type=int, default=10)
    b.add_argument("--swing-s", type=float, default=20.0)
    b.add_argument("--hold-s", type=float, default=5.0)
    b.add_argument("--backend", default="cuda")
    b.add_argument("--seed", type=int, default=7)

    args = ap.parse_args()
    if args.cmd == "collect":
        return cmd_collect(args)
    if args.cmd == "train":
        return cmd_train(args)
    return cmd_bench(args)


if __name__ == "__main__":
    raise SystemExit(main())
