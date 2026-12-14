"""Goal-Conditioned Best-of-M Neural Proposal Prior for n-link MPPI.

Instead of training one 276 KB MLP per equilibrium (16 for quad, 32 for penta,
64 for hexa), trains ONE compact goal-conditioned MLP per link count:

    obs = [x/2.4, xd/10, cos(th_i - tgt_i), sin(th_i - tgt_i), w_i/20, g_i]
    where g_i = +1.0 if goal[i] == 'U' else -1.0

Outputs M diverse candidate knot plans [M, n_knots] via relaxed Best-of-M
(Multiple-Choice Learning) loss with exact left-right mirror symmetry.

CLI:
  python -m mppi.nlink.goal_prior train --n 4 --data /workspace/d-quad-*.pt --out /workspace/gprior-quad.pt
  python -m mppi.nlink.goal_prior export-json --prior /workspace/gprior-quad.pt --out web/public/mppi/priors/quad-all.json
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from mppi.nlink.goals import goal_angles


def encode_goal_state(s: torch.Tensor, targets: torch.Tensor, goal_bits: torch.Tensor) -> torch.Tensor:
    """State [..., 2+2n], targets [..., n], goal_bits [..., n] -> [..., 2+4n]."""
    x = s[..., 0:1] / 2.4
    xd = s[..., 1:2] / 10.0
    th = s[..., 2::2] - targets
    w = s[..., 3::2] / 20.0
    return torch.cat((x, xd, torch.cos(th), torch.sin(th), w, goal_bits), dim=-1)


class GoalPlanPriorNet(nn.Module):
    def __init__(self, n_links: int, n_knots: int, n_modes: int = 4, hidden: int = 160, fmax: float = 40.0):
        super().__init__()
        self.n_links = n_links
        self.n_knots = n_knots
        self.n_modes = n_modes
        self.fmax = float(fmax)
        in_dim = 2 + 4 * n_links
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_modes * n_knots),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raw = self.net(obs).view(*obs.shape[:-1], self.n_modes, self.n_knots)
        return torch.tanh(raw) * (1.5 * self.fmax)


def cmd_train(args) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = []
    for pat in args.data:
        paths.extend(sorted(glob.glob(pat)))
    if not paths:
        raise SystemExit("No dataset files matched --data")

    obs_list, plan_list = [], []
    n_links = n_knots = knot = None
    force = horizon = None
    goals_seen = []

    for p in paths:
        d = torch.load(p, map_location="cpu", weights_only=True)
        if n_links is None:
            n_links, n_knots, knot = d["n"], d["n_knots"], d["knot"]
            force, horizon = d["force"], d["horizon"]
        else:
            assert d["n"] == n_links and d["n_knots"] == n_knots, f"Mismatch in {p}"
        g = d["goal"]
        goals_seen.append(g)
        S = d["states"]
        U = d["plans"]
        if args.mirror:
            S = torch.cat((S, -S), dim=0)
            U = torch.cat((U, -U), dim=0)
        tgt = torch.tensor(goal_angles(g), dtype=torch.float32).unsqueeze(0).expand(S.shape[0], -1)
        gbits = torch.tensor([1.0 if c == "U" else -1.0 for c in g], dtype=torch.float32).unsqueeze(0).expand(S.shape[0], -1)
        obs_list.append(encode_goal_state(S, tgt, gbits))
        plan_list.append(U)
        print(f"Loaded {p} ({g}): {S.shape[0]} pairs", flush=True)

    obs = torch.cat(obs_list, dim=0).to(device)
    U = torch.cat(plan_list, dim=0).to(device)
    N = obs.shape[0]
    perm = torch.randperm(N, device=device)
    n_val = max(1, int(0.1 * N))
    va, tr = perm[:n_val], perm[n_val:]

    model = GoalPlanPriorNet(n_links, n_knots, n_modes=args.modes, hidden=args.hidden, fmax=force).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    kw = torch.linspace(1.5, 0.7, n_knots, device=device).view(1, 1, n_knots)

    def mcl_loss(pred, target):
        per_mode = ((pred - target.unsqueeze(1)) ** 2 * kw).mean(dim=-1)
        best = per_mode.min(dim=1).values.mean()
        return 0.95 * best + 0.05 * per_mode.mean(), best.sqrt()

    t0 = time.time()
    best_val = float("inf")
    best_sd = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = tr[torch.randperm(tr.numel(), device=device)]
        for i in range(0, order.numel(), args.batch_size):
            idx = order[i : i + args.batch_size]
            loss, _ = mcl_loss(model(obs[idx]), U[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 10 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                _, tr_r = mcl_loss(model(obs[tr[:8192]]), U[tr[:8192]])
                _, va_r = mcl_loss(model(obs[va]), U[va])
            if va_r.item() < best_val:
                best_val = va_r.item()
                best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"epoch {ep:3d}/{args.epochs}: train_rmse={tr_r.item():.2f} N, val_rmse={va_r.item():.2f} N", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "n": n_links, "goals": goals_seen, "n_knots": n_knots, "knot": knot,
        "horizon": horizon, "force": force, "n_modes": args.modes, "hidden": args.hidden,
        "goal_conditioned": True, "val_rmse": best_val, "state_dict": best_sd or model.state_dict(),
    }, out)
    print(f"Saved goal-conditioned prior ({len(goals_seen)} goals, val RMSE {best_val:.2f} N) to {out} in {time.time()-t0:.1f}s")
    return 0


def cmd_export_json(args) -> int:
    ckpt = torch.load(args.prior, map_location="cpu", weights_only=True)
    model = GoalPlanPriorNet(ckpt["n"], ckpt["n_knots"], ckpt["n_modes"], ckpt["hidden"], ckpt["force"])
    model.load_state_dict(ckpt["state_dict"])
    layers = []
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            layers.append({
                "w": [[round(float(x), 4) for x in row] for row in mod.weight.detach().tolist()],
                "b": [round(float(x), 4) for x in mod.bias.detach().tolist()],
            })
    payload = {
        "n_links": ckpt["n"],
        "goal_conditioned": True,
        "goals": ckpt["goals"],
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
    print(f"Exported goal-conditioned browser prior to {out} ({out.stat().st_size / 1024:.1f} KB)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--modes", type=int, default=4)
    t.add_argument("--hidden", type=int, default=160)
    t.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--out", required=True)

    x = sub.add_parser("export-json")
    x.add_argument("--prior", required=True)
    x.add_argument("--out", required=True)

    args = ap.parse_args()
    return cmd_train(args) if args.cmd == "train" else cmd_export_json(args)


if __name__ == "__main__":
    raise SystemExit(main())
