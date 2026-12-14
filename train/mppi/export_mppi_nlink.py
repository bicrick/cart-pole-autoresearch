#!/usr/bin/env python3
"""Export the n-link MPPI controller for the browser (the quad by default, or the single).

Per goal the n-link kernel's scalars (``nlink.costs.FIELDS``) followed by the
per-link rows m, l, c, S, target (``p`` = scal ++ links.ravel()), the target-LQR
gain K and cost-to-go P from ``nlink.lqr``. ``web/src/mppi/rollout-nlink.js``
and ``gpu-kernel-nlink.js`` read that layout; the page plant is
``web/src/physics-nlink.js`` (same step as ``nlink.plant.step``).

Writes ``web/public/mppi/quad.json`` (n = 4) or ``single.json`` (n = 1).

    python -m mppi.export_mppi_nlink [--n 4] [--mppi '{"n_samples": 8192}']
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mppi.nlink.costs import FIELDS, pack
from mppi.nlink.goals import goal_ids
from mppi.nlink.plant import NLinkPlant

ROOT = Path(__file__).resolve().parents[2]
NAMES = {1: "single", 2: "double", 3: "triple", 4: "quad", 5: "penta", 6: "hexa"}
# double.json / triple.json are the hand-written kernels' specs; never overwrite them.
OUTPUTS = {1: "single", 4: "quad", 5: "penta", 6: "hexa"}

# Horizon per link count: 1.25 s for 1-5 links; 2.0 s for 6-link (4090 sweep showed
# 2.0 s jumps 6-link DDDDDU from 20% -> 100% and cuts median entry 12.1s -> 6.9s).
HORIZONS = {1: 1.25, 4: 1.25, 5: 1.25, 6: 2.0}
HORIZON_S = 1.25
MPPI = {
    "knot": 4, "wide_frac": 0.25,
    "noise_beta": 0.7, "ess": 32.0, "n_iters": 1, "gate_in": 0.02, "gate_out": 0.10,
    "rollout_sub": 1, "early_exit": True, "hold_samples": 128, "hold_d": 0.01, "hold_spin": 0.5,
}
# full: WebGPU (costs-only readback + binary-search weighting lets fast GPUs run up to 65k
# and adapt smoothly down to fit the knot budget); lite: phones / CPU workers.
SAMPLES = {
    1: {"full": 1024, "lite": 512},
    4: {"full": 65536, "lite": 4096},
    5: {"full": 65536, "lite": 4096},
    6: {"full": 65536, "lite": 4096},
}


def link_fields(n: int) -> list[str]:
    return [f"{row}{i + 1}" for row in ("m", "l", "c", "S", "t") for i in range(n)]


def export(n: int = 4, overrides: dict | None = None) -> dict:
    p = NLinkPlant.load(n)
    sizes = SAMPLES.get(n, SAMPLES[4])
    # Keep noise tight (8 / 25 N) on 5-6 link plants even at higher force limits;
    # 4090 sweeps showed scaling sigma up to 16 N whips the outer links past the LQR basin.
    sigma = 8.0 if n >= 5 else (8.0 * p.force_limit / 40.0)
    cfg = {
        **MPPI,
        "n_samples": sizes["full"],
        "sigma": sigma,
        "sigma_wide": sigma * 25.0 / 8.0,
        "n_knots": max(2, round(HORIZONS.get(n, HORIZON_S) / (MPPI["knot"] * p.dt))),
        **(overrides or {}),
    }
    goals = {}
    for goal in goal_ids(n):
        pk = pack(p, goal, knot=cfg["knot"], gate_in=cfg["gate_in"], gate_out=cfg["gate_out"],
                  early_exit=cfg["early_exit"])
        goals[goal] = {
            "p": [float(v) for v in pk.scal] + [float(v) for v in pk.links.ravel()],
            "K": pk.K.tolist(),
            "P": pk.P.reshape(-1).tolist(),
            "unstable_rate": pk.unstable_rate,
        }
    return {
        "plant": NAMES.get(n, f"n{n}"),
        "n_links": n,
        "fields": list(FIELDS) + link_fields(n),
        "mppi": cfg,
        "profiles": {k: {**cfg, "n_samples": v} for k, v in sizes.items()},
        "force_limit": p.force_limit,
        "goals": goals,
        "source": f"shared/constants-{NAMES.get(n, n)}.json",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mppi", default="", help="JSON overrides for the mppi config")
    args = ap.parse_args()
    spec = export(args.n, json.loads(args.mppi) if args.mppi else None)
    name = OUTPUTS.get(args.n, f"nlink{args.n}")
    out = args.out or ROOT / "web" / "public" / "mppi" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB, {len(spec['goals'])} goals, "
          f"{spec['mppi']['n_knots']} knots)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
