"""Runner of the v2 corner experiment (2026-11-22).

train.py and optimizer.py (C. J. McDevitt; fetched by ../get_dependencies.py) are imported UNCHANGED.  Only two things differ from
the retained D/W = 5 workflows: cavity.py (v2 boundary factor, multiscale
inputs, no top-corner mask; see its header) and the collocation mixture below,
which now SAMPLES the top-corner neighbourhoods instead of excluding them.

    python run_v2.py --Re 100 --D 5 --envelope --seed 12345 --out runs/re100 ...

All arguments are those of train.py.  The held-out test stream (seed + 7919)
keeps the original uniform sampler, so the far-from-corner test ratio printed
by train.py means what it meant before.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

SAMPLER_ID = "d5-corner-v2"
FRACTIONS = dict(full=0.45, upper=0.25, floor=0.10, floor_corners=0.05,
                 top_corners=0.15)
TEST_SEED_OFFSET = 7919
# 2026-11-26: optional override "full,upper,floor,floor_corners,top_corners" (fractions summing to 1)
if os.environ.get("CAV_FRACTIONS"):
    _f = [float(v) for v in os.environ["CAV_FRACTIONS"].split(",")]
    FRACTIONS = dict(zip(["full", "upper", "floor", "floor_corners", "top_corners"], _f))


def corner_points(n, seed, W, D, exclude):
    """45% box, 25% top width, 10% floor width, 5% floor corners, 15% top corners.

    Corner blocks are log-uniform in the distance r from the corner
    (floor: 1e-4..0.25 W, top: 1e-3..0.25 W) and uniform in angle.  Only points
    within "exclude" of a TOP corner are rejected (v2: exclude = 1e-3).
    """
    rng = np.random.default_rng(seed)
    names = list(FRACTIONS)
    counts = [int(n * FRACTIONS[k]) for k in names[:-1]]
    counts.append(n - sum(counts))
    blocks = []
    for kind, count in zip(names, counts):
        got, left = [], count
        while left:
            z = rng.random((left + 32, 2))
            x = W * z[:, 0]
            if kind == "full":
                y = 1 - D + D * z[:, 1]
            elif kind == "upper":
                y = 1 - W + W * z[:, 1]
            elif kind == "floor":
                y = 1 - D + W * z[:, 1]
            else:
                rmin = 1e-4 if kind == "floor_corners" else 1e-3
                r = W * np.exp(np.log(rmin) + z[:, 0] * np.log(0.25 / rmin))
                th = 0.01 + z[:, 1] * (np.pi / 2 - 0.02)
                x = r * np.cos(th)
                y = (1 - D + r * np.sin(th) if kind == "floor_corners"
                     else 1 - r * np.sin(th))
                side = rng.random(len(x)) < 0.5
                x[side] = W - x[side]
            keep = ((x * x + (1 - y)**2 > exclude**2)
                    & ((W - x)**2 + (1 - y)**2 > exclude**2))
            blk = np.column_stack((x[keep], y[keep]))[:left]
            got.append(blk)
            left -= len(blk)
        blocks.append(np.concatenate(got) if count else np.empty((0, 2)))
    pts = np.concatenate(blocks)
    return pts[rng.permutation(n)]


def main():
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1])
    seed0 = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 12345   # default of train.py
    out.mkdir(parents=True, exist_ok=True)
    import torch
    import cavity
    import train
    original = train.sample_points

    def sample(n, g, seed, device="cpu"):
        if seed == seed0 + TEST_SEED_OFFSET:
            return original(n, g, seed, device)
        return torch.as_tensor(corner_points(n, seed, g.W, g.D, g.excl_radius),
                               dtype=torch.float64, device=device)

    (out / "v2_experiment.json").write_text(json.dumps(dict(
        sampler=SAMPLER_ID, fractions=FRACTIONS,
        bc_len=cavity.BC_LEN, features=cavity.FEATURES,
        x_scales=cavity.X_SCALES, d_scales=cavity.D_SCALES,
        mask_radius=cavity.MASK_RADIUS, excl_radius=cavity.EXCL_RADIUS,
        n_inputs=cavity.N_INPUTS, test_stream="original uniform sampler",
        reference_used_in_training=False), indent=2), encoding="utf-8")
    os.environ["PYTHONUNBUFFERED"] = "1"
    train.sample_points = sample
    train.main()


if __name__ == "__main__":
    main()
