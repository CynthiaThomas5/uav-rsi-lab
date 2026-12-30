"""Post-hoc checks. These diagnostics are not used to choose models."""

import argparse
from pathlib import Path

import numpy as np

from dataset import load
from tracker import choose, feedback, jitter, start
from train import SEEDS, get_model, write_rows


def probe(out):
    data = jitter(load("train"), 0.10, 101)
    test = jitter(load("test"), 0.10, 103)
    with np.load(out / "models.npz", allow_pickle=False) as f:
        store = dict(f)
    rows = []
    for seed in SEEDS:
        init = get_model(store, f"{seed}_initial")
        final = get_model(store, f"{seed}_full")
        x, old, _ = feedback(data, init, init)
        xp, new, _ = feedback(data, init, final)
        assert np.array_equal(x, xp)
        changed = (old != new).any(axis=1)
        a, b = [q == q.max(1, keepdims=True) for q in (old, new)]
        rows.append(
            {
                "seed": seed,
                "total": len(old),
                "changed": int(changed.sum()),
                "best_set_changed": int((a != b).any(1).sum()),
                "no_shared_best": int((~(a & b).any(1)).sum()),
            }
        )
    write_rows(out / "teacher_probe.csv", rows)
    print(rows)
    # Same source, opposing outcomes. IDs only used to score the post-hoc error.
    rows = []
    for ix in (192, 239):
        init = test["init"][ix]
        s = start(init[None])
        final = get_model(store, "7_full")
        target = test["boxes"][ix, 0, test["gold"][ix, 0], :2]
        boxes = test["boxes"][ix, 0]
        boxes = boxes[boxes[:, 2] > 0, :2]
        x, last = init[-1, :2], init[-1, :2] - init[-2, :2]
        r = {
            "index": ix,
            "group": test["group"][ix],
            "first_action": int(choose(s, final)[0]),
            "count": len(boxes),
            "motion": float(np.linalg.norm(target - x)),
        }
        for name, pred in [("last", x + last), ("stop", x)]:
            dist = np.linalg.norm(boxes - pred, axis=1)
            r[name + "_target"] = float(np.linalg.norm(pred - target))
            r[name + "_nearest_other"] = float(np.delete(dist, test["gold"][ix, 0]).min())
        rows.append({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})
    write_rows(out / "cases.csv", rows)
    print(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs"))
    probe(parser.parse_args().out)
