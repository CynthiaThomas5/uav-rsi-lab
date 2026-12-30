"""Locked evaluation. A seed average is paired by source group, not by overlapping frame."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataset import ROOT, load
from tracker import ACTIONS, jitter, play
from train import ARMS, ROUNDS, SEEDS, get_model, write_rows

CONDITIONS = {
    "main": ("test", 0.10, 103),
    "clean": ("test", 0.0, 103),
    "stress": ("test", 0.25, 103),
    "transfer": ("transfer", 0.10, 104),
}


def contrast(matrix, a, b):
    # All test groups have the same number of sampled episodes.
    difference = (matrix[a] - matrix[b]).mean(axis=0) * 100
    z = np.random.default_rng(12).choice(difference, size=(10000, len(difference))).mean(axis=1)
    lo, hi = np.quantile(z, [0.025, 0.975])
    return {
        "delta_pp": round(float(difference.mean()), 4),
        "lo": round(float(lo), 4),
        "hi": round(float(hi), 4),
        "positive": int((difference > 1e-10).sum()),
        "negative": int((difference < -1e-10).sum()),
        "groups": len(difference),
    }


def evaluate(out):
    assert (ROOT / "split.json").read_bytes() == (out / "split.json").read_bytes()
    fixed = json.loads((out / "fixed_valid.json").read_text())
    best = max(fixed, key=fixed.get)
    with np.load(out / "models.npz", allow_pickle=False) as f:
        store = dict(f)
    rows, summary, comparisons, trajectories = [], [], [], []
    for condition, (split, sigma, rng_seed) in CONDITIONS.items():
        data = jitter(load(split), sigma, rng_seed)
        groups, sizes = np.unique(data["group"], return_counts=True)
        assert len(set(sizes)) == 1
        names = list(ACTIONS) + list(ARMS) + ["student_initial", "student_full"]
        if condition == "main":
            names += [f"round_{r}" for r in range(1, ROUNDS + 1)]
        results = {}
        for name in names:
            hits, perfect = [], []
            for seed in SEEDS:
                policy = (
                    ACTIONS.index(name) if name in ACTIONS else get_model(store, f"{seed}_{name}")
                )
                correct, actions = play(data, policy)
                full = correct.all(1)
                hits.append([])
                perfect.append(full.mean())
                for group in groups:
                    ix = data["group"] == group
                    hits[-1].append(correct[ix].mean())
                    rows.append(
                        {
                            "condition": condition,
                            "method": name,
                            "seed": seed,
                            "group": group,
                            "hits": int(correct[ix].sum()),
                            "trials": correct[ix].size,
                            "perfect": int(full[ix].sum()),
                            "episodes": int(ix.sum()),
                        }
                    )
                if (
                    condition == "main"
                    and seed == SEEDS[0]
                    and name in ("last", "full", best, "fixed")
                ):
                    for ix, (flags, act) in enumerate(zip(correct, actions)):
                        trajectories.append(
                            {
                                "index": ix,
                                "group": data["group"][ix],
                                "method": name,
                                "actions": "".join(map(str, act)),
                                "hits": "".join(map(str, flags.astype(int))),
                            }
                        )
            results[name] = np.array(hits)
            rates = 100 * results[name].mean(1)
            summary.append(
                {
                    "condition": condition,
                    "method": name,
                    "accuracy": round(float(rates.mean()), 4),
                    "seed_sd": round(float(rates.std(ddof=1)), 4),
                    "all_six": round(float(100 * np.mean(perfect)), 4),
                }
            )
        pairs = [
            ("full", key)
            for key in ["last", best, "fixed", "actor", "teacher", "one_step", "shuffled"]
        ]
        if condition == "main":
            pairs.append(("full", "round_1"))
        pairs.append(("student_full", "student_initial"))
        for a, b in dict.fromkeys(pairs):
            comparisons.append(dict(condition=condition, a=a, b=b, **contrast(results, a, b)))
    for name, table in [
        ("group_scores", rows),
        ("summary", summary),
        ("contrasts", comparisons),
        ("trace_seed7", trajectories),
    ]:
        write_rows(out / (name + ".csv"), table)
    print((out / "summary.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs"))
    evaluate(parser.parse_args().out)
