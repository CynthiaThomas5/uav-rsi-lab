"""Selection is confined to training + validation. This process never opens test arrays."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from dataset import ROOT, load
from tracker import ACTIONS, feedback, fit, init_model, jitter, play

SEEDS = (7, 17, 29, 43, 61)
ROUNDS = 6
# name: current actor?, current continuation teacher?, horizon, shuffle actions?
ARMS = {
    "full": (True, True, 3, False),
    "fixed": (False, False, 3, False),
    "actor": (True, False, 3, False),
    "teacher": (False, True, 3, False),
    "one_step": (True, False, 1, False),
    "shuffled": (True, True, 3, True),
}


def digest(arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return h.hexdigest()[:16]


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def update(parent, initial, train, valid, arm, seed, step):
    active, improved, horizon, shuffle = ARMS[arm]
    actor, teacher = parent if active else initial, parent if improved else initial
    x, q, actions = feedback(train, actor, teacher, horizon)
    if shuffle:
        q = np.random.default_rng(10000 * seed + step).permuted(q, axis=1)
    candidate = fit(parent, x, q, 100 * seed + step)
    old = int(play(valid, parent)[0].sum())
    new = int(play(valid, candidate)[0].sum())
    selected = candidate if new > old else parent
    counts = np.bincount(actions.ravel(), minlength=4)
    row = dict(
        seed=seed,
        arm=arm,
        step=step,
        parent=digest(parent),
        actor=digest(actor),
        teacher=digest(teacher),
        states=digest([x]),
        returns=digest([q]),
        decisions=len(q),
        informative=int((np.ptp(q, axis=1) > 0).sum()),
        **dict(zip(ACTIONS, counts.tolist())),
        proposal=digest(candidate),
        before=old,
        after=new,
        denominator=valid["gold"].size,
        accepted=int(new > old),
        selected=digest(selected),
        retained=max(old, new),
    )
    return selected, candidate, row


def run(out):
    train, valid = jitter(load("train"), 0.1, 101), jitter(load("valid"), 0.1, 102)
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_bytes((ROOT / "split.json").read_bytes())
    log, checkpoints = [], {}
    for seed in SEEDS:
        initial = init_model(seed)
        checkpoints[f"{seed}_initial"] = initial
        for arm in ARMS:
            parent = initial
            for step in range(1, ROUNDS + 1):
                parent, candidate, row = update(parent, initial, train, valid, arm, seed, step)
                log.append(row)
                if arm == "full":
                    checkpoints[f"{seed}_proposal_{step}"] = candidate
                    checkpoints[f"{seed}_round_{step}"] = parent
            checkpoints[f"{seed}_{arm}"] = parent
        # Common-student assay: only the continuation policy varies. No validation filtering.
        # Same actor states, same initialization, same fit order, one fit per teacher.
        for name in ("initial", "full"):
            x, q, _ = feedback(train, initial, checkpoints[f"{seed}_{name}"])
            checkpoints[f"{seed}_student_{name}"] = fit(initial, x, q, 100 * seed + 1)
        assert digest(checkpoints[f"{seed}_student_initial"]) == digest(
            checkpoints[f"{seed}_proposal_1"]
        )
        print(
            "seed",
            seed,
            "validation hits:",
            [l["retained"] for l in log if l["seed"] == seed and l["arm"] == "full"],
            flush=True,
        )
    write_rows(out / "iterations.csv", log)
    np.savez_compressed(
        out / "models.npz",
        **{f"{name}_{i}": a for name, p in checkpoints.items() for i, a in enumerate(p)},
    )
    scores = {name: int(play(valid, i)[0].sum()) for i, name in enumerate(ACTIONS)}
    (out / "fixed_valid.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")


def get_model(bundle, key):
    return [bundle[f"{key}_{i}"] for i in range(6)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs"))
    run(parser.parse_args().out)
