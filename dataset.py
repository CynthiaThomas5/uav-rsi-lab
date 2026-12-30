"""A small, unofficial tracking task using only public AerialMind boxes."""

import json
import re
import zipfile
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

REV = "2ef80b52bf16d4125b2327c60bf062e854957a15"
URL = f"https://huggingface.co/datasets/shawnliang0420/AerialMind/resolve/{REV}/labels_with_ids.zip"
SHA = "c604ae434e36c3e1cc2d4feddc85ceb230f915d61d1ace88e3eb61ba6314cd21"
ROOT = Path(__file__).resolve().parent / "data"
ZIP = ROOT / "labels_with_ids.zip"
# Group the clip prefixes in the official in-domain test list.
HOLDOUT = {9, 73, 77, 88, 119, 120, 161, 188, 201, 249, 297, 306, 355, 370}
STRIDE, STEPS, CAP = 12, 6, 64


def split_groups(groups):
    vis = sorted(g for g in groups if g.startswith("uav"))
    test = [g for g in vis if int(g[3:]) in HOLDOUT]
    dev = sorted(set(vis) - set(test), key=lambda g: sha256(("rsi1" + g).encode()).hexdigest())
    return {
        "train": dev[10:],
        "valid": dev[:10],
        "test": test,
        "transfer": sorted(g for g in groups if g.startswith("M")),
    }


def download():
    """The file can also be placed manually. Never execute code from the archive."""
    import subprocess

    ROOT.mkdir(exist_ok=True)
    if not ZIP.exists():
        tmp = ZIP.with_suffix(".part")
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "--max-time", "300", URL, "-o", str(tmp)], check=True
        )
        if sha256(tmp.read_bytes()).hexdigest() != SHA:
            raise ValueError("unexpected download checksum")
        tmp.replace(ZIP)
    if sha256(ZIP.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Check {ZIP} against the published digest")


def frames(z, names):
    """Keep grid times. Reject invalid rows and ambiguous identities."""
    out = {}
    for tick, path in sorted(names):
        if (tick - 1) % STRIDE:
            continue
        a = np.fromstring(z.read(path).decode(), sep=" ").reshape(-1, 6)
        a = a[np.isfinite(a).all(1) & (a[:, 4:] > 0).all(1) & (a[:, 1] >= 0)]
        if len(a) >= 2 and len(np.unique(a[:, 1])) == len(a):
            out[tick] = a[:, 1:]
    return out


def sample(z, clips, group):
    """Uniform capped sample without replacement from all eligible (clip, start, ID)."""
    seed = int(sha256(group.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    pool, bank = [], {}
    for clip, names in sorted(clips.items()):
        rows = bank[clip] = frames(z, names)
        for start in sorted(rows):
            ticks = range(start, start + (STEPS + 3) * STRIDE, STRIDE)
            if not all(t in rows for t in ticks):
                continue
            common = set(rows[start][:, 0])
            for t in ticks[1:]:
                common.intersection_update(rows[t][:, 0])
            pool.extend((clip, start, target) for target in sorted(common))
    if not pool:
        return []
    examples = []
    for ix in rng.choice(len(pool), min(len(pool), CAP), replace=False):
        clip, start, target = pool[ix]
        seq = [bank[clip][start + j * STRIDE] for j in range(STEPS + 3)]
        # The three initialization boxes are given. Subsequent choices never see IDs.
        init = [a[a[:, 0] == target][0, 1:] for a in seq[:3]]
        future, gold = [], []
        for a in seq[3:]:
            b = a[rng.permutation(len(a))]
            future.append(b[:, 1:])
            gold.append(int(np.flatnonzero(b[:, 0] == target)[0]))
        examples.append((init, future, gold, group))
    return examples


def pack(examples):
    # Only padded rows have zero width. Positions and sizes are image fractions.
    init, framesets, gold, names = zip(*examples)
    size = max(len(a) for seq in framesets for a in seq)
    boxes = np.zeros((len(init), STEPS, size, 4))
    for i, seq in enumerate(framesets):
        for t, a in enumerate(seq):
            boxes[i, t, : len(a)] = a
    return {
        "init": np.asarray(init),
        "boxes": boxes,
        "gold": np.array(gold),
        "group": np.array(names),
    }


def prepare():
    download()
    groups = defaultdict(lambda: defaultdict(list))
    with zipfile.ZipFile(ZIP) as z:
        for path in z.namelist():
            m = re.fullmatch(r"labels_with_ids/(uav\d+_\d+_v|M\d+)/(\d+)\.txt", path)
            if m:
                clip = m[1]
                groups[clip.split("_")[0]][clip].append((int(m[2]), path))
        meta = {
            "sha256": SHA,
            "revision": REV,
            "stride": STRIDE,
            "steps": STEPS,
            "cap": CAP,
            "splits": {},
        }
        for name, keys in split_groups(groups).items():
            samples, counts = [], {}
            for g in keys:
                ex = sample(z, groups[g], g)
                counts[g] = len(ex)
                samples.extend(ex)
            meta["splits"][name] = counts
            print(
                name,
                len(keys),
                "groups,",
                len(samples),
                "episodes, empty:",
                [k for k in counts if not counts[k]],
                flush=True,
            )
            np.savez_compressed(ROOT / (name + ".npz"), **pack(samples))
    (ROOT / "split.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load(split):
    with np.load(ROOT / (split + ".npz"), allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    prepare()
