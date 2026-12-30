"""Memory controller and box-only replay. No identity, trajectory index or future in decide()."""

import numpy as np

ACTIONS = ("last", "half", "keep", "stop")
DIM = 12
DEPTH = 6


def jitter(data, sigma, seed):
    """Independent centre perturbations in units of the corresponding width / height."""
    out = dict(data)
    rng = np.random.default_rng(seed)
    for key in ("init", "boxes"):
        x = out[key] = data[key].copy()
        x[..., :2] += sigma * x[..., 2:] * rng.normal(size=x[..., :2].shape)
    return out


def start(initial):
    # State = current box, previous box, velocity carried into this observation.
    return initial[:, 2], initial[:, 1], initial[:, 1, :2] - initial[:, 0, :2]


def features(state):
    x, prev, vel = state
    scale = np.maximum(x[..., 2:], 0.001)
    raw = (x[..., :2] - prev[..., :2]) / scale
    v = vel / scale
    delta = raw - v
    wh = np.log(np.maximum(prev[..., 2:], 0.001) / scale)
    # Absolute components, speed, innovation magnitude, change in box shape.
    f = np.concatenate(
        [
            abs(raw),
            abs(v),
            abs(delta),
            abs(wh),
            np.linalg.norm(raw, axis=-1, keepdims=True),
            np.linalg.norm(v, axis=-1, keepdims=True),
            np.linalg.norm(delta, axis=-1, keepdims=True),
            np.sum(raw * v, axis=-1, keepdims=True),
        ],
        axis=-1,
    )
    return np.arcsinh(np.clip(f, -8.0, 8.0))


def velocities(state):
    x, prev, vel = state
    raw = x[..., :2] - prev[..., :2]
    return np.stack((raw, (raw + vel) * 0.5, vel, np.zeros_like(raw)), axis=-2)


def choose(state, policy):
    if isinstance(policy, int):
        return np.full(state[0].shape[:-1], policy, dtype=int)
    return forward(features(state), policy).argmax(-1)


def advance(state, action, candidates):
    """Apply one memory choice, then observe the next set of boxes. No ID lookup."""
    x = state[0]
    v = np.take_along_axis(velocities(state), action[..., None, None], -2)[..., 0, :]
    p = x[..., :2] + v
    # Nearest centre in normalized image coordinates, no appearance or ID features.
    distance = (candidates[..., 0] - p[..., 0, None]) ** 2 + (
        candidates[..., 1] - p[..., 1, None]
    ) ** 2
    distance = np.where(candidates[..., 2] > 0, distance, np.inf)
    idx = distance.argmin(-1)
    box = np.take_along_axis(candidates, idx[..., None, None], -2)[..., 0, :]
    return (box, x, v), idx


def play(data, policy):
    state = start(data["init"])
    actions, ids = [], []
    for t in range(DEPTH):
        a = choose(state, policy)
        state, idx = advance(state, a, data["boxes"][:, t])
        actions.append(a)
        ids.append(idx)
    # Ground truth appears only after the replay.
    return np.stack(ids, 1) == data["gold"], np.stack(actions, 1)


def feedback(data, actor, teacher, horizon=3):
    """For each actor state try every memory rule, then let teacher run h-1 steps."""
    state = start(data["init"])
    n = len(data["init"])
    xs, ys, choices = [], [], []
    for t in range(DEPTH):
        a = choose(state, actor)
        choices.append(a)
        xs.append(features(state))
        branch = tuple(np.repeat(x[:, None, :], 4, axis=1) for x in state)
        b = np.broadcast_to(np.arange(4), (n, 4))
        hit = np.zeros((n, 4))
        h = min(horizon, DEPTH - t)
        for j in range(h):
            if j:
                b = choose(branch, teacher)
            branch, idx = advance(branch, b, data["boxes"][:, t + j, None])
            hit += idx == data["gold"][:, t + j, None]
            if j == 0:
                # Reuse only the chosen first transition; never inject the correct box.
                state = tuple(z[np.arange(n), a] for z in branch)
        ys.append(hit / h)
    return np.concatenate(xs), np.concatenate(ys), np.stack(choices, 1)


def init_model(seed):
    """The zero output head gives action 0 on ties, i.e. the last displacement."""
    rng = np.random.default_rng(seed)
    return [
        rng.normal(size=(DIM, 24)) / np.sqrt(DIM),
        np.zeros(24),
        rng.normal(size=(24, 12)) / np.sqrt(24),
        np.zeros(12),
        np.zeros((12, 4)),
        np.zeros(4),
    ]


def forward(x, p, cache=False):
    h1 = np.tanh(x @ p[0] + p[1])
    h2 = np.tanh(h1 @ p[2] + p[3])
    y = h2 @ p[4] + p[5]
    return (y, h1, h2) if cache else y


def loss_grad(p, x, returns):
    """MSE against the within-state centred action returns."""
    y, h1, h2 = forward(x, p, cache=True)
    residual = y - (returns - returns.mean(1, keepdims=True))
    dy = (2 / residual.size) * residual
    db = (dy @ p[4].T) * (1 - h2 * h2)
    da = (db @ p[2].T) * (1 - h1 * h1)
    return np.mean(residual**2), [x.T @ da, da.sum(0), h1.T @ db, db.sum(0), h2.T @ dy, dy.sum(0)]


def fit(parent, x, returns, seed, epochs=3, batch=256, rate=0.003):
    """Reset Adam moments for each candidate. All controls use the same batch order."""
    rng = np.random.default_rng(seed)
    p = [w.copy() for w in parent]
    m, v = [np.zeros_like(w) for w in p], [np.zeros_like(w) for w in p]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for pos in range(0, len(x), batch):
            ix = order[pos : pos + batch]
            _, grad = loss_grad(p, x[ix], returns[ix])
            step += 1
            for k, g in enumerate(grad):
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                p[k] -= rate * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
    return p
