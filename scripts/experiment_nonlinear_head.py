"""Row-level screen: can a small non-linear head separate iPhone fills from hard clean patches?

4 joint folds over cases and untouched photos, on the cached ViT-B rows plus the untouched-photo
rows mined by scripts/experiment_hard_negatives.py (run that first). It compares the linear head
with one-hidden-layer heads on held-out rows only; no whole-image maps are computed. Results go to
output/hardneg/nonlinear_screen.json.

Usage: python scripts/experiment_nonlinear_head.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "output" / "hardneg"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from experiment_hard_negatives import DEVICE, Rows, fit  # noqa: E402
from train_patch_head import APPLE, untouched_photos  # noqa: E402

CACHE = REPO / "output/vitb/context_rows"
MINED = REPO / "output/hardneg/mined"
FOLDS = 4
case_dirs = [c for c in sorted(APPLE.glob("case_*")) if list(c.glob("original.*")) and list(c.glob("edited.*"))]
cases = [c.name for c in case_dirs]
photo_paths = untouched_photos()
photos = [p.name for p in photo_paths]
rows = Rows()
blocks = []
for c in cases:
    d = np.load(CACHE / f"{c}_edited.npz")
    blocks.append((d["features"], d["labels"], c, "edit"))
    d = np.load(CACHE / f"{c}_original.npz")
    blocks.append((d["features"], d["labels"], c, "orig"))
for p in photo_paths:
    d = np.load(CACHE / f"untouched_{p.stem}.npz")
    blocks.append((d["features"], d["labels"], p.name, "untouched"))
    f = np.load(MINED / f"mined_untouched_{p.stem}.npz")["features"]
    blocks.append((f, np.zeros(len(f), dtype=np.float32), p.name, "mined"))
rows.add(blocks)
del blocks
n = len(rows.y)
fold = np.array([{**{c: i % FOLDS for i, c in enumerate(cases)}, **{p: i % FOLDS for i, p in enumerate(photos)}}[s]
                 for s in rows.source])
print(n, "rows", DEVICE, flush=True)


def fit_mlp(index, hidden, decay, drop, epochs=12, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    idx = torch.from_numpy(index).to(DEVICE)
    y = torch.from_numpy(rows.y[index]).to(DEVICE)
    pos = float(y.mean())
    sw = torch.where(y > 0.5, 0.5 / pos, 0.5 / (1 - pos))
    s1 = torch.zeros(rows.x.shape[1], dtype=torch.float64, device=DEVICE)
    s2 = torch.zeros_like(s1)
    for a in range(0, len(index), 32768):
        xb = rows.x[idx[a:a + 32768]].double()
        s1 += xb.sum(0)
        s2 += (xb * xb).sum(0)
    mean = (s1 / len(index)).float()
    scale = (torch.sqrt((s2 / len(index) - (s1 / len(index)) ** 2).clamp_min(0)) + 1e-6).float()
    net = torch.nn.Sequential(torch.nn.Dropout(drop), torch.nn.Linear(rows.x.shape[1], hidden), torch.nn.GELU(),
                              torch.nn.Linear(hidden, 1)).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    steps = epochs * (len(index) // 4096 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(index), device=DEVICE, generator=gen)
        for a in range(0, len(index), 4096):
            b = perm[a:a + 4096]
            x = (rows.x[idx[b]].float() - mean) / scale
            loss = (sw[b] * torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(1), y[b], reduction="none")).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    return lambda x: net((x - mean) / scale).squeeze(1)


def fit_linear(index):
    mean, scale, w, b = fit(rows, index)
    return lambda x: ((x - mean) / scale) @ w + b


@torch.no_grad()
def predict(model, index):
    idx = torch.from_numpy(index).to(DEVICE)
    return np.concatenate([torch.sigmoid(model(rows.x[idx[a:a + 32768]].float())).cpu().numpy()
                           for a in range(0, len(index), 32768)])


def auroc(pos, neg):
    s = np.r_[pos, neg]
    r = np.empty(len(s))
    r[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


CONFIGS = {
    "linear": ("lin", False), "linear+mined": ("lin", True),
    "mlp64+mined": ((64, 1e-2, 0.2), True), "mlp256": ((256, 1e-2, 0.2), False), "mlp256+mined": ((256, 1e-2, 0.2), True),
    "mlp256+mined wd.1 drop.5": ((256, 1e-1, 0.5), True), "mlp1024+mined": ((1024, 1e-2, 0.2), True),
    "mlp256+mined nodrop": ((256, 1e-2, 0.0), True),
}
group = lambda c: {"A": "reshare", "B": "galaxy", "C": "old_iphone", "D": "old_iphone", "E": "E"}[c[5]]
results = {}
for name, (spec, mined) in CONFIGS.items():
    t = time.time()
    p = np.full(n, np.nan, dtype=np.float32)
    for k in range(FOLDS):
        train = np.flatnonzero((fold != k) & (mined | (rows.kind != "mined")))
        model = fit_linear(train) if spec == "lin" else fit_mlp(train, *spec)
        test = np.flatnonzero(fold == k)
        p[test] = predict(model, test)
    within = {}
    for c in cases:
        m = (rows.source == c) & (rows.kind == "edit")
        within.setdefault(group(c), []).append(auroc(p[m][rows.y[m] > 0.5], p[m][rows.y[m] < 0.5]))
    iphone_fill = p[np.array([s in cases and group(s) in ("old_iphone", "E") for s in rows.source]) & (rows.y > 0.5)]
    un = np.array([s in photos for s in rows.source])
    tops = [np.sort(p[(rows.source == ph) & (rows.kind == "untouched")])[-16:].mean() for ph in photos]
    res = {
        "within_galaxy": np.mean(within["galaxy"]), "within_old_iphone": np.mean(within["old_iphone"]), "within_E": np.mean(within["E"]),
        "iphone_fill_vs_hard_clean": auroc(iphone_fill, p[un & (rows.kind == "mined")]),
        "iphone_fill_vs_random_clean": auroc(iphone_fill, p[un & (rows.kind == "untouched")]),
        "untouched_top_median": float(np.median(tops)), "hard_clean_mean_p": float(p[un & (rows.kind == "mined")].mean()),
        "iphone_fill_mean_p": float(iphone_fill.mean()), "seconds": time.time() - t,
    }
    results[name] = res
    print(name, {k: round(float(v), 3) for k, v in res.items()}, flush=True)
    (OUT / "nonlinear_screen.json").write_text(json.dumps(results, indent=1))
