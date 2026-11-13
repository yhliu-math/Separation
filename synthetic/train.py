import argparse
import csv
import itertools
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm


D = 4
Q = 4
ETA = 0.2
L = math.comb(D + Q - 1, Q) - math.comb(D + Q - 3, Q - 2)
N_LIST = (30, 40, 50, 60, 70)
MODELS = ("DeepSets", "Relational", "LinearTransformer")
DATA_SEED = 3003

GAMMA = (
    (-1) ** (Q // 2 - 1)
    * math.gamma(D / 2)
    * math.gamma((Q - 1) / 2)
    / (2 * math.pi * math.gamma((D + Q + 1) / 2))
)
BETA = ETA / D * math.gamma(D / 2) / (math.sqrt(math.pi) * math.gamma((D + 1) / 2))
C = D * math.sqrt(L) / (ETA**2 * GAMMA)


def harmonic_basis():
    def multi_indices(degree):
        return [a for a in itertools.product(range(degree + 1), repeat=D) if sum(a) == degree]

    def sphere_moment(alpha):
        if any(a % 2 for a in alpha):
            return 0.0
        halves = [a // 2 for a in alpha]
        numerator = math.prod(math.prod(range(1, 2 * k, 2)) for k in halves)
        denominator = math.prod(D + 2 * j for j in range(sum(halves)))
        return numerator / denominator

    indices = multi_indices(Q)
    lower = multi_indices(Q - 2)
    lower_index = {alpha: i for i, alpha in enumerate(lower)}
    laplacian = np.zeros((len(lower), len(indices)))
    for j, alpha in enumerate(indices):
        for i in range(D):
            if alpha[i] >= 2:
                beta = list(alpha)
                beta[i] -= 2
                laplacian[lower_index[tuple(beta)], j] += alpha[i] * (alpha[i] - 1)

    _, values, vh = np.linalg.svd(laplacian, full_matrices=True)
    null_basis = vh[np.sum(values > 1e-10):].T
    gram = np.empty((len(indices), len(indices)))
    for i, alpha in enumerate(indices):
        for j, beta in enumerate(indices):
            gram[i, j] = sphere_moment(tuple(a + b for a, b in zip(alpha, beta)))
    gram = null_basis.T @ gram @ null_basis
    whiten = np.linalg.inv(np.linalg.cholesky(gram).T)
    return np.asarray(indices), null_basis @ whiten


def sample_sphere(rng, n, dimension):
    x = rng.normal(size=(n, dimension))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def generate_data(path, count):
    indices, basis = harmonic_basis()

    def harmonics(x):
        monomials = np.stack([np.prod(x ** alpha, axis=-1) for alpha in indices], axis=-1)
        return monomials @ basis

    def sample_measure(rng, a, b, n):
        chunks, accepted = [], 0
        while accepted < n:
            candidates = sample_sphere(rng, max(128, int(1.6 * (n - accepted))), D)
            density = 1 + ETA * (candidates @ b) + (ETA / math.sqrt(L)) * (harmonics(candidates) @ a)
            mask = rng.random(len(candidates)) < np.clip(density / (1 + 2 * ETA), 0, 1)
            selected = candidates[mask]
            chunks.append(selected)
            accepted += len(selected)
        return np.concatenate(chunks, axis=0)[:n]

    payload = {"data_seed": np.asarray(DATA_SEED)}
    for split, seed in (("train", DATA_SEED), ("test", DATA_SEED + 1)):
        rng = np.random.default_rng(seed)
        xs = {n: np.empty((count, n, D), dtype=np.float32) for n in N_LIST}
        ys = {n: np.empty(count, dtype=np.float64) for n in N_LIST}
        a_values = np.empty((count, L), dtype=np.float32)
        b_values = np.empty((count, D), dtype=np.float32)

        for i in tqdm(range(count), desc=f"Generate {split}", leave=False):
            a = sample_sphere(rng, 1, L)[0]
            b = sample_sphere(rng, 1, D)[0]
            a_values[i], b_values[i] = a, b
            for n in N_LIST:
                x = sample_measure(rng, a, b, n)
                m = x.mean(axis=0)
                xs[n][i] = x.astype(np.float32)
                ys[n][i] = C * (np.abs(x @ m).mean() - BETA)

        payload[f"{split}_A"] = a_values
        payload[f"{split}_b"] = b_values
        for n in N_LIST:
            payload[f"{split}_X_{n}"] = xs[n]
            payload[f"{split}_y_{n}"] = ys[n]

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    print(f"Saved data: {path}")


def load_data(path, device):
    with np.load(path) as data:
        for split in ("train", "test"):
            for n in N_LIST:
                if f"{split}_X_{n}" not in data or f"{split}_y_{n}" not in data:
                    raise ValueError(f"Missing {split} data for N={n} in {path}")

        train_y = np.concatenate([data[f"train_y_{n}"] for n in N_LIST])
        mean, std = float(train_y.mean()), float(train_y.std())
        if std <= 0:
            raise ValueError("Training targets have zero standard deviation.")

        result = {}
        for split in ("train", "test"):
            result[split] = {}
            for n in N_LIST:
                x = torch.from_numpy(np.asarray(data[f"{split}_X_{n}"], dtype=np.float32).copy()).to(device)
                y = torch.from_numpy(
                    np.asarray((data[f"{split}_y_{n}"] - mean) / std, dtype=np.float32).copy()
                ).to(device)
                result[split][n] = x, y

    print(f"Loaded {path} | train={len(result['train'][70][0])}, "
          f"test={len(result['test'][70][0])}, y_mean={mean:.3f}, y_std={std:.3f}")
    return result


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, width), nn.ReLU(), nn.Linear(width, out_dim))

    def forward(self, x):
        return self.net(x)


class SetModel(nn.Module):
    def __init__(self, kind, latent_dim, width=64):
        super().__init__()
        self.kind = kind
        in_dim = {"DeepSets": D, "Relational": 2 * D, "LinearTransformer": 1}[kind]
        self.phi1 = MLP(in_dim, latent_dim, width)
        self.phi2 = MLP(latent_dim, 1, width)

    def forward(self, x):
        if self.kind == "DeepSets":
            z = self.phi1(x).mean(dim=1)
        elif self.kind == "Relational":
            b, n, d = x.shape
            xi = x[:, :, None, :].expand(b, n, n, d)
            xj = x[:, None, :, :].expand(b, n, n, d)
            z = self.phi1(torch.cat((xi, xj), dim=-1)).mean(dim=(1, 2))
        else:
            m = x.mean(dim=1)
            attention = (x * m[:, None, :]).sum(dim=-1, keepdim=True)
            z = self.phi1(attention).mean(dim=1)
        return self.phi2(z).squeeze(-1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def test_mse(model, x, y, batch_size):
    model.eval()
    total = 0.0
    for i in range(0, len(x), batch_size):
        pred = model(x[i:i + batch_size])
        total += F.mse_loss(pred, y[i:i + batch_size], reduction="sum").item()
    return total / len(x)


def fit(kind, m, lr, seed, dataset, args, device):
    set_seed(seed)
    model = SetModel(kind, m, args.hidden_width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    sampler = random.Random(seed + 111)
    sample_rng = torch.Generator().manual_seed(seed + 222)
    train = dataset["train"]
    n_train = len(train[70][0])
    steps = args.steps_per_epoch or math.ceil(n_train * len(N_LIST) / args.batch_size)

    bar = tqdm(range(args.epochs), desc=f"{kind} M={m} lr={lr:g} seed={seed}", leave=False)
    for epoch in bar:
        model.train()
        epoch_loss = 0.0
        for _ in range(steps):
            n = sampler.choice(N_LIST)
            x, y = train[n]
            ids = torch.randint(n_train, (args.batch_size,), generator=sample_rng).to(device)
            loss = F.mse_loss(model(x[ids]), y[ids])
            if not torch.isfinite(loss):
                return float("inf"), float("inf")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        bar.set_postfix(loss=f"{epoch_loss / steps:.4f}")

    train_loss = test_mse(model, *train[70], args.batch_size)
    test_loss = test_mse(model, *dataset["test"][70], args.batch_size)
    return train_loss, test_loss


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    best = []
    for m in sorted({r["latent_dim"] for r in rows}):
        for kind in MODELS:
            for seed in sorted({r["seed"] for r in rows}):
                selected = [r for r in rows if r["latent_dim"] == m
                            and r["architecture"] == kind and r["seed"] == seed]
                if selected:
                    best.append(min(selected, key=lambda r: r["test_mse_n70"]))

    summary = []
    for m in sorted({r["latent_dim"] for r in best}):
        for kind in MODELS:
            items = [r for r in best if r["latent_dim"] == m and r["architecture"] == kind]
            if items:
                losses = np.array([r["test_mse_n70"] for r in items])
                summary.append({
                    "architecture": kind,
                    "latent_dim": m,
                    "test_mse_mean": float(losses.mean()),
                    "test_mse_std": float(losses.std(ddof=1)) if len(losses) > 1 else 0.0,
                    "num_seeds": len(items),
                })
    return best, summary


def plot_results(summary, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    for ax, kind in zip(axes, MODELS):
        selected = sorted((r for r in summary if r["architecture"] == kind),
                          key=lambda r: r["latent_dim"])
        if selected:
            ms = [r["latent_dim"] for r in selected]
            means = [r["test_mse_mean"] for r in selected]
            stds = [r["test_mse_std"] for r in selected]
            ax.errorbar(ms, means, yerr=stds, marker="o", linewidth=1.6, capsize=3)
            ax.set_xticks(ms)
        ax.set_title(kind)
        ax.set_xlabel("Latent dimension $M$")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Test MSE ($N=70$, standardized target)")
    fig.tight_layout()
    fig.savefig(out_dir / "test_loss_vs_M.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    old_data = root / "hard_functional_d4_data.npz"
    default_data = old_data if old_data.exists() else root / "data" / old_data.name
    parser.add_argument("--data-file", type=Path, default=default_data)
    parser.add_argument("--output-dir", type=Path, default=root / "results")
    parser.add_argument("--n-measures", type=int, default=500)
    parser.add_argument("--regenerate-data", action="store_true")
    parser.add_argument("--latent-dims", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[5e-2, 1e-2, 5e-3, 1e-3, 5e-4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2029, 2032, 2035, 2038])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-width", type=int, default=64)
    parser.add_argument("--steps-per-epoch", type=int, default=0)
    args = parser.parse_args()

    if args.n_measures < 2 or min(args.epochs, args.batch_size, args.hidden_width) <= 0:
        parser.error("Invalid dataset or training settings.")
    if not args.latent_dims or min(args.latent_dims) <= 0:
        parser.error("All latent dimensions must be positive.")
    if not args.learning_rates or min(args.learning_rates) <= 0:
        parser.error("All learning rates must be positive.")
    if not args.seeds or args.steps_per_epoch < 0:
        parser.error("Invalid seeds or number of steps.")

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                          else "cpu")
    print(f"Device: {device}")
    if args.regenerate_data or not args.data_file.exists():
        generate_data(args.data_file, args.n_measures)
    dataset = load_data(args.data_file, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    sweep = [(m, kind, seed, lr) for m in args.latent_dims for kind in MODELS
             for seed in args.seeds for lr in args.learning_rates]

    start = time.time()
    for m, kind, seed, lr in tqdm(sweep, desc="Training sweep"):
        train_loss, test_loss = fit(kind, m, lr, seed, dataset, args, device)
        rows.append({
            "architecture": kind, "latent_dim": m, "seed": seed,
            "learning_rate": lr, "train_mse_n70": train_loss,
            "test_mse_n70": test_loss,
        })
        write_csv(args.output_dir / "all_runs.csv", rows)
        print(f"{kind:18s} M={m:2d} seed={seed} lr={lr:g} test_MSE={test_loss:.5g}")

    best, summary = summarize(rows)
    write_csv(args.output_dir / "best_by_seed.csv", best)
    write_csv(args.output_dir / "summary.csv", summary)
    plot_results(summary, args.output_dir)
    print("\nFinal test MSE (N=70):")
    for r in summary:
        print(f"{r['architecture']:18s} M={r['latent_dim']:2d}  "
              f"{r['test_mse_mean']:.6g} +/- {r['test_mse_std']:.6g}")
    print(f"Saved results to {args.output_dir}")
    print(f"Elapsed: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
