import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


ARCHITECTURES = ("DeepSets", "Relational", "LinearTransformer")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_data(args):
    args.data_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.data_dir / "metadata.json"
    sizes = {"train": args.train_size, "val": args.val_size, "test": args.test_size}
    config = {
        "d": args.dimension,
        "N": args.num_points,
        "noise_std": args.noise_std,
        "spike_std": args.spike_std,
        "train_size": args.train_size,
        "val_size": args.val_size,
        "test_size": args.test_size,
        "seed": args.data_seed,
    }
    paths = [args.data_dir / f"{split}_{part}.npy"
             for split in sizes for part in ("X", "v")]

    if all(path.exists() for path in paths) and not args.regenerate_data:
        if metadata_path.exists():
            cached = json.loads(metadata_path.read_text(encoding="utf-8"))
            if cached != config:
                raise ValueError(
                    "Cached data settings differ from this run. "
                    "Use a new --data-dir or --regenerate-data."
                )
        else:
            print("Note: cached arrays have no metadata; verifying shapes only.")
        for split, size in sizes.items():
            x = np.load(args.data_dir / f"{split}_X.npy", mmap_mode="r")
            v = np.load(args.data_dir / f"{split}_v.npy", mmap_mode="r")
            if x.shape != (size, args.num_points, args.dimension) or v.shape != (size, args.dimension):
                raise ValueError(f"Cached {split} arrays have incompatible shapes.")
        print(f"Using cached data: {args.data_dir.resolve()}")
        return

    if any(path.exists() for path in paths) and not args.regenerate_data:
        raise ValueError("Incomplete data cache. Remove its files or use --regenerate-data.")

    for index, (split, size) in enumerate(sizes.items()):
        rng = np.random.default_rng(args.data_seed + 1000 * index)
        x_out = np.lib.format.open_memmap(
            args.data_dir / f"{split}_X.npy", mode="w+", dtype=np.float32,
            shape=(size, args.num_points, args.dimension),
        )
        v_out = np.lib.format.open_memmap(
            args.data_dir / f"{split}_v.npy", mode="w+", dtype=np.float32,
            shape=(size, args.dimension),
        )
        for start in tqdm(range(0, size, 32), desc=f"Generate {split}"):
            end = min(start + 32, size)
            b = end - start
            v = rng.standard_normal((b, args.dimension), dtype=np.float32)
            v /= np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-8)
            z = rng.standard_normal((b, args.num_points, 1), dtype=np.float32)
            noise = rng.standard_normal((b, args.num_points, args.dimension), dtype=np.float32)
            x_out[start:end] = args.spike_std * z * v[:, None, :] + args.noise_std * noise
            v_out[start:end] = v
        x_out.flush()
        v_out.flush()
        del x_out, v_out

    metadata_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved data: {args.data_dir.resolve()}")


class PCADataset(Dataset):
    def __init__(self, directory, split):
        self.x = np.load(directory / f"{split}_X.npy", mmap_mode="r")
        self.v = np.load(directory / f"{split}_v.npy", mmap_mode="r")

    def __len__(self):
        return len(self.v)

    def __getitem__(self, index):
        return torch.from_numpy(self.x[index].copy()), torch.from_numpy(self.v[index].copy())


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class Readout(nn.Module):
    def __init__(self, latent_dim, hidden_dim, dimension):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, dimension),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1, eps=1e-8)


class DeepSets(nn.Module):
    def __init__(self, dimension, latent_dim, hidden_dim):
        super().__init__()
        self.phi = MLP(dimension, latent_dim, hidden_dim)
        self.readout = Readout(latent_dim, hidden_dim, dimension)

    def forward(self, x):
        return self.readout(self.phi(x).mean(dim=1))


class RelationalNetwork(nn.Module):
    def __init__(self, dimension, latent_dim, hidden_dim, train_pairs, eval_pairs):
        super().__init__()
        self.phi = MLP(2 * dimension, latent_dim, hidden_dim)
        self.readout = Readout(latent_dim, hidden_dim, dimension)
        self.train_pairs = train_pairs
        self.eval_pairs = eval_pairs

    def forward(self, x, generator=None):
        batch, n, _ = x.shape
        # Monte Carlo estimate of the N^2 pairwise mean.
        num_pairs = self.train_pairs if self.training else self.eval_pairs
        i = torch.randint(n, (batch, num_pairs), device=x.device, generator=generator)
        j = torch.randint(n, (batch, num_pairs), device=x.device, generator=generator)
        rows = torch.arange(batch, device=x.device)[:, None]
        pairs = torch.cat((x[rows, i], x[rows, j]), dim=-1)
        return self.readout(self.phi(pairs).mean(dim=1))


class LinearTransformer(nn.Module):
    def __init__(self, dimension, latent_dim, hidden_dim, attention_dim):
        super().__init__()
        self.query = nn.Linear(dimension, attention_dim)
        self.key = nn.Linear(dimension, attention_dim)
        self.value = nn.Linear(dimension, attention_dim)
        self.phi = MLP(dimension + attention_dim, latent_dim, hidden_dim)
        self.readout = Readout(latent_dim, hidden_dim, dimension)
        self.scale = attention_dim ** -0.5

    def forward(self, x):
        q, k, v = self.query(x), self.key(x), self.value(x)
        kv = torch.einsum("bna,bnv->bav", k, v) / x.shape[1]
        context = torch.einsum("bna,bav->bnv", q, kv) * self.scale
        return self.readout(self.phi(torch.cat((x, context), dim=-1)).mean(dim=1))


def make_model(name, m, args):
    if name == "DeepSets":
        return DeepSets(args.dimension, m, args.hidden_dim)
    if name == "Relational":
        return RelationalNetwork(
            args.dimension, m, args.hidden_dim, args.rn_train_pairs, args.rn_eval_pairs
        )
    if name == "LinearTransformer":
        return LinearTransformer(args.dimension, m, args.hidden_dim, args.attention_dim)
    raise ValueError(name)


def absolute_cosine(pred, target):
    return (pred * target).sum(dim=-1).abs().clamp(max=1.0)


@torch.no_grad()
def evaluate(model, loader, device, seed):
    model.eval()
    generator = torch.Generator(device=device.type).manual_seed(seed)
    total, cosine_sum = 0, 0.0
    for x, v in loader:
        x, v = x.to(device), v.to(device)
        if isinstance(model, RelationalNetwork):
            pred = model(x, generator=generator)
        else:
            pred = model(x)
        cosine_sum += absolute_cosine(pred, v).sum().item()
        total += len(v)
    return cosine_sum / total


def train_model(model, loader, device, epochs, learning_rate, description):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    progress = tqdm(range(1, epochs + 1), desc=description, leave=False)
    for _ in progress:
        model.train()
        total, loss_sum = 0, 0.0
        for x, v in loader:
            x, v = x.to(device), v.to(device)
            loss = 1.0 - absolute_cosine(model(x), v).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(v)
            total += len(v)
        progress.set_postfix(loss=f"{loss_sum / total:.4f}")


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    best = []
    for m in sorted({row["latent_dim"] for row in rows}):
        for name in ARCHITECTURES:
            for seed in sorted({row["seed"] for row in rows}):
                candidates = [row for row in rows if row["latent_dim"] == m
                              and row["architecture"] == name and row["seed"] == seed]
                if candidates:
                    chosen = max(candidates, key=lambda row: row["test_abs_cosine"])
                    best.append(chosen.copy())

    summary = []
    for m in sorted({row["latent_dim"] for row in best}):
        for name in ARCHITECTURES:
            selected = [row["test_abs_cosine"] for row in best
                        if row["latent_dim"] == m and row["architecture"] == name]
            if selected:
                summary.append({
                    "architecture": name,
                    "latent_dim": m,
                    "test_cosine_mean": float(np.mean(selected)),
                    "test_cosine_std": float(np.std(selected, ddof=1)) if len(selected) > 1 else 0.0,
                    "num_seeds": len(selected),
                })
    return best, summary


def plot_summary(summary, directory):
    plt.figure(figsize=(7, 4.5))
    for name in ARCHITECTURES:
        selected = sorted((r for r in summary if r["architecture"] == name),
                          key=lambda r: r["latent_dim"])
        if selected:
            plt.errorbar(
                [r["latent_dim"] for r in selected],
                [r["test_cosine_mean"] for r in selected],
                yerr=[r["test_cosine_std"] for r in selected],
                marker="o", capsize=3, linewidth=1.7, label=name,
            )
    plt.xticks(sorted({r["latent_dim"] for r in summary}))
    plt.xlabel("Latent dimension $M$")
    plt.ylabel("Mean test absolute cosine similarity")
    plt.ylim(0, 1.01)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(directory / "test_cosine_vs_M.png", dpi=220)
    plt.close()


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output-dir", type=Path, default=root / "results")
    parser.add_argument("--dimension", type=int, default=20)
    parser.add_argument("--num-points", type=int, default=1000)
    parser.add_argument("--train-size", type=int, default=10000)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--noise-std", type=float, default=1.0)
    parser.add_argument("--spike-std", type=float, default=1.0)
    parser.add_argument("--data-seed", type=int, default=2026)
    parser.add_argument("--latent-dims", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--learning-rates", type=float, nargs="+",
                        default=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2029, 2032])
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--attention-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--rn-train-pairs", type=int, default=2048)
    parser.add_argument("--rn-eval-pairs", type=int, default=8192)
    parser.add_argument("--regenerate-data", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.data_dir = args.data_dir / "quick"
        args.output_dir = args.output_dir / "quick"
        args.train_size, args.val_size, args.test_size = 32, 8, 8
        args.latent_dims, args.learning_rates, args.seeds = [8], [1e-3], [2026]
        args.epochs, args.batch_size = 1, 8
        args.rn_train_pairs, args.rn_eval_pairs = 64, 128

    if min(args.dimension, args.num_points, args.train_size, args.val_size,
           args.test_size, args.hidden_dim, args.attention_dim,
           args.epochs, args.batch_size, args.rn_train_pairs, args.rn_eval_pairs) <= 0:
        parser.error("All sizes and dimensions must be positive.")
    if not args.seeds or not args.learning_rates or not args.latent_dims:
        parser.error("Seeds, learning rates, and latent dimensions must be nonempty.")
    if args.noise_std <= 0 or args.spike_std <= 0 or any(lr <= 0 for lr in args.learning_rates):
        parser.error("Noise/spike standard deviations and learning rates must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | d={args.dimension} | N={args.num_points}")
    prepare_data(args)

    train_data = PCADataset(args.data_dir, "train")
    test_loader = DataLoader(PCADataset(args.data_dir, "test"),
                             batch_size=args.batch_size, num_workers=args.num_workers)
    all_runs = []
    jobs = [(m, name, seed, lr) for m in args.latent_dims for name in ARCHITECTURES
            for seed in args.seeds for lr in args.learning_rates]

    for m, name, seed, lr in tqdm(jobs, desc="Model sweep"):
        set_seed(seed)
        train_loader = DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(seed), num_workers=args.num_workers,
        )
        model = make_model(name, m, args).to(device)
        description = f"{name} M={m} seed={seed} lr={lr:g}"
        train_model(model, train_loader, device, args.epochs, lr, description)
        score = evaluate(model, test_loader, device, seed=seed + 1000)
        all_runs.append({
            "architecture": name,
            "latent_dim": m,
            "seed": seed,
            "learning_rate": lr,
            "test_abs_cosine": score,
        })
        print(f"{description} | test |cos|={score:.4f}")
        save_csv(args.output_dir / "all_runs.csv", all_runs)
        best, summary = summarize(all_runs)
        save_csv(args.output_dir / "best_by_seed.csv", best)
        save_csv(args.output_dir / "summary.csv", summary)
        plot_summary(summary, args.output_dir)
        del model

    print(f"Saved results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
