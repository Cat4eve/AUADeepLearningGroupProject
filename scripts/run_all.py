import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiments import run_lenet_suite, run_mlp_suite
from src.models import SparseLeNet5, SparseMLP
from src.prune_utils import prune_lenet5, prune_mlp
from src.trainer import get_device


def _sync(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _time_eval_ms(model, x: torch.Tensor, device: torch.device, warmup: int = 20, iters: int = 100) -> float:
    model = model.to(device).eval()
    x = x.to(device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x)
        _sync(device)
        return 1000.0 * (time.perf_counter() - t0) / iters


def _time_train_step_ms(model, x: torch.Tensor, y: torch.Tensor, device: torch.device, warmup: int = 15, iters: int = 80) -> float:
    model = model.to(device).train()
    x, y = x.to(device), y.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        (F.cross_entropy(model(x), y) + model.regularization()).backward()
        opt.step()
        model.constrain_parameters()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        (F.cross_entropy(model(x), y) + model.regularization()).backward()
        opt.step()
        model.constrain_parameters()
    _sync(device)
    return 1000.0 * (time.perf_counter() - t0) / iters


def benchmark_model_pair(arch: str, state_cpu: dict, mults: tuple, num_train: int, device: torch.device, batch_size: int = 256, method: str = "hard_concrete") -> dict:
    lambdas = tuple(m / float(num_train) for m in mults)
    cls, prune_fn = (SparseMLP, prune_mlp) if arch == "mlp" else (SparseLeNet5, prune_lenet5)
    dense = cls(method="dense")
    sparse = cls(method=method, l0_lambdas=lambdas)
    sparse.load_state_dict(state_cpu)
    pruned = prune_fn(sparse)

    x = torch.randn(batch_size, 1, 28, 28)
    y = torch.randint(0, 10, (batch_size,))
    with torch.no_grad():
        _ = dense.to(device).eval()(x[:2].to(device))
        _ = sparse.to(device).eval()(x[:2].to(device))

    train_dense = _time_train_step_ms(dense, x, y, device)
    train_sparse = _time_train_step_ms(sparse, x, y, device)
    results = {
        "train_dense_ms": train_dense,
        "train_l0_ms": train_sparse,
        "train_overhead_pct": 100.0 * (train_sparse - train_dense) / train_dense,
    }
    devs = [device.type, "cpu"] if device.type != "cpu" else ["cpu"]
    for dev_name in devs:
        d = torch.device(dev_name)
        t_dense = _time_eval_ms(dense, x, d)
        t_mask = _time_eval_ms(sparse, x, d)
        t_pruned = _time_eval_ms(pruned, x, d)
        results[f"eval_{dev_name}_dense_ms"] = t_dense
        results[f"eval_{dev_name}_l0_masked_ms"] = t_mask
        results[f"eval_{dev_name}_pruned_ms"] = t_pruned
        results[f"eval_{dev_name}_speedup"] = t_dense / t_pruned if t_pruned > 0 else 1.0
    return results


def run_latency_suite(results_dir: Path, device: torch.device) -> Path:
    ckpt_dir = results_dir / "checkpoints"
    targets = [
        ("mlp", "fashion_mnist", "hard_concrete", (0.1,), "mlp_fashion_mnist_hard_concrete_m0.1_s0.pt"),
        ("mlp", "fashion_mnist", "hard_concrete", (0.05, 0.5, 1.0), "mlp_fashion_mnist_hard_concrete_msep_s0.pt"),
        ("mlp", "fashion_mnist", "hard_concrete", (0.5,), "mlp_fashion_mnist_hard_concrete_m0.5_s0.pt"),
        ("mlp", "fashion_mnist", "hard_concrete", (2.0,), "mlp_fashion_mnist_hard_concrete_m2.0_s0.pt"),
        ("mlp", "fashion_mnist", "sparse_vd", (0.25,), "mlp_fashion_mnist_sparse_vd_m0.25_s0.pt"),
        ("mlp", "mnist", "hard_concrete", (0.1,), "mlp_mnist_hard_concrete_m0.1_s0.pt"),
        ("mlp", "mnist", "sparse_vd", (1.0,), "mlp_mnist_sparse_vd_m1.0_s0.pt"),
        ("lenet5", "mnist", "hard_concrete", (0.1,), "lenet5_mnist_hard_concrete_m0.1_s0.pt"),
        ("lenet5", "mnist", "hard_concrete", (10.0, 0.5, 0.1, 0.1), "lenet5_mnist_hard_concrete_msep_s0.pt"),
        ("lenet5", "mnist", "sparse_vd", (1.0,), "lenet5_mnist_sparse_vd_m1.0_s0.pt"),
        ("lenet5", "fashion_mnist", "hard_concrete", (0.1,), "lenet5_fashion_mnist_hard_concrete_m0.1_s0.pt"),
        ("lenet5", "fashion_mnist", "hard_concrete", (10.0, 0.5, 0.1, 0.1), "lenet5_fashion_mnist_hard_concrete_msep_s0.pt"),
        ("lenet5", "fashion_mnist", "sparse_vd", (1.0,), "lenet5_fashion_mnist_sparse_vd_m1.0_s0.pt"),
    ]
    out = []
    for arch, ds, method, mults, fname in targets:
        path = ckpt_dir / fname
        if not path.exists():
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        res = benchmark_model_pair(arch, state, mults, 60000, device, batch_size=256, method=method)
        res.update(arch=arch, dataset=ds, method=method, l0_mults=list(mults))
        out.append(res)
        print(f"[Latency] {arch} {ds} {method} m={mults} -> overhead={res['train_overhead_pct']:+.1f}% | MPS={res.get('eval_mps_speedup', 1.0):.2f}x | CPU={res['eval_cpu_speedup']:.2f}x", flush=True)
    out_path = results_dir / "latency_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Run L0 Regularization experiments.")
    parser.add_argument("--suite", choices=["all", "mlp", "lenet", "latency"], default="all")
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--mlp-epochs", type=int, default=100)
    parser.add_argument("--lenet-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running on device: {device}", flush=True)

    if args.suite in ("all", "mlp"):
        run_mlp_suite(args.data_root, results_dir, device, args.mlp_epochs, args.batch_size)
    if args.suite in ("all", "lenet"):
        run_lenet_suite(args.data_root, results_dir, device, args.lenet_epochs, args.batch_size)
    if args.suite in ("all", "latency"):
        run_latency_suite(results_dir, device)


if __name__ == "__main__":
    main()

