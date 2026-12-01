import json
from dataclasses import asdict
from pathlib import Path
import torch

from .trainer import RunConfig, load_vision_tensors, run_experiment


def _load_json(path: Path) -> list:
    return json.loads(path.read_text()) if path.exists() else []


def _save_json(records: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2))


def _run_tag(cfg: RunConfig, group: str) -> str:
    return f"{cfg.dataset}:{group}|{json.dumps(asdict(cfg), sort_keys=True, separators=(',', ':'))}"


def _ckpt_name(cfg: RunConfig) -> str:
    mult = "sep" if len(cfg.l0_mults) > 1 else str(cfg.l0_mults[0])
    return f"{cfg.arch}_{cfg.dataset}_{cfg.method}_m{mult}_s{cfg.seed}.pt"


def _run_jobs(jobs: list, data_root: str, out_path: Path, ckpt_dir: Path, device: torch.device) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    records = _load_json(out_path)
    done = {_run_tag(RunConfig(**r["config"]), r["group"]) for r in records}
    tensors = {ds: load_vision_tensors(ds, data_root, device) for ds in ("fashion_mnist", "mnist")}

    for i, (group, cfg, save_ckpt) in enumerate(jobs, 1):
        key = _run_tag(cfg, group)
        if key in done:
            continue
        res = run_experiment(cfg, tensors[cfg.dataset], device)
        if save_ckpt:
            torch.save(res["state_dict_cpu"], ckpt_dir / _ckpt_name(cfg))
        record = {k: v for k, v in res.items() if k != "state_dict_cpu"}
        record.update(key=key, group=group)
        records.append(record)
        done.add(key)
        _save_json(records, out_path)

        f = record["final"]
        print(f"[{cfg.arch} {i}/{len(jobs)}] {group} {cfg.dataset} {cfg.method} m={cfg.l0_mults} s={cfg.seed} -> err={f['test_err']:.2f}% FLOP={f['effective_eval_flops_ratio']:.3f} ({record['train_seconds']:.1f}s)", flush=True)
    return out_path


def run_mlp_suite(data_root: str, results_dir: Path, device: torch.device, epochs: int = 100, batch_size: int = 256) -> Path:
    jobs = []

    def add(group, dataset, method, mults=(0.0,), seed=0, save=False, **opts):
        cfg = RunConfig(dataset=dataset, arch="mlp", method=method, l0_mults=mults, epochs=epochs, batch_size=batch_size, seed=seed, **opts)
        jobs.append((group, cfg, save))

    for seed in (0, 1, 2):
        add("fmnist_compare", "fashion_mnist", "dense", seed=seed, save=(seed == 0))
        add("fmnist_compare", "fashion_mnist", "dropout", seed=seed)
        add("fmnist_compare", "fashion_mnist", "sparse_vd", (1.0,), seed, seed == 0)
        add("fmnist_compare", "fashion_mnist", "sparse_vd", (0.25,), seed, seed == 0)
        for m in (0.1, 0.5, 2.0):
            add("fmnist_compare", "fashion_mnist", "hard_concrete", (m,), seed, seed == 0)
        add("fmnist_compare", "fashion_mnist", "hard_concrete", (0.05, 0.5, 1.0), seed, seed == 0)
        for m in (0.5, 2.0):
            add("fmnist_compare", "fashion_mnist", "group_l1", (m,), seed)

    for m in (0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        add("lambda_sweep", "fashion_mnist", "hard_concrete", (m,))
        add("mnist_lambda_sweep", "mnist", "hard_concrete", (m,), save=(m == 0.1))

    for la, lb in ((0.0, 1.0), (-0.02, 1.02), (-0.1, 1.1), (-0.25, 1.25), (-0.5, 1.5)):
        add("stretch_ablation", "fashion_mnist", "binary_concrete" if la == 0.0 else "hard_concrete", (0.5,), limit_a=la, limit_b=lb)
    for temp in (0.2, 0.4, 2.0 / 3.0, 1.0, 1.5):
        add("temp_ablation", "fashion_mnist", "hard_concrete", (0.5,), temperature=temp)
    add("impl_ablation", "fashion_mnist", "hard_concrete", (0.5,), clamp_loga=False)
    add("impl_ablation", "fashion_mnist", "hard_concrete", (0.5,), local_rep=True)
    add("impl_ablation", "fashion_mnist", "hard_concrete", (0.5,), weight_decay=5e-4)
    add("impl_ablation", "fashion_mnist", "hard_concrete", (0.5,), epochs=200)

    for seed in (0, 1):
        add("mnist_verify", "mnist", "dense", seed=seed)
        add("mnist_verify", "mnist", "dropout", seed=seed)
        add("mnist_verify", "mnist", "sparse_vd", (1.0,), seed, seed == 0)
        for m in (0.1, 0.5, 2.0):
            add("mnist_verify", "mnist", "hard_concrete", (m,), seed, save=(seed == 0 and m in (0.5, 2.0)))
        add("mnist_verify", "mnist", "hard_concrete", (0.1, 0.5, 1.0), seed)
        for m in (0.5, 2.0):
            add("mnist_verify", "mnist", "group_l1", (m,), seed)

    return _run_jobs(jobs, data_root, results_dir / "mlp_results.json", results_dir / "checkpoints", device)


def run_lenet_suite(data_root: str, results_dir: Path, device: torch.device, epochs: int = 80, batch_size: int = 256) -> Path:
    jobs = []

    def add(group, dataset, method, mults=(0.0,), seed=0, save=False):
        cfg = RunConfig(dataset=dataset, arch="lenet5", method=method, l0_mults=mults, epochs=epochs, batch_size=batch_size, seed=seed)
        jobs.append((group, cfg, save))

    for seed in (0, 1):
        add("mnist_lenet", "mnist", "dense", seed=seed, save=(seed == 0))
        add("mnist_lenet", "mnist", "dropout", seed=seed)
        add("mnist_lenet", "mnist", "hard_concrete", (0.1,), seed, seed == 0)
        add("mnist_lenet", "mnist", "hard_concrete", (10.0, 0.5, 0.1, 0.1), seed, seed == 0)
        add("mnist_lenet", "mnist", "sparse_vd", (1.0,), seed, seed == 0)
        add("mnist_lenet", "mnist", "group_l1", (10.0, 0.5, 0.1, 0.1), seed)
    add("mnist_lenet", "mnist", "hard_concrete", (1.0,))
    add("mnist_lenet", "mnist", "group_l1", (1.0,))

    for seed in (0, 1):
        add("fmnist_lenet", "fashion_mnist", "dense", seed=seed, save=(seed == 0))
        add("fmnist_lenet", "fashion_mnist", "dropout", seed=seed)
        add("fmnist_lenet", "fashion_mnist", "sparse_vd", (1.0,), seed, seed == 0)
        add("fmnist_lenet", "fashion_mnist", "hard_concrete", (0.1,), seed, seed == 0)
        add("fmnist_lenet", "fashion_mnist", "hard_concrete", (10.0, 0.5, 0.1, 0.1), seed, seed == 0)
        add("fmnist_lenet", "fashion_mnist", "group_l1", (1.0,), seed)
    add("fmnist_lenet", "fashion_mnist", "group_l1", (10.0, 0.5, 0.1, 0.1))

    for m in (0.01, 0.05, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        add("fmnist_lenet_sweep", "fashion_mnist", "hard_concrete", (m,))
        if m != 1.0:
            add("mnist_lenet_sweep", "mnist", "hard_concrete", (m,))

    return _run_jobs(jobs, data_root, results_dir / "lenet_results.json", results_dir / "checkpoints", device)

