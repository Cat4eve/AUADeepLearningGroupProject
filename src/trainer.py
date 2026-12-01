import copy
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

from .models import ModelEMA, SparseLeNet5, SparseMLP


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_vision_tensors(dataset_name: str, data_root: str, device: torch.device) -> dict:
    cls = {"mnist": datasets.MNIST, "fashion_mnist": datasets.FashionMNIST}[dataset_name]
    train_ds = cls(data_root, train=True, download=True)
    test_ds = cls(data_root, train=False, download=True)
    return {
        "train": ((train_ds.data.float().unsqueeze(1) / 255.0).to(device), train_ds.targets.long().to(device)),
        "test": ((test_ds.data.float().unsqueeze(1) / 255.0).to(device), test_ds.targets.long().to(device)),
    }


@dataclass
class RunConfig:
    dataset: str = "fashion_mnist"
    arch: str = "mlp"
    method: str = "hard_concrete"
    l0_mults: tuple[float, ...] = (0.1,)
    weight_decay: float = 0.0
    droprate_in: float = 0.2
    droprate_hidden: float = 0.5
    temperature: float = 2.0 / 3.0
    limit_a: float = -0.1
    limit_b: float = 1.1
    clamp_loga: bool = True
    local_rep: bool = False
    epochs: int = 120
    batch_size: int = 128
    lr: float = 1e-3
    beta_ema: float = 0.999
    seed: int = 0
    eval_interval: int = 10
    vd_log_alpha_init: float = -5.0
    vd_log_alpha_threshold: float = 3.0


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1024) -> tuple[float, float]:
    model.eval()
    correct = 0
    loss_sum = 0.0
    n = x.size(0)
    for i in range(0, n, batch_size):
        xb, yb = x[i : i + batch_size], y[i : i + batch_size]
        logits = model(xb)
        loss_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
        correct += int((logits.argmax(dim=1) == yb).sum().item())
    return 100.0 * correct / n, loss_sum / n


@torch.no_grad()
def effective_lenet_flops(model: SparseLeNet5, group_l1_thresh: float = 1e-3) -> dict:
    if model.conv1.method == "sparse_vd":
        summary = model.architecture_summary(group_l1_thresh)
        return {
            "effective_eval_flops": summary["eval_flops"],
            "paper_exp_flops": summary["exp_flops"],
            "dense_flops": summary["dense_flops"],
            "effective_eval_flops_ratio": summary["eval_flops_ratio"],
            "paper_exp_flops_ratio": summary["exp_flops_ratio"],
            "fc1_joint_active": summary["per_layer"][2]["active_units"],
        }

    s1 = model.conv1.stats(group_l1_thresh, in_channel_keep_ratio=1.0)
    s2_exp = model.conv2.stats(group_l1_thresh, in_channel_keep_ratio=max(1e-9, s1["expected_units"] / s1["total_units"]))
    s2_eval = model.conv2.stats(group_l1_thresh, in_channel_keep_ratio=s1["active_units"] / s1["total_units"])
    s3 = model.fc1.stats(group_l1_thresh)
    s4 = model.fc2.stats(group_l1_thresh)

    feat_per_ch = model.fc1.in_features // model.conv2.out_channels
    if model.conv2.gate is not None:
        c2_flat = (model.conv2.eval_gates() > 0.0).repeat_interleave(feat_per_ch)
        fc1_in = int((c2_flat & (model.fc1.eval_gates() > 0.0)).sum().item())
    else:
        fc1_in = min(s3["active_units"], s2_eval["active_units"] * feat_per_ch)

    fc1_out = s4["active_units"]
    fc1_flops = max(0, (2 * fc1_in - 1) * fc1_out + fc1_out) if (fc1_in > 0 and fc1_out > 0) else 0
    fc2_flops = max(0, (2 * fc1_out - 1) * model.fc2.out_features + model.fc2.out_features) if fc1_out > 0 else 0

    eff_flops = s1["eval_flops"] + s2_eval["eval_flops"] + fc1_flops + fc2_flops
    dense_flops = s1["dense_flops"] + s2_eval["dense_flops"] + s3["dense_flops"] + s4["dense_flops"]
    exp_flops = s1["exp_flops"] + s2_exp["exp_flops"] + s3["exp_flops"] + s4["exp_flops"]
    return {
        "effective_eval_flops": float(eff_flops),
        "paper_exp_flops": float(exp_flops),
        "dense_flops": float(dense_flops),
        "effective_eval_flops_ratio": float(eff_flops / dense_flops),
        "paper_exp_flops_ratio": float(exp_flops / dense_flops),
        "fc1_joint_active": fc1_in,
    }


@torch.no_grad()
def effective_mlp_flops(model: SparseMLP, group_l1_thresh: float = 1e-3) -> dict:
    layers = model.gated_layers()
    stats = [l.stats(group_l1_thresh) for l in layers]
    dense_total = sum(s["dense_flops"] for s in stats)
    if layers and layers[0].method == "sparse_vd":
        eff_eval = sum(s["eval_flops"] for s in stats)
    else:
        eff_eval = 0.0
        for i, layer in enumerate(layers):
            in_act = stats[i]["active_units"]
            out_act = stats[i + 1]["active_units"] if i < len(layers) - 1 else layer.out_features
            if in_act > 0 and out_act > 0:
                eff_eval += (2 * in_act - 1) * out_act + out_act
    return {
        "effective_eval_flops": float(eff_eval),
        "dense_flops": float(dense_total),
        "effective_eval_flops_ratio": float(eff_eval / dense_total),
    }


def build_model(cfg: RunConfig, num_train: int, device: torch.device):
    lambdas = tuple(m / float(num_train) for m in cfg.l0_mults)
    gate_args = dict(
        method=cfg.method, l0_lambdas=lambdas, weight_decay=cfg.weight_decay,
        local_rep=cfg.local_rep, temperature=cfg.temperature, limit_a=cfg.limit_a,
        limit_b=cfg.limit_b, clamp_loga=cfg.clamp_loga,
        vd_log_alpha_init=cfg.vd_log_alpha_init, vd_log_alpha_threshold=cfg.vd_log_alpha_threshold,
    )
    if cfg.arch == "mlp":
        model = SparseMLP(droprate_in=cfg.droprate_in, droprate_hidden=cfg.droprate_hidden, **gate_args)
    elif cfg.arch == "lenet5":
        model = SparseLeNet5(droprate_init=cfg.droprate_hidden, **gate_args)
    else:
        raise ValueError(f"Unknown arch: {cfg.arch}")
    return model.to(device)


def _sweep_thresholds(model, cfg: RunConfig, x_test: torch.Tensor, y_test: torch.Tensor) -> list[dict]:
    flops_fn = effective_lenet_flops if cfg.arch == "lenet5" else effective_mlp_flops
    sweep = []

    if cfg.method == "group_l1":
        for th in (1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2):
            clone = copy.deepcopy(model)
            with torch.no_grad():
                for layer in clone.gated_layers():
                    dims = 0 if layer.weight.ndim == 2 else (1, 2, 3)
                    rms = torch.sqrt(torch.mean(layer.weight.pow(2), dim=dims))
                    mask = rms <= th
                    if layer.weight.ndim == 2:
                        layer.weight[:, mask] = 0.0
                    else:
                        layer.weight[mask] = 0.0
                        if layer.bias is not None:
                            layer.bias[mask] = 0.0
            acc, _ = evaluate_accuracy(clone, x_test, y_test)
            s = clone.architecture_summary(th)
            ex = flops_fn(clone, th)
            sweep.append({"threshold": th, "test_acc": acc, "test_err": 100.0 - acc, "pruned_arch": s["pruned_arch"], "param_ratio": s["param_ratio"], "effective_eval_flops_ratio": ex["effective_eval_flops_ratio"]})

    elif cfg.method in ("binary_concrete", "sparse_vd"):
        thresholds = (0.01, 0.05, 0.1, 0.25, 0.5) if cfg.method == "binary_concrete" else (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        for th in thresholds:
            for layer in model.gated_layers():
                if cfg.method == "binary_concrete":
                    layer.gate.eval_threshold = th
                else:
                    layer.vd_log_alpha_threshold = th
            if cfg.method == "binary_concrete":
                model.set_force_binary_eval(True)
            acc, _ = evaluate_accuracy(model, x_test, y_test)
            s = model.architecture_summary()
            ex = flops_fn(model)
            sweep.append({"threshold": th, "test_acc": acc, "test_err": 100.0 - acc, "pruned_arch": s["pruned_arch"], "param_ratio": s["param_ratio"], "effective_eval_flops_ratio": ex["effective_eval_flops_ratio"]})
        model.set_force_binary_eval(False)
        for layer in model.gated_layers():
            layer.vd_log_alpha_threshold = cfg.vd_log_alpha_threshold

    return sweep


def run_experiment(cfg: RunConfig, tensors: dict, device: torch.device) -> dict:
    set_seed(cfg.seed)
    x_train, y_train = tensors["train"]
    x_test, y_test = tensors["test"]
    n_train = x_train.size(0)

    model = build_model(cfg, n_train, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    ema = ModelEMA(model, cfg.beta_ema) if cfg.beta_ema > 0.0 else None
    flops_fn = effective_lenet_flops if cfg.arch == "lenet5" else effective_mlp_flops

    with torch.no_grad():
        model.eval()
        _ = model(x_train[:2])

    history = []
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        ce_sum = 0.0
        reg_sum = 0.0
        correct = 0

        for i in range(0, n_train, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            xb, yb = x_train[idx], y_train[idx]

            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            ce = F.cross_entropy(logits, yb)
            reg = model.regularization()
            (ce + reg).backward()
            opt.step()
            model.constrain_parameters()
            if ema:
                ema.update(model)

            bs = xb.size(0)
            ce_sum += float(ce.item()) * bs
            reg_sum += float(reg.item()) * bs
            correct += int((logits.detach().argmax(dim=1) == yb).sum().item())

        if epoch == 1 or epoch % cfg.eval_interval == 0 or epoch == cfg.epochs:
            if ema:
                ema.apply_shadow(model)
            test_acc, test_ce = evaluate_accuracy(model, x_test, y_test)
            summary = model.architecture_summary()
            extra = flops_fn(model)
            if ema:
                ema.restore(model)
            history.append({
                "epoch": epoch,
                "train_acc": 100.0 * correct / n_train,
                "train_ce": ce_sum / n_train,
                "train_reg": reg_sum / n_train,
                "test_acc": test_acc,
                "test_err": 100.0 - test_acc,
                "test_ce": test_ce,
                "pruned_arch": summary["pruned_arch"],
                "exp_flops_ratio": summary["exp_flops_ratio"],
                "eval_flops_ratio": summary["eval_flops_ratio"],
                "effective_eval_flops_ratio": extra["effective_eval_flops_ratio"],
                "param_ratio": summary["param_ratio"],
                "fractional_gates": summary["total_fractional_gates"],
            })

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t_start

    if ema:
        ema.apply_shadow(model)
    test_acc, test_ce = evaluate_accuracy(model, x_test, y_test)
    summary = model.architecture_summary()
    extra = flops_fn(model)

    model.set_force_binary_eval(True)
    binary_acc, _ = evaluate_accuracy(model, x_test, y_test)
    model.set_force_binary_eval(False)

    thresh_sweep = _sweep_thresholds(model, cfg, x_test, y_test)
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if ema:
        ema.restore(model)

    return {
        "config": asdict(cfg),
        "train_seconds": train_seconds,
        "final": {
            "test_acc": test_acc,
            "test_err": 100.0 - test_acc,
            "binary_test_acc": binary_acc,
            "binary_test_err": 100.0 - binary_acc,
            "test_ce": test_ce,
            **summary,
            **extra,
        },
        "thresh_sweep": thresh_sweep,
        "history": history,
        "state_dict_cpu": state_cpu,
    }

