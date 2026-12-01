from typing import Sequence
import torch
import torch.nn as nn

from .layers import GatedConv2d, GatedLinear


class _BaseSparseModel(nn.Module):

    def gated_layers(self) -> list[GatedLinear | GatedConv2d]:
        return [m for m in self.modules() if isinstance(m, (GatedLinear, GatedConv2d))]

    def constrain_parameters(self):
        for layer in self.gated_layers():
            layer.constrain_parameters()

    def set_force_binary_eval(self, flag: bool):
        for layer in self.gated_layers():
            layer.force_binary_eval = flag

    def regularization(self) -> torch.Tensor:
        return sum((layer.regularization() for layer in self.gated_layers()), torch.zeros((), device=next(self.parameters()).device))

    @torch.no_grad()
    def architecture_summary(self, group_l1_thresh: float = 1e-3) -> dict:
        per_layer = [layer.stats(group_l1_thresh=group_l1_thresh) for layer in self.gated_layers()]
        exp_flops = sum(s["exp_flops"] for s in per_layer)
        eval_flops = sum(s["eval_flops"] for s in per_layer)
        dense_flops = sum(s["dense_flops"] for s in per_layer)
        exp_params = sum(s["exp_l0_params"] for s in per_layer)
        eval_params = sum(s["eval_l0_params"] for s in per_layer)
        dense_params = sum(s["dense_params"] for s in per_layer)
        return {
            "pruned_arch": "-".join(str(s["active_units"]) for s in per_layer),
            "per_layer": per_layer,
            "exp_flops": float(exp_flops),
            "eval_flops": float(eval_flops),
            "dense_flops": float(dense_flops),
            "exp_flops_ratio": float(exp_flops / dense_flops) if dense_flops > 0 else 1.0,
            "eval_flops_ratio": float(eval_flops / dense_flops) if dense_flops > 0 else 1.0,
            "exp_params": float(exp_params),
            "eval_params": int(eval_params),
            "dense_params": int(dense_params),
            "param_ratio": float(eval_params / dense_params) if dense_params > 0 else 1.0,
            "total_fractional_gates": sum(s["fractional"] for s in per_layer),
            "total_exact_zero_gates": sum(s["exact_zero"] for s in per_layer),
            "total_exact_one_gates": sum(s["exact_one"] for s in per_layer),
            "total_gates": sum(s["total_units"] for s in per_layer),
        }


class SparseMLP(_BaseSparseModel):

    def __init__(
        self,
        input_dim: int = 784,
        num_classes: int = 10,
        hidden_dims: Sequence[int] = (300, 100),
        method: str = "hard_concrete",
        l0_lambdas: Sequence[float] = (0.1 / 60000.0,) * 3,
        weight_decay: float = 0.0,
        droprate_in: float = 0.2,
        droprate_hidden: float = 0.5,
        local_rep: bool = False,
        **gate_kwargs,
    ):
        super().__init__()
        dims = [input_dim, *hidden_dims, num_classes]
        lambdas = [l0_lambdas[0]] * (len(dims) - 1) if len(l0_lambdas) == 1 else list(l0_lambdas)
        assert len(lambdas) == len(dims) - 1

        layers: list[nn.Module] = []
        for idx in range(len(dims) - 1):
            dr = droprate_in if idx == 0 else droprate_hidden
            layers.append(
                GatedLinear(
                    dims[idx], dims[idx + 1], bias=True, method=method,
                    l0_lambda=lambdas[idx], weight_decay=weight_decay,
                    droprate_init=dr, local_rep=local_rep, **gate_kwargs,
                )
            )
            if idx < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))


class SparseLeNet5(_BaseSparseModel):

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        conv_dims: Sequence[int] = (20, 50),
        fc_dim: int = 500,
        method: str = "hard_concrete",
        l0_lambdas: Sequence[float] = (0.1 / 60000.0,) * 4,
        weight_decay: float = 0.0,
        droprate_init: float = 0.5,
        local_rep: bool = False,
        **gate_kwargs,
    ):
        super().__init__()
        lambdas = [l0_lambdas[0]] * 4 if len(l0_lambdas) == 1 else list(l0_lambdas)
        assert len(lambdas) == 4

        common = dict(method=method, weight_decay=weight_decay, droprate_init=droprate_init, local_rep=local_rep, **gate_kwargs)
        self.conv1 = GatedConv2d(in_channels, conv_dims[0], 5, bias=True, l0_lambda=lambdas[0], **common)
        self.conv2 = GatedConv2d(conv_dims[0], conv_dims[1], 5, bias=True, l0_lambda=lambdas[1], **common)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = GatedLinear(conv_dims[1] * 16, fc_dim, bias=True, l0_lambda=lambdas[2], **common)
        self.fc2 = GatedLinear(fc_dim, num_classes, bias=True, l0_lambda=lambdas[3], **common)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(torch.relu(self.conv1(x)))
        h = self.pool(torch.relu(self.conv2(h)))
        h = torch.relu(self.fc1(h.view(h.size(0), -1)))
        return self.fc2(h)


class ModelEMA:

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow = [p.detach().clone() for p in model.parameters()]
        self.backup = None

    @torch.no_grad()
    def update(self, model: nn.Module):
        if self.decay <= 0.0:
            return
        for s, p in zip(self.shadow, model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module):
        if self.decay <= 0.0:
            return
        self.backup = [p.detach().clone() for p in model.parameters()]
        for p, s in zip(model.parameters(), self.shadow):
            p.copy_(s)

    @torch.no_grad()
    def restore(self, model: nn.Module):
        if self.backup is None:
            return
        for p, b in zip(model.parameters(), self.backup):
            p.copy_(b)
        self.backup = None

