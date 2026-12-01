import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gates import build_gate


def sparse_vd_kl(log_alpha: torch.Tensor) -> torch.Tensor:
    k1, k2, k3 = 0.63576, 1.87320, 1.48695
    return -(k1 * torch.sigmoid(k2 + k3 * log_alpha) - 0.5 * F.softplus(-log_alpha) - k1)


def _unit_stats(gate, eval_gates, method: str, weight: torch.Tensor, group_dims: tuple, total_units: int, droprate: float, thresh: float):
    if gate is not None:
        expected = float(gate.active_prob().sum().item())
        active = int((eval_gates > 0.0).sum().item())
        zeros = int((eval_gates == 0.0).sum().item())
        ones = int((eval_gates == 1.0).sum().item())
        return expected, active, zeros, ones, total_units - zeros - ones
    if method == "group_l1":
        rms = torch.sqrt(torch.mean(weight.pow(2), dim=group_dims))
        active = int((rms > thresh).sum().item())
        return float(active), active, total_units - active, active, 0
    if method == "dropout":
        return total_units * (1.0 - droprate), total_units, 0, total_units, 0
    return float(total_units), total_units, 0, total_units, 0


class _BaseGatedLayer(nn.Module):

    def _init_common(
        self,
        num_gates: int,
        bias_shape: int | None,
        method: str,
        l0_lambda: float,
        weight_decay: float,
        droprate_init: float,
        local_rep: bool,
        **gate_kwargs,
    ):
        self.method = method
        self.l0_lambda = float(l0_lambda)
        self.weight_decay = float(weight_decay)
        self.droprate_init = float(droprate_init)
        self.local_rep = bool(local_rep)
        self.vd_log_alpha_init = float(gate_kwargs.get("vd_log_alpha_init", -5.0))
        self.vd_log_alpha_threshold = float(gate_kwargs.get("vd_log_alpha_threshold", 3.0))

        self.bias = nn.Parameter(torch.zeros(bias_shape)) if bias_shape is not None else None
        self.qz_log_alpha = nn.Parameter(torch.empty_like(self.weight)) if method == "sparse_vd" else None
        self.gate = build_gate(method, num_gates, droprate_init=droprate_init, **gate_kwargs)
        self.force_binary_eval = False
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight, mode="fan_in", nonlinearity="relu")
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        if self.gate is not None:
            self.gate.reset_parameters()
        if self.qz_log_alpha is not None:
            nn.init.constant_(self.qz_log_alpha, self.vd_log_alpha_init)

    def constrain_parameters(self):
        if self.gate is not None:
            self.gate.constrain_parameters()
        if self.qz_log_alpha is not None:
            self.qz_log_alpha.data.clamp_(-8.0, 8.0)

    def sparse_vd_mask(self) -> torch.Tensor:
        if self.qz_log_alpha is None:
            return torch.ones_like(self.weight, dtype=torch.bool)
        return self.qz_log_alpha <= self.vd_log_alpha_threshold

    def prunable_weight(self) -> torch.Tensor:
        if self.qz_log_alpha is None:
            return self.weight
        return self.weight * self.sparse_vd_mask().to(self.weight.dtype)

    def _compute_reg(self, group_dims: tuple, group_size: int, include_bias_in_group: bool) -> torch.Tensor:
        reg = torch.zeros((), device=self.weight.device)
        if self.qz_log_alpha is not None:
            return self.l0_lambda * sparse_vd_kl(self.qz_log_alpha).sum()

        if self.gate is not None:
            p_active = self.gate.active_prob()
            reg = reg + self.l0_lambda * group_size * p_active.sum()
            if self.weight_decay > 0.0:
                w_sq = self.weight.pow(2).sum(dim=group_dims)
                if include_bias_in_group and self.bias is not None:
                    w_sq = w_sq + self.bias.pow(2)
                reg = reg + 0.5 * self.weight_decay * torch.sum(p_active * w_sq)
                if not include_bias_in_group and self.bias is not None:
                    reg = reg + 0.5 * self.weight_decay * self.bias.pow(2).sum()
            return reg

        if self.method == "group_l1" and self.l0_lambda > 0.0:
            w_sq = self.weight.pow(2).sum(dim=group_dims)
            if include_bias_in_group and self.bias is not None:
                w_sq = w_sq + self.bias.pow(2)
            reg = reg + self.l0_lambda * math.sqrt(group_size) * torch.sqrt(w_sq + 1e-12).sum()
        if self.weight_decay > 0.0:
            reg = reg + 0.5 * self.weight_decay * self.weight.pow(2).sum()
            if self.bias is not None:
                reg = reg + 0.5 * self.weight_decay * self.bias.pow(2).sum()
        return reg


class GatedLinear(_BaseGatedLayer):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        method: str = "hard_concrete",
        l0_lambda: float = 0.0,
        weight_decay: float = 0.0,
        droprate_init: float = 0.5,
        local_rep: bool = False,
        **gate_kwargs,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.dropout = nn.Dropout(p=droprate_init) if method == "dropout" else None
        self._init_common(
            in_features, out_features if bias else None,
            method, l0_lambda, weight_decay, droprate_init, local_rep, **gate_kwargs,
        )

    def prunable_bias(self):
        return self.bias

    def eval_gates(self) -> torch.Tensor:
        if self.qz_log_alpha is not None:
            return self.sparse_vd_mask().any(dim=0).to(self.weight.dtype)
        if self.gate is None:
            return torch.ones(self.in_features, device=self.weight.device)
        return self.gate.binary_eval() if self.force_binary_eval else self.gate.deterministic_eval()

    def regularization(self) -> torch.Tensor:
        return self._compute_reg((0,), self.out_features, include_bias_in_group=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qz_log_alpha is not None:
            if self.training:
                mean = F.linear(x, self.weight, self.bias)
                var = F.linear(x.pow(2), torch.exp(self.qz_log_alpha) * self.weight.pow(2), None)
                return mean + torch.sqrt(var + 1e-8) * torch.randn_like(mean)
            return F.linear(x, self.prunable_weight(), self.bias)
        if self.gate is None:
            if self.dropout is not None:
                x = self.dropout(x)
            return F.linear(x, self.weight, self.bias)
        if self.training and self.local_rep:
            return F.linear(x * self.gate.sample_train(batch_size=x.size(0)), self.weight, self.bias)
        z = self.gate.sample_train() if self.training else self.eval_gates()
        return F.linear(x, self.weight * z.unsqueeze(0), self.bias)

    @torch.no_grad()
    def stats(self, group_l1_thresh: float = 1e-3) -> dict:
        bias_ops = self.out_features if self.bias is not None else 0
        dense_w = self.in_features * self.out_features
        if self.qz_log_alpha is not None:
            mask = self.sparse_vd_mask()
            active = int(mask.any(dim=0).sum().item())
            nnz = int(mask.sum().item())
            return {
                "total_units": self.in_features, "active_units": active, "expected_units": float(active),
                "exact_zero": self.in_features - active, "exact_one": active, "fractional": 0,
                "exp_flops": float(2 * nnz), "eval_flops": float(2 * nnz), "dense_flops": float(2 * dense_w),
                "exp_l0_params": float(nnz + bias_ops), "eval_l0_params": nnz + bias_ops, "dense_params": dense_w + bias_ops,
            }
        p_pos, active, zeros, ones, frac = _unit_stats(
            self.gate, self.eval_gates() if self.gate else None,
            self.method, self.weight, (0,), self.in_features, self.droprate_init, group_l1_thresh,
        )
        return {
            "total_units": self.in_features, "active_units": active, "expected_units": p_pos,
            "exact_zero": zeros, "exact_one": ones, "fractional": frac,
            "exp_flops": max(0.0, (2.0 * p_pos - 1.0) * self.out_features + bias_ops),
            "eval_flops": max(0, (2 * active - 1) * self.out_features + bias_ops) if active > 0 else 0,
            "dense_flops": (2 * self.in_features - 1) * self.out_features + bias_ops,
            "exp_l0_params": p_pos * self.out_features + bias_ops,
            "eval_l0_params": active * self.out_features + bias_ops,
            "dense_params": dense_w + bias_ops,
        }


class GatedConv2d(_BaseGatedLayer):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
        method: str = "hard_concrete",
        l0_lambda: float = 0.0,
        weight_decay: float = 0.0,
        droprate_init: float = 0.5,
        local_rep: bool = False,
        **gate_kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, *self.kernel_size))
        self.dropout = nn.Dropout2d(p=droprate_init) if method == "dropout" else None
        self.last_out_hw: tuple[int, int] | None = None
        self._init_common(
            out_channels, out_channels if bias else None,
            method, l0_lambda, weight_decay, droprate_init, local_rep, **gate_kwargs,
        )

    def prunable_bias(self):
        if self.bias is None or self.qz_log_alpha is None:
            return self.bias
        active = self.sparse_vd_mask().flatten(1).any(dim=1)
        return self.bias * active.to(self.bias.dtype)

    def eval_gates(self) -> torch.Tensor:
        if self.qz_log_alpha is not None:
            return self.sparse_vd_mask().flatten(1).any(dim=1).to(self.weight.dtype)
        if self.gate is None:
            return torch.ones(self.out_channels, device=self.weight.device)
        return self.gate.binary_eval() if self.force_binary_eval else self.gate.deterministic_eval()

    def group_size(self) -> int:
        return self.in_channels * self.kernel_size[0] * self.kernel_size[1] + (1 if self.bias is not None else 0)

    def regularization(self) -> torch.Tensor:
        return self._compute_reg((1, 2, 3), self.group_size(), include_bias_in_group=True)

    def _conv(self, x: torch.Tensor, weight: torch.Tensor, bias) -> torch.Tensor:
        out = F.conv2d(x, weight, bias, stride=self.stride, padding=self.padding)
        self.last_out_hw = (out.size(2), out.size(3))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qz_log_alpha is not None:
            if self.training:
                mean = self._conv(x, self.weight, self.bias)
                var = F.conv2d(x.pow(2), torch.exp(self.qz_log_alpha) * self.weight.pow(2), None, self.stride, self.padding)
                return mean + torch.sqrt(var + 1e-8) * torch.randn_like(mean)
            return self._conv(x, self.prunable_weight(), self.prunable_bias())
        if self.gate is None:
            out = self._conv(x, self.weight, self.bias)
            return self.dropout(out) if self.dropout is not None else out
        if self.training and self.local_rep:
            out = self._conv(x, self.weight, self.bias)
            z = self.gate.sample_train(batch_size=x.size(0)).view(x.size(0), self.out_channels, 1, 1)
            return out * z
        z = self.gate.sample_train() if self.training else self.eval_gates()
        w_eff = self.weight * z.view(self.out_channels, 1, 1, 1)
        b_eff = self.bias * z if self.bias is not None else None
        return self._conv(x, w_eff, b_eff)

    @torch.no_grad()
    def stats(self, group_l1_thresh: float = 1e-3, in_channel_keep_ratio: float = 1.0) -> dict:
        hw = (self.last_out_hw[0] * self.last_out_hw[1]) if self.last_out_hw else 1
        if self.qz_log_alpha is not None:
            mask = self.sparse_vd_mask()
            active = int(mask.flatten(1).any(dim=1).sum().item())
            nnz = int(mask.sum().item())
            bias_p = active if self.bias is not None else 0
            dense_w = self.weight.numel()
            return {
                "total_units": self.out_channels, "active_units": active, "expected_units": float(active),
                "exact_zero": self.out_channels - active, "exact_one": active, "fractional": 0,
                "exp_flops": float(2 * nnz * hw), "eval_flops": float(2 * nnz * hw),
                "dense_flops": float(2 * dense_w * hw),
                "exp_l0_params": float(nnz + bias_p), "eval_l0_params": nnz + bias_p,
                "dense_params": dense_w + (self.out_channels if self.bias is not None else 0),
            }
        p_pos, active, zeros, ones, frac = _unit_stats(
            self.gate, self.eval_gates() if self.gate else None,
            self.method, self.weight, (1, 2, 3), self.out_channels, self.droprate_init, group_l1_thresh,
        )
        vec_len = self.kernel_size[0] * self.kernel_size[1] * self.in_channels * in_channel_keep_ratio
        flops_per_loc = (2.0 * vec_len - 1.0) + (1.0 if self.bias is not None else 0.0)
        dense_vec = self.kernel_size[0] * self.kernel_size[1] * self.in_channels
        g_size = self.group_size()
        return {
            "total_units": self.out_channels, "active_units": active, "expected_units": p_pos,
            "exact_zero": zeros, "exact_one": ones, "fractional": frac,
            "exp_flops": max(0.0, hw * flops_per_loc * p_pos),
            "eval_flops": max(0.0, hw * flops_per_loc * active),
            "dense_flops": hw * ((2 * dense_vec - 1) + (1 if self.bias is not None else 0)) * self.out_channels,
            "exp_l0_params": p_pos * g_size,
            "eval_l0_params": active * g_size,
            "dense_params": self.out_channels * g_size,
        }

