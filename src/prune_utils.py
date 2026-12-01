import torch
import torch.nn as nn

from .models import SparseLeNet5, SparseMLP


class _ConstantOutput(nn.Module):
    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.register_buffer("logits", logits.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits.unsqueeze(0).expand(x.size(0), -1)


class _IndexSelectFlat(nn.Module):
    def __init__(self, idx: torch.Tensor):
        super().__init__()
        self.register_buffer("idx", idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)[:, self.idx]


class _PrunedLeNet5(nn.Module):
    def __init__(self, c1, c2, compact_idx, f1, f2):
        super().__init__()
        self.conv1 = c1
        self.conv2 = c2
        self.pool = nn.MaxPool2d(2)
        self.register_buffer("compact_idx", compact_idx)
        self.fc1 = f1
        self.fc2 = f2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(torch.relu(self.conv1(x)))
        h = self.pool(torch.relu(self.conv2(h)))
        h = torch.relu(self.fc1(h.view(h.size(0), -1)[:, self.compact_idx]))
        return self.fc2(h)


@torch.no_grad()
def _collapsed_output(model: nn.Module, input_shape: tuple[int, ...]) -> nn.Module:
    p = next(model.parameters())
    was_training = model.training
    model.eval()
    logits = model(torch.zeros((1, *input_shape), device=p.device, dtype=p.dtype)).squeeze(0)
    model.train(was_training)
    return _ConstantOutput(logits)


@torch.no_grad()
def prune_mlp(model: SparseMLP) -> nn.Module:
    layers = model.gated_layers()
    z_list = [layer.eval_gates().detach().clone() for layer in layers]
    active = [z > 0.0 for z in z_list]
    if any(not m.any() for m in active):
        return _collapsed_output(model, (layers[0].in_features,))

    idx0 = torch.nonzero(active[0], as_tuple=False).squeeze(1)
    modules: list[nn.Module] = [_IndexSelectFlat(idx0)]

    for i, layer in enumerate(layers):
        in_idx = torch.nonzero(active[i], as_tuple=False).squeeze(1)
        out_idx = torch.nonzero(active[i + 1], as_tuple=False).squeeze(1) if i < len(layers) - 1 else torch.arange(layer.out_features, device=in_idx.device)
        lin = nn.Linear(in_idx.numel(), out_idx.numel(), bias=(layer.bias is not None))
        lin.weight.copy_(layer.prunable_weight()[out_idx][:, in_idx] * z_list[i][in_idx].unsqueeze(0))
        if layer.bias is not None:
            lin.bias.copy_(layer.prunable_bias()[out_idx])
        modules.append(lin)
        if i < len(layers) - 1:
            modules.append(nn.ReLU())

    return nn.Sequential(*modules).to(next(model.parameters()).device)


@torch.no_grad()
def prune_lenet5(model: SparseLeNet5) -> nn.Module:
    z_c1 = model.conv1.eval_gates().detach().clone()
    z_c2 = model.conv2.eval_gates().detach().clone()
    z_fc1 = model.fc1.eval_gates().detach().clone()
    z_fc2 = model.fc2.eval_gates().detach().clone()

    c1_idx = torch.nonzero(z_c1 > 0.0, as_tuple=False).squeeze(1)
    c2_idx = torch.nonzero(z_c2 > 0.0, as_tuple=False).squeeze(1)
    fc1_out_idx = torch.nonzero(z_fc2 > 0.0, as_tuple=False).squeeze(1)
    if c1_idx.numel() == 0 or c2_idx.numel() == 0 or fc1_out_idx.numel() == 0:
        return _collapsed_output(model, (model.conv1.in_channels, 28, 28))

    def _compact_conv(src, in_idx, out_idx, z_out):
        conv = nn.Conv2d(len(in_idx), len(out_idx), src.kernel_size, src.stride, src.padding, bias=(src.bias is not None))
        conv.weight.copy_(src.prunable_weight()[out_idx][:, in_idx] * z_out[out_idx].view(-1, 1, 1, 1))
        if src.bias is not None:
            conv.bias.copy_(src.prunable_bias()[out_idx] * z_out[out_idx])
        return conv

    conv1 = _compact_conv(model.conv1, torch.arange(model.conv1.in_channels, device=c1_idx.device), c1_idx, z_c1)
    conv2 = _compact_conv(model.conv2, c1_idx, c2_idx, z_c2)

    feat_per_ch = model.fc1.in_features // model.conv2.out_channels
    c2_flat = (z_c2 > 0.0).repeat_interleave(feat_per_ch)
    full_in_idx = torch.nonzero((z_fc1 > 0.0) & c2_flat, as_tuple=False).squeeze(1)
    if full_in_idx.numel() == 0:
        return _collapsed_output(model, (model.conv1.in_channels, 28, 28))

    compact_mask = (z_fc1.view(model.conv2.out_channels, feat_per_ch)[c2_idx] > 0.0).view(-1)
    compact_in_idx = torch.nonzero(compact_mask, as_tuple=False).squeeze(1)

    fc1 = nn.Linear(full_in_idx.numel(), fc1_out_idx.numel(), bias=(model.fc1.bias is not None))
    fc1.weight.copy_(model.fc1.prunable_weight()[fc1_out_idx][:, full_in_idx] * z_fc1[full_in_idx].unsqueeze(0))
    if model.fc1.bias is not None:
        fc1.bias.copy_(model.fc1.prunable_bias()[fc1_out_idx])

    fc2 = nn.Linear(fc1_out_idx.numel(), model.fc2.out_features, bias=(model.fc2.bias is not None))
    fc2.weight.copy_(model.fc2.prunable_weight()[:, fc1_out_idx] * z_fc2[fc1_out_idx].unsqueeze(0))
    if model.fc2.bias is not None:
        fc2.bias.copy_(model.fc2.prunable_bias())

    return _PrunedLeNet5(conv1, conv2, compact_in_idx, fc1, fc2).to(z_c1.device)

