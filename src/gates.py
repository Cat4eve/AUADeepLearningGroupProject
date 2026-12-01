import math
import torch
import torch.nn as nn


class BaseGate(nn.Module):

    def __init__(self, num_gates: int, droprate_init: float = 0.5, clamp_loga: bool = True):
        super().__init__()
        self.num_gates = num_gates
        self.droprate_init = droprate_init if 0.0 < droprate_init < 1.0 else 0.5
        self.clamp_loga = clamp_loga
        self.qz_loga = nn.Parameter(torch.empty(num_gates))
        self.reset_parameters()

    def reset_parameters(self):
        mean = math.log(1.0 - self.droprate_init) - math.log(self.droprate_init)
        nn.init.normal_(self.qz_loga, mean=mean, std=1e-2)

    @torch.no_grad()
    def constrain_parameters(self):
        if self.clamp_loga:
            self.qz_loga.clamp_(min=math.log(1e-2), max=math.log(1e2))

    def binary_eval(self) -> torch.Tensor:
        return (self.deterministic_eval() > 0.0).float()

    def _sample_concrete(self, temp: float, batch_size: int | None = None) -> torch.Tensor:
        shape = (self.num_gates,) if batch_size is None else (batch_size, self.num_gates)
        u = torch.empty(shape, device=self.qz_loga.device, dtype=self.qz_loga.dtype).uniform_(1e-6, 1.0 - 1e-6)
        logit_u = torch.log(u) - torch.log1p(-u)
        return torch.sigmoid((logit_u + self.qz_loga) / temp)


class HardConcreteGate(BaseGate):

    def __init__(
        self,
        num_gates: int,
        droprate_init: float = 0.5,
        temperature: float = 2.0 / 3.0,
        limit_a: float = -0.1,
        limit_b: float = 1.1,
        clamp_loga: bool = True,
    ):
        if not (limit_a < 0.0 and limit_b > 1.0):
            raise ValueError("HardConcreteGate requires limit_a < 0 and limit_b > 1.")
        self.temperature = float(temperature)
        self.limit_a = float(limit_a)
        self.limit_b = float(limit_b)
        super().__init__(num_gates, droprate_init, clamp_loga)

    def active_prob(self) -> torch.Tensor:
        shift = self.temperature * math.log(-self.limit_a / self.limit_b)
        return torch.sigmoid(self.qz_loga - shift)

    def sample_train(self, batch_size: int | None = None) -> torch.Tensor:
        s = self._sample_concrete(self.temperature, batch_size)
        s_bar = s * (self.limit_b - self.limit_a) + self.limit_a
        return torch.clamp(s_bar, 0.0, 1.0)

    def deterministic_eval(self) -> torch.Tensor:
        pi = torch.sigmoid(self.qz_loga)
        s_bar = pi * (self.limit_b - self.limit_a) + self.limit_a
        return torch.clamp(s_bar, 0.0, 1.0)


class BinaryConcreteGate(BaseGate):

    def __init__(
        self,
        num_gates: int,
        droprate_init: float = 0.5,
        temperature: float = 2.0 / 3.0,
        eval_threshold: float = 0.1,
        clamp_loga: bool = True,
    ):
        self.temperature = float(temperature)
        self.eval_threshold = float(eval_threshold)
        super().__init__(num_gates, droprate_init, clamp_loga)

    def active_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.qz_loga)

    def sample_train(self, batch_size: int | None = None) -> torch.Tensor:
        return self._sample_concrete(self.temperature, batch_size)

    def deterministic_eval(self) -> torch.Tensor:
        return torch.sigmoid(self.qz_loga)

    def binary_eval(self) -> torch.Tensor:
        return (self.deterministic_eval() >= self.eval_threshold).float()


class STEBernoulliGate(BaseGate):

    def active_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.qz_loga)

    def sample_train(self, batch_size: int | None = None) -> torch.Tensor:
        pi = torch.sigmoid(self.qz_loga)
        if batch_size is not None:
            pi = pi.unsqueeze(0).expand(batch_size, self.num_gates)
        z_hard = (torch.rand_like(pi) < pi).float()
        return pi + (z_hard - pi).detach()

    def deterministic_eval(self) -> torch.Tensor:
        return (torch.sigmoid(self.qz_loga) >= 0.5).float()


def build_gate(method: str, num_gates: int, droprate_init: float = 0.5, **kwargs) -> BaseGate | None:
    clamp = kwargs.get("clamp_loga", True)
    temp = kwargs.get("temperature", 2.0 / 3.0)
    if method == "hard_concrete":
        return HardConcreteGate(
            num_gates, droprate_init, temp,
            kwargs.get("limit_a", -0.1), kwargs.get("limit_b", 1.1), clamp,
        )
    if method == "binary_concrete":
        return BinaryConcreteGate(num_gates, droprate_init, temp, kwargs.get("eval_threshold", 0.1), clamp)
    if method == "ste":
        return STEBernoulliGate(num_gates, droprate_init, clamp)
    if method in ("dense", "dropout", "group_l1", "sparse_vd"):
        return None
    raise ValueError(f"Unknown method: {method}")

