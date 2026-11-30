from __future__ import annotations

import torch
from torch.distributed.tensor import DTensor, distribute_tensor


def newton_schulz5(matrix: torch.Tensor, steps: int = 5) -> torch.Tensor:
    if matrix.ndim != 2:
        raise ValueError("Newton-Schulz expects a matrix")
    transposed = matrix.shape[0] > matrix.shape[1]
    x = matrix.mT if transposed else matrix
    x = x.float()
    x = x / (x.norm() + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.mT if transposed else x


class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, named_parameters, lr=1e-3, muon_lr=2e-2, momentum=0.95, ns_steps=5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        muon = []
        adam = []
        for name, parameter in named_parameters:
            if not parameter.requires_grad:
                continue
            target = muon if parameter.ndim == 2 and "embed_tokens" not in name and "lm_head" not in name else adam
            target.append(parameter)
        groups = []
        if muon:
            groups.append({"params": muon, "use_muon": True, "lr": muon_lr, "momentum": momentum, "ns_steps": ns_steps, "weight_decay": weight_decay})
        if adam:
            groups.append({"params": adam, "use_muon": False, "lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        super().__init__(groups, {})

    @staticmethod
    def _full(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor

    @staticmethod
    def _like_shard(full: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if isinstance(reference, DTensor):
            return distribute_tensor(full, device_mesh=reference.device_mesh, placements=reference.placements)
        return full

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                state = self.state[parameter]
                if group["use_muon"]:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(gradient)
                    buffer = state["momentum_buffer"]
                    buffer.mul_(group["momentum"]).add_(gradient)
                    update = newton_schulz5(self._full(buffer), group["ns_steps"])
                    update = update * max(1.0, update.shape[0] / update.shape[1]) ** 0.5
                    update = self._like_shard(update.to(parameter.dtype), parameter)
                    if group["weight_decay"]:
                        parameter.mul_(1 - group["lr"] * group["weight_decay"])
                    parameter.add_(update, alpha=-group["lr"])
                else:
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(gradient)
                        state["exp_avg_sq"] = torch.zeros_like(gradient)
                    state["step"] += 1
                    beta1, beta2 = group["betas"]
                    avg, avg_sq = state["exp_avg"], state["exp_avg_sq"]
                    avg.mul_(beta1).add_(gradient, alpha=1 - beta1)
                    avg_sq.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                    bias1 = 1 - beta1 ** state["step"]
                    bias2 = 1 - beta2 ** state["step"]
                    denominator = (avg_sq.sqrt() / bias2**0.5).add_(group["eps"])
                    if group["weight_decay"]:
                        parameter.mul_(1 - group["lr"] * group["weight_decay"])
                    parameter.addcdiv_(avg / bias1, denominator, value=-group["lr"])
        return loss
