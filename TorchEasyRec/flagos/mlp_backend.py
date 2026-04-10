from typing import Optional, Union

import torch
from torch import nn

from flagos.backend import OpBackend, resolve_mlp_backend
from flagos.flaggems_impl.flaggems_mlp_backend import flaggems_perceptron
from flagos.flagtree_impl.flagtree_mlp_backend import flagtree_perceptron


def pytorch_perceptron(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
) -> torch.Tensor:
    x = linear(x)
    for module in post_modules:
        x = module(x)
    return x


def perceptron_forward(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
    backend: Optional[Union[str, OpBackend]] = None,
) -> torch.Tensor:
    resolved_backend = resolve_mlp_backend(backend)
    if resolved_backend == OpBackend.FLAGGEMS:
        return flaggems_perceptron(x, linear, post_modules)
    if resolved_backend == OpBackend.FLAGTREE:
        return flagtree_perceptron(x, linear, post_modules)
    return pytorch_perceptron(x, linear, post_modules)
