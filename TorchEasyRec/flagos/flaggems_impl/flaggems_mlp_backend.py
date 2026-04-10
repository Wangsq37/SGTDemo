from functools import lru_cache
from typing import Optional, Union

import importlib
import logging

import torch
from torch import nn
from torch.autograd import Function

from flagos.flaggems_impl.backend import OpBackend, resolve_mlp_backend


logger = logging.getLogger("tzrec.flaggems")


def pytorch_perceptron(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
) -> torch.Tensor:
    x = linear(x)
    for module in post_modules:
        x = module(x)
    return x


@lru_cache(maxsize=1)
def _load_flaggems_module():
    for module_name in ("flag_gems", "flaggems"):
        try:
            return importlib.import_module(module_name)
        except ImportError:
            continue
    return None


@lru_cache(maxsize=1)
def _log_flaggems_once() -> None:
    logger.info(
        "FlagGems perceptron path is active; using FlagGems ops instead of "
        "PyTorch perceptron."
    )


def _apply_flaggems_post_module(
    x: torch.Tensor,
    spec,
    flaggems_module,
) -> torch.Tensor:
    kind = spec[0]
    if kind == "relu":
        return flaggems_module.relu(x)
    if kind == "silu":
        return flaggems_module.silu(x)
    if kind == "gelu":
        approximate = spec[1]
        return flaggems_module.gelu(x, approximate=approximate)
    if kind == "identity":
        return x

    raise NotImplementedError(
        "FlagGems perceptron only supports Identity/ReLU/SiLU/GELU in the "
        f"first version, but got spec={spec}."
    )


def _apply_flaggems_post_backward(
    grad_output: torch.Tensor,
    activation_input: torch.Tensor,
    spec,
    flaggems_module,
) -> torch.Tensor:
    kind = spec[0]
    if kind == "relu":
        return flaggems_module.threshold_backward(grad_output, activation_input, 0)
    if kind == "silu":
        return flaggems_module.silu_backward(grad_output, activation_input)
    if kind == "gelu":
        approximate = spec[1]
        return flaggems_module.gelu_backward(
            grad_output, activation_input, approximate=approximate
        )
    if kind == "identity":
        return grad_output

    raise NotImplementedError(
        "FlagGems perceptron backward only supports Identity/ReLU/SiLU/GELU in "
        f"the first version, but got spec={spec}."
    )


def _module_to_spec(module: nn.Module):
    if isinstance(module, nn.ReLU):
        return ("relu",)
    if isinstance(module, nn.SiLU):
        return ("silu",)
    if isinstance(module, nn.GELU):
        return ("gelu", getattr(module, "approximate", "none"))
    if isinstance(module, nn.Identity):
        return ("identity",)
    raise NotImplementedError(
        "Current FlagGems perceptron does not support post module "
        f"{module.__class__.__name__}."
    )


class _FlagGemsPerceptronFunction(Function):
    @staticmethod
    def forward(ctx, x, weight, bias, module_specs):
        flaggems_module = _load_flaggems_module()
        if flaggems_module is None:
            raise RuntimeError(
                "TZREC_MLP_BACKEND=flaggems but FlagGems is not installed."
            )

        out_features, in_features = weight.shape
        original_shape = x.shape
        x_2d = x.reshape(-1, in_features).contiguous()
        weight_t = weight.transpose(0, 1).contiguous()

        if bias is None:
            out = flaggems_module.mm(x_2d, weight_t)
        else:
            out = flaggems_module.addmm(bias, x_2d, weight_t)

        activation_inputs = []
        for spec in module_specs:
            activation_inputs.append(out)
            out = _apply_flaggems_post_module(out, spec, flaggems_module)

        ctx.module_specs = module_specs
        ctx.has_bias = bias is not None
        ctx.original_shape = original_shape
        ctx.out_features = out_features
        ctx.save_for_backward(x_2d, weight, *activation_inputs)

        if x.ndim == 3:
            out = out.reshape(original_shape[0], original_shape[1], out_features)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        flaggems_module = _load_flaggems_module()
        if flaggems_module is None:
            raise RuntimeError("FlagGems became unavailable during backward.")

        saved_tensors = ctx.saved_tensors
        x_2d = saved_tensors[0]
        weight = saved_tensors[1]
        activation_inputs = saved_tensors[2:]

        grad_2d = grad_output.reshape(-1, ctx.out_features).contiguous()
        for spec, activation_input in zip(
            reversed(ctx.module_specs),
            reversed(activation_inputs),
        ):
            grad_2d = _apply_flaggems_post_backward(
                grad_2d, activation_input, spec, flaggems_module
            )

        grad_input_2d = flaggems_module.mm(grad_2d, weight.contiguous())
        grad_weight = flaggems_module.mm(
            x_2d.transpose(0, 1).contiguous(),
            grad_2d,
        ).transpose(0, 1).contiguous()
        grad_bias = grad_2d.sum(dim=0) if ctx.has_bias else None

        if len(ctx.original_shape) == 3:
            grad_input = grad_input_2d.reshape(ctx.original_shape)
        else:
            grad_input = grad_input_2d

        return grad_input, grad_weight, grad_bias, None


def flaggems_perceptron(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
) -> torch.Tensor:
    if x.ndim not in (2, 3):
        raise NotImplementedError(
            f"FlagGems perceptron only supports 2D/3D input, but got ndim={x.ndim}."
        )
    if not x.is_cuda:
        raise ValueError("FlagGems perceptron requires CUDA input.")
    if not linear.weight.is_cuda:
        raise ValueError("FlagGems perceptron requires CUDA weight.")

    in_features = linear.weight.shape[1]
    if x.shape[-1] != in_features:
        raise ValueError(
            f"Input last dim {x.shape[-1]} does not match linear.in_features "
            f"{in_features}."
        )

    module_specs = tuple(_module_to_spec(module) for module in post_modules)
    out = _FlagGemsPerceptronFunction.apply(
        x,
        linear.weight,
        linear.bias,
        module_specs,
    )

    _log_flaggems_once()
    return out


def perceptron_forward(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
    backend: Optional[Union[str, OpBackend]] = None,
) -> torch.Tensor:
    resolved_backend = resolve_mlp_backend(backend)
    if resolved_backend == OpBackend.FLAGGEMS:
        return flaggems_perceptron(x, linear, post_modules)
    return pytorch_perceptron(x, linear, post_modules)
