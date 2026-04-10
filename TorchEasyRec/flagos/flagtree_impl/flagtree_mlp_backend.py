from functools import lru_cache
import logging
from typing import Tuple

import torch
from torch import nn
from torch.autograd import Function

from flagos.flagtree_impl.flagtree_bridge import get_flagtree_bridge


logger = logging.getLogger("tzrec.flagtree")


ActivationSpec = Tuple[str, ...]


@lru_cache(maxsize=None)
def _log_flagtree_once(
    bridge_name: str,
    backend_name: str,
    is_fallback: bool,
) -> None:
    backend_suffix = f", backend={backend_name}" if backend_name else ""
    if is_fallback:
        logger.warning(
            "FlagTree perceptron path selected, but no real FlagTree bridge is "
            "loaded; using %s%s.",
            bridge_name,
            backend_suffix,
        )
        return
    logger.info(
        "FlagTree perceptron path is active; bridge=%s%s.",
        bridge_name,
        backend_suffix,
    )


def _module_to_spec(module: nn.Module) -> ActivationSpec:
    if isinstance(module, nn.ReLU):
        return ("relu",)
    if isinstance(module, nn.SiLU):
        return ("silu",)
    if isinstance(module, nn.GELU):
        return ("gelu", getattr(module, "approximate", "none"))
    if isinstance(module, nn.Identity):
        return ("identity",)
    raise NotImplementedError(
        "Current FlagTree perceptron only supports post modules "
        f"Identity/ReLU/SiLU/GELU, but got {module.__class__.__name__}."
    )


class _FlagTreePerceptronFunction(Function):
    @staticmethod
    def forward(ctx, x, weight, bias, module_specs):
        bridge = get_flagtree_bridge()
        out_features, in_features = weight.shape
        original_shape = x.shape
        x_2d = x.reshape(-1, in_features).contiguous()

        out, saved_tensors = bridge.perceptron_forward(
            x_2d=x_2d,
            weight=weight,
            bias=bias,
            module_specs=module_specs,
        )

        ctx.module_specs = module_specs
        ctx.original_shape = original_shape
        ctx.out_features = out_features
        ctx.has_bias = bias is not None
        ctx.save_for_backward(x_2d, weight, *saved_tensors)

        if x.ndim == 3:
            out = out.reshape(original_shape[0], original_shape[1], out_features)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        bridge = get_flagtree_bridge()
        saved_tensors = ctx.saved_tensors
        x_2d = saved_tensors[0]
        weight = saved_tensors[1]
        bridge_saved_tensors = saved_tensors[2:]
        grad_output_2d = grad_output.reshape(-1, ctx.out_features).contiguous()

        grad_input_2d, grad_weight, grad_bias = bridge.perceptron_backward(
            grad_output_2d=grad_output_2d,
            x_2d=x_2d,
            weight=weight,
            module_specs=ctx.module_specs,
            saved_tensors=bridge_saved_tensors,
            has_bias=ctx.has_bias,
        )

        if len(ctx.original_shape) == 3:
            grad_input = grad_input_2d.reshape(ctx.original_shape)
        else:
            grad_input = grad_input_2d
        return grad_input, grad_weight, grad_bias, None


def flagtree_perceptron(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
) -> torch.Tensor:
    if x.ndim not in (2, 3):
        raise NotImplementedError(
            f"FlagTree perceptron only supports 2D/3D input, but got ndim={x.ndim}."
        )

    in_features = linear.weight.shape[1]
    if x.shape[-1] != in_features:
        raise ValueError(
            f"Input last dim {x.shape[-1]} does not match linear.in_features "
            f"{in_features}."
        )

    module_specs = tuple(_module_to_spec(module) for module in post_modules)
    bridge = get_flagtree_bridge()
    out = _FlagTreePerceptronFunction.apply(
        x,
        linear.weight,
        linear.bias,
        module_specs,
    )
    _log_flagtree_once(
        bridge_name=getattr(bridge, "bridge_name", bridge.__class__.__name__),
        backend_name=getattr(bridge, "backend_name", ""),
        is_fallback=bool(getattr(bridge, "is_fallback", False)),
    )
    return out
