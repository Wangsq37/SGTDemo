from functools import lru_cache
import importlib
import os
from typing import Optional, Protocol, Sequence, Tuple

import torch
from torch import nn

from flagos.backend import is_flagtree_runtime_available


_FLAGTREE_BACKEND_ENV = "FLAGTREE_BACKEND"
_FLAGTREE_BRIDGE_ENV = "TZREC_FLAGTREE_BRIDGE"
_FLAGTREE_STRICT_ENV = "TZREC_FLAGTREE_STRICT"


ActivationSpec = Tuple[str, ...]


class FlagTreeBridge(Protocol):
    def perceptron_forward(
        self,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        module_specs: Sequence[ActivationSpec],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        ...

    def perceptron_backward(
        self,
        grad_output_2d: torch.Tensor,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        module_specs: Sequence[ActivationSpec],
        saved_tensors: Tuple[torch.Tensor, ...],
        has_bias: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        ...


def _apply_activation_forward(
    x: torch.Tensor,
    spec: ActivationSpec,
) -> torch.Tensor:
    kind = spec[0]
    if kind == "identity":
        return x
    if kind == "relu":
        return torch.relu(x)
    if kind == "silu":
        return torch.nn.functional.silu(x)
    if kind == "gelu":
        approximate = spec[1]
        return torch.nn.functional.gelu(x, approximate=approximate)
    raise NotImplementedError(f"Unsupported activation spec: {spec}")


def _apply_activation_backward(
    grad_output: torch.Tensor,
    activation_input: torch.Tensor,
    spec: ActivationSpec,
) -> torch.Tensor:
    kind = spec[0]
    if kind == "identity":
        return grad_output
    if kind == "relu":
        return torch.where(activation_input > 0, grad_output, torch.zeros_like(grad_output))
    if kind == "silu":
        sigmoid_x = torch.sigmoid(activation_input)
        return grad_output * sigmoid_x * (
            1.0 + activation_input * (1.0 - sigmoid_x)
        )
    if kind == "gelu":
        approximate = spec[1]
        x = activation_input
        if approximate == "tanh":
            x_fp32 = x.to(torch.float32)
            tanh_out = torch.tanh(
                0.79788456 * x_fp32 * (1.0 + 0.044715 * x_fp32 * x_fp32)
            )
            dydx = 0.5 * x_fp32 * (
                (1.0 - tanh_out * tanh_out)
                * (0.79788456 + 0.1070322243 * x_fp32 * x_fp32)
            ) + 0.5 * (1.0 + tanh_out)
            return grad_output * dydx.to(x.dtype)
        scale1 = 0.7071067811
        scale2 = 0.3989422803
        x_fp32 = x.to(torch.float32)
        dydx = (
            scale2 * x_fp32 * torch.exp(-torch.pow(scale1 * x_fp32, 2))
            + 0.5 * torch.erf(scale1 * x_fp32)
            + 0.5
        )
        return grad_output * dydx.to(x.dtype)
    raise NotImplementedError(f"Unsupported activation spec: {spec}")


class PytorchFlagTreeBridge:
    """Reference bridge for PoC validation.

    This bridge keeps the operator boundary at the FlagTree shim layer while using
    PyTorch math underneath. Real FlagTree integration should replace this class
    with a backend-specific bridge via TZREC_FLAGTREE_BRIDGE.
    """

    def __init__(self, backend_name: Optional[str] = None) -> None:
        self.backend_name = backend_name or "pytorch"
        self.bridge_name = "pytorch-fallback"
        self.is_fallback = True
        self.uses_flagtree_runtime = False

    def perceptron_forward(
        self,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        module_specs: Sequence[ActivationSpec],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        out = torch.nn.functional.linear(x_2d, weight, bias)
        activation_inputs = []
        for spec in module_specs:
            activation_inputs.append(out)
            out = _apply_activation_forward(out, spec)
        return out, tuple(activation_inputs)

    def perceptron_backward(
        self,
        grad_output_2d: torch.Tensor,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        module_specs: Sequence[ActivationSpec],
        saved_tensors: Tuple[torch.Tensor, ...],
        has_bias: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        grad_2d = grad_output_2d
        for spec, activation_input in zip(
            reversed(module_specs),
            reversed(saved_tensors),
        ):
            grad_2d = _apply_activation_backward(grad_2d, activation_input, spec)

        grad_input = grad_2d.matmul(weight.contiguous())
        grad_weight = grad_2d.transpose(0, 1).matmul(x_2d).contiguous()
        grad_bias = grad_2d.sum(dim=0) if has_bias else None
        return grad_input, grad_weight, grad_bias


class FlagTreeTritonBridge(PytorchFlagTreeBridge):
    """Default FlagTree runtime bridge.

    FlagTree installs its Python runtime through the ``flagtree`` distribution
    while exposing the compiler APIs from the ``triton`` module namespace.
    This bridge uses Triton kernels for the linear path of perceptron forward
    and backward, while keeping the middleware boundary stable for future
    vendor-specific specializations configured through ``TZREC_FLAGTREE_BRIDGE``.
    """

    def __init__(self, backend_name: Optional[str] = None) -> None:
        super().__init__(backend_name=backend_name)
        try:
            self.triton = importlib.import_module("triton")
        except ImportError as exc:
            raise RuntimeError(
                "FlagTree runtime was detected, but `import triton` failed. "
                "Reinstall FlagTree or check PYTHONPATH."
            ) from exc
        self.bridge_name = "flagtree-triton-kernels"
        self.is_fallback = False
        self.uses_flagtree_runtime = True

    def _validate_tensor(self, tensor: torch.Tensor, name: str) -> None:
        if tensor.device.type != "cuda":
            raise ValueError(f"FlagTree Triton bridge requires CUDA {name}.")
        if tensor.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError(
                "FlagTree Triton bridge only supports float16/bfloat16/float32 "
                f"{name}, but got {tensor.dtype}."
            )

    def _triton_mm(
        self,
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from flagos.flagtree_impl.flagtree_triton_ops import triton_mm

        return triton_mm(lhs=lhs, rhs=rhs, bias=bias)

    def _triton_activation_forward(
        self,
        x: torch.Tensor,
        spec: ActivationSpec,
    ) -> torch.Tensor:
        from flagos.flagtree_impl.flagtree_triton_ops import triton_activation_forward

        return triton_activation_forward(x=x, spec=spec)

    def _triton_activation_backward(
        self,
        grad_output: torch.Tensor,
        activation_input: torch.Tensor,
        spec: ActivationSpec,
    ) -> torch.Tensor:
        from flagos.flagtree_impl.flagtree_triton_ops import triton_activation_backward

        return triton_activation_backward(
            grad_output=grad_output,
            activation_input=activation_input,
            spec=spec,
        )

    def perceptron_forward(
        self,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        module_specs: Sequence[ActivationSpec],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        self._validate_tensor(x_2d, "input")
        self._validate_tensor(weight, "weight")
        out = self._triton_mm(
            lhs=x_2d,
            rhs=weight.transpose(0, 1).contiguous(),
            bias=bias,
        )
        activation_inputs = []
        for spec in module_specs:
            activation_inputs.append(out)
            out = self._triton_activation_forward(out, spec)
        return out, tuple(activation_inputs)

    def perceptron_backward(
        self,
        grad_output_2d: torch.Tensor,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        module_specs: Sequence[ActivationSpec],
        saved_tensors: Tuple[torch.Tensor, ...],
        has_bias: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        self._validate_tensor(grad_output_2d, "grad_output")
        self._validate_tensor(x_2d, "input")
        self._validate_tensor(weight, "weight")

        grad_2d = grad_output_2d
        for spec, activation_input in zip(
            reversed(module_specs),
            reversed(saved_tensors),
        ):
            grad_2d = self._triton_activation_backward(
                grad_output=grad_2d,
                activation_input=activation_input,
                spec=spec,
            )

        grad_input = self._triton_mm(
            lhs=grad_2d.contiguous(),
            rhs=weight.contiguous(),
        )
        grad_weight = self._triton_mm(
            lhs=x_2d.transpose(0, 1).contiguous(),
            rhs=grad_2d.contiguous(),
        ).transpose(0, 1).contiguous()
        grad_bias = grad_2d.sum(dim=0) if has_bias else None
        return grad_input, grad_weight, grad_bias


def _load_symbol(target: str):
    module_name, symbol_name = target.rsplit(":", 1)
    module = importlib.import_module(module_name)
    symbol = getattr(module, symbol_name)
    return symbol


def _strict_mode_enabled() -> bool:
    value = os.environ.get(_FLAGTREE_STRICT_ENV, "").strip().lower()
    return value in ("1", "true", "yes", "on")


def _build_bridge(symbol, backend_name: Optional[str]):
    if isinstance(symbol, type):
        return symbol(backend_name=backend_name)
    if callable(symbol):
        return symbol(backend_name=backend_name)
    return symbol


def _default_bridge(backend_name: Optional[str]):
    if is_flagtree_runtime_available():
        return FlagTreeTritonBridge(backend_name=backend_name)
    return PytorchFlagTreeBridge(backend_name=backend_name)


@lru_cache(maxsize=1)
def get_flagtree_bridge():
    target = os.environ.get(_FLAGTREE_BRIDGE_ENV, "").strip()
    backend_name = os.environ.get(_FLAGTREE_BACKEND_ENV, "").strip() or None

    bridge = None
    if target:
        symbol = _load_symbol(target)
        bridge = _build_bridge(symbol, backend_name)
    else:
        bridge = _default_bridge(backend_name)

    if _strict_mode_enabled() and getattr(bridge, "is_fallback", False):
        raise RuntimeError(
            "FlagTree backend is enabled, but no real FlagTree bridge was loaded. "
            "Install the `flagtree` runtime and/or set "
            "TZREC_FLAGTREE_BRIDGE=<python.module>:<bridge_symbol>."
        )

    return bridge
