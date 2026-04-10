from typing import Optional

import torch
import triton
import triton.language as tl

from tzrec.ops._triton.triton_addmm import triton_addmm_fwd


_SUPPORTED_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
}

_SQRT_2 = 1.4142135623730951
_SQRT_1_2 = 0.7071067811865476
_SQRT_2_OVER_PI = 0.7978845608028654
_INV_SQRT_2PI = 0.3989422804014327


def _check_triton_mm_inputs(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
) -> None:
    if lhs.ndim != 2 or rhs.ndim != 2:
        raise ValueError("FlagTree Triton matmul only supports 2D tensors.")
    if lhs.device.type != "cuda" or rhs.device.type != "cuda":
        raise ValueError("FlagTree Triton matmul requires CUDA tensors.")
    if lhs.dtype != rhs.dtype:
        raise ValueError(
            f"FlagTree Triton matmul requires matching dtypes, got {lhs.dtype} and {rhs.dtype}."
        )
    if lhs.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            "FlagTree Triton matmul only supports float16/bfloat16/float32, "
            f"but got {lhs.dtype}."
        )
    if lhs.shape[1] != rhs.shape[0]:
        raise ValueError(
            "FlagTree Triton matmul got incompatible shapes "
            f"{tuple(lhs.shape)} x {tuple(rhs.shape)}."
        )


def triton_mm(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    _check_triton_mm_inputs(lhs, rhs)
    lhs = lhs.contiguous()
    rhs = rhs.contiguous()

    if bias is None:
        bias = torch.zeros(
            (rhs.shape[1],),
            dtype=lhs.dtype,
            device=lhs.device,
        )
    else:
        if bias.ndim != 1 or bias.shape[0] != rhs.shape[1]:
            raise ValueError(
                "FlagTree Triton matmul expects 1D bias with size equal to rhs.shape[1], "
                f"but got shape={tuple(bias.shape)}."
            )
        if bias.device != lhs.device or bias.dtype != lhs.dtype:
            bias = bias.to(device=lhs.device, dtype=lhs.dtype)
        bias = bias.contiguous()

    return triton_addmm_fwd(x=lhs, w=rhs, y=bias)


def _check_pointwise_input(x: torch.Tensor) -> torch.Tensor:
    if x.device.type != "cuda":
        raise ValueError("FlagTree Triton pointwise ops require CUDA tensors.")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            "FlagTree Triton pointwise ops only support float16/bfloat16/float32, "
            f"but got {x.dtype}."
        )
    return x.contiguous()


@triton.jit
def _tanh_approx(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def _activation_forward_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    ACT_KIND: tl.constexpr,
    GELU_APPROX_TANH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_fp32 = x.to(tl.float32)

    if ACT_KIND == 0:
        out = x_fp32
    elif ACT_KIND == 1:
        out = tl.maximum(x_fp32, 0.0)
    elif ACT_KIND == 2:
        sig = tl.sigmoid(x_fp32)
        out = x_fp32 * sig
    else:
        if GELU_APPROX_TANH:
            x3 = x_fp32 * x_fp32 * x_fp32
            inner = _SQRT_2_OVER_PI * (x_fp32 + 0.044715 * x3)
            out = 0.5 * x_fp32 * (1.0 + _tanh_approx(inner))
        else:
            out = 0.5 * x_fp32 * (1.0 + tl.erf(x_fp32 * _SQRT_1_2))

    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _activation_backward_kernel(
    grad_ptr,
    x_ptr,
    out_ptr,
    n_elements,
    ACT_KIND: tl.constexpr,
    GELU_APPROX_TANH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    grad = tl.load(grad_ptr + offsets, mask=mask)
    x = tl.load(x_ptr + offsets, mask=mask)
    grad_fp32 = grad.to(tl.float32)
    x_fp32 = x.to(tl.float32)

    if ACT_KIND == 0:
        out = grad_fp32
    elif ACT_KIND == 1:
        out = tl.where(x_fp32 > 0.0, grad_fp32, 0.0)
    elif ACT_KIND == 2:
        sig = tl.sigmoid(x_fp32)
        out = grad_fp32 * sig * (1.0 + x_fp32 * (1.0 - sig))
    else:
        if GELU_APPROX_TANH:
            x2 = x_fp32 * x_fp32
            inner = _SQRT_2_OVER_PI * (x_fp32 + 0.044715 * x_fp32 * x2)
            tanh_inner = _tanh_approx(inner)
            sech2 = 1.0 - tanh_inner * tanh_inner
            derivative = 0.5 * (1.0 + tanh_inner) + 0.5 * x_fp32 * sech2 * (
                _SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * x2)
            )
        else:
            derivative = 0.5 * (1.0 + tl.erf(x_fp32 * _SQRT_1_2))
            derivative += x_fp32 * tl.exp(-0.5 * x_fp32 * x_fp32) * _INV_SQRT_2PI
        out = grad_fp32 * derivative

    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


def _activation_kind(spec) -> tuple[int, bool]:
    kind = spec[0]
    if kind == "identity":
        return 0, False
    if kind == "relu":
        return 1, False
    if kind == "silu":
        return 2, False
    if kind == "gelu":
        return 3, spec[1] == "tanh"
    raise NotImplementedError(f"Unsupported FlagTree Triton activation spec: {spec}")


def triton_activation_forward(
    x: torch.Tensor,
    spec,
) -> torch.Tensor:
    x = _check_pointwise_input(x)
    act_kind, gelu_approx_tanh = _activation_kind(spec)
    if act_kind == 0:
        return x

    out = torch.empty_like(x)
    n_elements = x.numel()
    if n_elements == 0:
        return out

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
    _activation_forward_kernel[grid](
        x,
        out,
        n_elements,
        ACT_KIND=act_kind,
        GELU_APPROX_TANH=gelu_approx_tanh,
        BLOCK_SIZE=1024,
    )
    return out


def triton_activation_backward(
    grad_output: torch.Tensor,
    activation_input: torch.Tensor,
    spec,
) -> torch.Tensor:
    grad_output = _check_pointwise_input(grad_output)
    activation_input = _check_pointwise_input(activation_input)
    if grad_output.shape != activation_input.shape:
        raise ValueError(
            "FlagTree Triton activation backward expects grad_output and activation_input "
            f"to have the same shape, got {tuple(grad_output.shape)} vs "
            f"{tuple(activation_input.shape)}."
        )

    act_kind, gelu_approx_tanh = _activation_kind(spec)
    if act_kind == 0:
        return grad_output

    out = torch.empty_like(grad_output)
    n_elements = grad_output.numel()
    if n_elements == 0:
        return out

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
    _activation_backward_kernel[grid](
        grad_output,
        activation_input,
        out,
        n_elements,
        ACT_KIND=act_kind,
        GELU_APPROX_TANH=gelu_approx_tanh,
        BLOCK_SIZE=1024,
    )
    return out
