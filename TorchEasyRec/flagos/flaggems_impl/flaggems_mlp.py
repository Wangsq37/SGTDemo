from contextlib import nullcontext
from functools import lru_cache
import importlib
import logging
import sys
import warnings

import torch
from torch import nn

from flagos.flaggems_impl.backend import (
    get_flaggems_log_path,
    is_flaggems_record_enabled,
    is_flaggems_record_once,
    is_flaggems_verbose,
)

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


@lru_cache(maxsize=None)
def _warn_once(message: str) -> None:
    warnings.warn(message, RuntimeWarning, stacklevel=3)


@lru_cache(maxsize=None)
def _info_once(message: str) -> None:
    if is_flaggems_verbose():
        print(f"[FlagGems] {message}", file=sys.stderr, flush=True)
        logger.info(message)


def _describe_flaggems_module(flaggems_module) -> str:
    module_name = getattr(flaggems_module, "__name__", "<unknown>")
    version = getattr(flaggems_module, "__version__", "<unknown>")
    vendor = getattr(flaggems_module, "vendor_name", "<unknown>")
    return f"module={module_name}, version={version}, vendor={vendor}"


def _build_use_gems_kwargs() -> dict:
    kwargs = {}
    if is_flaggems_record_enabled():
        kwargs["record"] = True
        kwargs["once"] = is_flaggems_record_once()
        log_path = get_flaggems_log_path()
        if log_path is not None:
            kwargs["path"] = log_path
    return kwargs


def flaggems_perceptron(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
) -> torch.Tensor:
    flaggems_module = _load_flaggems_module()
    if flaggems_module is None:
        _warn_once(
            "TZREC_MLP_BACKEND=flaggems but FlagGems is not installed; "
            "falling back to PyTorch for MLP."
        )
        return pytorch_perceptron(x, linear, post_modules)

    use_gems = getattr(flaggems_module, "use_gems", None)
    if not callable(use_gems):
        _warn_once(
            "TZREC_MLP_BACKEND=flaggems but flag_gems.use_gems() is unavailable; "
            "falling back to PyTorch for MLP."
        )
        return pytorch_perceptron(x, linear, post_modules)

    use_gems_kwargs = _build_use_gems_kwargs()
    success_message = (
        "FlagGems MLP backend activated successfully; "
        + _describe_flaggems_module(flaggems_module)
    )
    if use_gems_kwargs.get("record"):
        success_message += (
            ", record=True"
            + (
                f", log_path={use_gems_kwargs['path']}"
                if "path" in use_gems_kwargs
                else ""
            )
        )

    context = use_gems(**use_gems_kwargs) if callable(use_gems) else nullcontext()
    with context:
        _info_once(success_message)
        return pytorch_perceptron(x, linear, post_modules)
