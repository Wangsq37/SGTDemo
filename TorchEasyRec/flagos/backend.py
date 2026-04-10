from enum import Enum
from functools import lru_cache
from importlib import metadata as importlib_metadata
import importlib.util
import os
from typing import Optional, Union


class OpBackend(str, Enum):
    AUTO = "auto"
    PYTORCH = "pytorch"
    FLAGGEMS = "flaggems"
    FLAGTREE = "flagtree"


_DEFAULT_ENV = "TZREC_OP_BACKEND"
_MLP_ENV = "TZREC_MLP_BACKEND"
_FLAGTREE_BACKEND_ENV = "FLAGTREE_BACKEND"
_FLAGTREE_BRIDGE_ENV = "TZREC_FLAGTREE_BRIDGE"
_FLAGTREE_DIST_NAME = "flagtree"


def _normalize_backend(name: Union[str, "OpBackend", None]) -> OpBackend:
    if isinstance(name, OpBackend):
        return name
    if name is None:
        return OpBackend.AUTO
    normalized = str(name).strip().lower()
    for backend in OpBackend:
        if normalized == backend.value:
            return backend
    raise ValueError(
        f"Unsupported backend [{name}], expected one of: "
        + ", ".join(x.value for x in OpBackend)
    )


@lru_cache(maxsize=1)
def is_flaggems_available() -> bool:
    return (
        importlib.util.find_spec("flag_gems") is not None
        or importlib.util.find_spec("flaggems") is not None
    )


@lru_cache(maxsize=1)
def _has_distribution(distribution_name: str) -> bool:
    try:
        importlib_metadata.distribution(distribution_name)
        return True
    except importlib_metadata.PackageNotFoundError:
        return False


@lru_cache(maxsize=1)
def is_flagtree_runtime_available() -> bool:
    return _has_distribution(_FLAGTREE_DIST_NAME)


def is_flagtree_bridge_configured() -> bool:
    return bool(os.environ.get(_FLAGTREE_BRIDGE_ENV, "").strip())


def is_flagtree_configured() -> bool:
    return is_flagtree_bridge_configured() or is_flagtree_runtime_available()


def get_requested_backend(env_var: str = _DEFAULT_ENV) -> OpBackend:
    return _normalize_backend(os.environ.get(env_var))


def get_mlp_requested_backend() -> OpBackend:
    mlp_backend = os.environ.get(_MLP_ENV)
    if mlp_backend is not None:
        return _normalize_backend(mlp_backend)
    return get_requested_backend()


def resolve_mlp_backend(
    preferred: Optional[Union[str, OpBackend]] = None,
) -> OpBackend:
    requested = _normalize_backend(preferred)
    if requested == OpBackend.AUTO:
        requested = get_mlp_requested_backend()

    if requested == OpBackend.AUTO:
        if is_flaggems_available():
            return OpBackend.FLAGGEMS
        if is_flagtree_configured():
            return OpBackend.FLAGTREE
        return OpBackend.PYTORCH
    return requested
