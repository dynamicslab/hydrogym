"""JAX-Fluids backend; the environment classes are imported on first access (see ``hydrogym.jaxfluids.envs``)."""

import importlib

_EXPORTS = {
    "Nozzle2D": "hydrogym.jaxfluids.envs.nozzle",
    "Nozzle3D": "hydrogym.jaxfluids.envs.nozzle",
    "ChannelFlowJXFEnv": "hydrogym.jaxfluids.envs.channel",
    "Kolmogorov2D": "hydrogym.jaxfluids.envs.kolmogorov",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
