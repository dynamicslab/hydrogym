"""JAX-Fluids environments.

============================== ============================================== =======================================
Name                           Module                                         Description
============================== ============================================== =======================================
``Nozzle2D``, ``Nozzle3D``     ``hydrogym.jaxfluids.envs.nozzle``             nozzle shock-vector control (needs
                                                                              ``jaxfluids_rl`` and Hugging Face data)
``ChannelFlowJXFEnv``          ``hydrogym.jaxfluids.envs.channel``            turbulent channel at Re_tau 180 with
                                                                              wall jets (needs ``jaxfluids``)
``ChannelFlowJXFTCFlargeEnv``  ``hydrogym.jaxfluids.envs.channel_tcflarge``   experimental per-cell actuation
                                                                              variant of the channel
``Kolmogorov2D``               ``hydrogym.jaxfluids.envs.kolmogorov``         2D Kolmogorov flow, the finite-volume
                                                                              counterpart of ``hydrogym.jax``'s
                                                                              ``KolmogorovFlow``
============================== ============================================== =======================================

The classes are imported on first access, so that one environment does not need the dependencies of another.
"""

import importlib

_EXPORTS = {
    "Nozzle2D": "hydrogym.jaxfluids.envs.nozzle",
    "Nozzle3D": "hydrogym.jaxfluids.envs.nozzle",
    "ChannelFlowJXFEnv": "hydrogym.jaxfluids.envs.channel",
    "ChannelFlowJXFTCFlargeEnv": "hydrogym.jaxfluids.envs.channel_tcflarge",
    "Kolmogorov2D": "hydrogym.jaxfluids.envs.kolmogorov",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
