# SPDX-License-Identifier: LGPL-3.0-or-later
"""Wheel entry point for the ``deepmd.pt_expt`` SPI v1.

The module registers three independent services: the unified ``musa_general``
training engine (``deepmd.pt_expt.training_engine``), the ``fast_nano`` engine
kept for ``v1.0.0-nano`` backward compatibility, and the ``musa`` device
provider (``deepmd.pt_expt``). It also performs the zero-environment-variable
device auto-mount through :func:`deepmd_musa_ext.plugin.mount`. Each host lookup
is guarded on its own, so a host that exposes only some of the APIs still
imports cleanly. Importing this module never imports torch, torch_musa or
triton, and it is inert when the optional host, or its accelerator SPI, is
absent.
"""


def fast_nano_factory():
    from .nano.spi_engine import FastNanoEngine

    return FastNanoEngine()


def general_dpa_factory():
    from .dpa_adapter import DPAAdapter

    return DPAAdapter()


def _device_factory():
    from .device import MusaDevice

    return MusaDevice()


def _register() -> None:
    try:
        import deepmd  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "deepmd":
            raise
        return

    try:
        from deepmd.pt_expt.accelerator import register_engine
    except ImportError:
        pass
    else:
        register_engine("fast_nano", fast_nano_factory, api_version=1)
        register_engine("musa_general", general_dpa_factory, api_version=1)

    try:
        from deepmd.pt_expt.accelerator import register_provider
    except ImportError:
        pass
    else:
        register_provider(
            "device",
            "musa",
            _device_factory,
            api_version=1,
            capabilities=("stream", "event", "memory_info", "workspace"),
        )

    from . import plugin

    plugin.mount()


_register()
