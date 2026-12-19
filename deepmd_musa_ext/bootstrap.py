# SPDX-License-Identifier: LGPL-3.0-or-later
"""Wheel entry point for the ``deepmd.pt_expt`` SPI v1.

The module registers two independent services: the ``fast_nano`` training
engine (``deepmd.pt_expt.training_engine``) and the ``musa`` device provider
(``deepmd.pt_expt``). Each host lookup is guarded on its own, so a host that
exposes only one of the two APIs still imports cleanly. Importing this module
never imports torch, torch_musa or triton, and it is inert when the optional
host, or its accelerator SPI, is absent.
"""


def fast_nano_factory():
    from .nano.spi_engine import FastNanoEngine

    return FastNanoEngine()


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


_register()
