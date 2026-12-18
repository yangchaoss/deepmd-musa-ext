# SPDX-License-Identifier: LGPL-3.0-or-later
"""Register the factory only. Coexist with older hosts that lack the provider SPI."""


def _factory():
    from .device import MusaDevice

    return MusaDevice()


def _engine():
    from .nano.provider import NanoTrainingEngine

    return NanoTrainingEngine()


def _register() -> None:
    try:
        import deepmd  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "deepmd":
            raise
        return
    try:
        from deepmd.pt_expt.accelerator import register_provider
    except ModuleNotFoundError as exc:
        if exc.name != "deepmd.pt_expt.accelerator":
            raise
        return
    register_provider(
        "device",
        "musa",
        _factory,
        api_version=1,
        capabilities=("stream", "event", "memory_info", "workspace"),
    )
    register_provider(
        "training_engine",
        "fast_nano",
        _engine,
        api_version=1,
        capabilities=("device_adam", "native_checkpoint"),
    )


_register()
