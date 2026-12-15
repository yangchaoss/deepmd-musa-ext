# SPDX-License-Identifier: LGPL-3.0-or-later
"""Register the factory only. Coexist with older hosts that lack the provider SPI."""


def _factory():
    from .device import MusaDevice

    return MusaDevice()


def _register() -> None:
    try:
        from deepmd.pt_expt.utils.accelerator import register_provider
    except ModuleNotFoundError as exc:
        if exc.name != "deepmd.pt_expt.utils.accelerator":
            raise
        return
    register_provider(
        "device",
        "musa",
        _factory,
        api_version=1,
        capabilities=("stream", "event", "memory_info", "workspace"),
    )


_register()
