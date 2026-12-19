# SPDX-License-Identifier: LGPL-3.0-or-later
"""Entry-point factory for the real ``deepmd.pt_expt`` training-engine SPI.

Importing this module never imports torch or the MUSA runtime, and it is
inert when the optional host predates the engine SPI.
"""


def fast_nano_factory():
    from .nano.spi_engine import FastNanoEngine

    return FastNanoEngine()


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
        return
    register_engine("fast_nano", fast_nano_factory, api_version=1)


_register()
