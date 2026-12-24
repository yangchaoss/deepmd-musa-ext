import importlib
import torch
import pytest


def test_sezm_fallback_when_libs_missing():
    """Importing and calling register/patch cleanly returns False when .so files are absent."""
    import os
    import deepmd_musa_ext.sezm.sezm_so2_value as mod

    orig = os.environ.get("DP_SEZM_LIB_DIR")
    os.environ["DP_SEZM_LIB_DIR"] = "/nonexistent/sezm_lib_dir"
    try:
        reloaded = importlib.reload(mod)
        assert reloaded.sezm_available() is False
        assert reloaded.register_musa_sezm() is False
        assert reloaded.patch_dpa4_model(torch.nn.Linear(4, 4)) is False
    finally:
        if orig is None:
            os.environ.pop("DP_SEZM_LIB_DIR", None)
        else:
            os.environ["DP_SEZM_LIB_DIR"] = orig
        importlib.reload(mod)


def test_sezm_route_c_import_and_patch(monkeypatch):
    import deepmd_musa_ext.sezm.sezm_so2_value as mod

    if not mod.sezm_available():
        pytest.skip("Route C .so libraries not built/present in DP_SEZM_LIB_DIR")

    monkeypatch.setenv("DP_CUDA_TRAIN", "1")
    mod.register_musa_sezm()
    try:
        from deepmd.pt_expt.kernels.cuda.dpa4.so2_conv_train import op_available
        from deepmd.pt_expt.descriptor.dpa4 import DescrptDPA4
    except ImportError:
        pytest.skip("deepmd.pt_expt not on PYTHONPATH")

    assert op_available() is True
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA device not available")

    dev = torch.device("musa:0")
    desc = DescrptDPA4(
        ntypes=4, sel=64, rcut=6.0, channels=128, lmax=3, n_blocks=1,
        mixing_layers=3, use_env_seed=True, edge_cartesian=False,
    ).to(dev)
    mod.patch_dpa4_model(desc)
    assert desc._packed_wigner_train is True
    assert sum(
        1 for m in desc.modules()
        if type(m).__name__ == "EquivariantRMSNorm" and m.forward.__name__ == "_norm_fwd"
    ) == 2
    assert sum(
        1 for m in desc.modules()
        if type(m).__name__ == "GeometricInitialEmbedding" and m._cuda_scatter
    ) == 1
