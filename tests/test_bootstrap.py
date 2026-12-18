# SPDX-License-Identifier: LGPL-3.0-or-later
"""The wheel entry point is inert when the optional host is absent."""

import importlib
import sys
import unittest
from unittest.mock import patch


class BootstrapTests(unittest.TestCase):
    def test_missing_deepmd_host_is_a_clean_noop(self):
        module = importlib.import_module("deepmd_musa_ext.bootstrap")
        torch_loaded = "torch" in sys.modules
        torch_musa_loaded = "torch_musa" in sys.modules
        with patch.dict(sys.modules, {"deepmd": None}):
            importlib.reload(module)
        self.assertEqual("torch" in sys.modules, torch_loaded)
        self.assertEqual("torch_musa" in sys.modules, torch_musa_loaded)


if __name__ == "__main__":
    unittest.main()
