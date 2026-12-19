# SPDX-License-Identifier: LGPL-3.0-or-later
"""AOTI adapter loading stays lazy and verifies source before execution."""

import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


class AotiTests(unittest.TestCase):
    def test_import_has_no_runtime_side_effects(self):
        subprocess.run(
            [sys.executable, "-S", "-c", """
import sys
import deepmd_musa_ext
import deepmd_musa_ext.export.aoti
assert not {'torch', 'torch_musa', 'triton', 'musa_runtime'} & set(sys.modules)
assert not {'aoti_scratch_compat', 'aoti_bmm_compat'} & set(sys.modules)
"""],
            check=True,
        )

    def test_adapter_hash_is_checked_before_execution(self):
        from deepmd_musa_ext.export import aoti

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            marker = root / "executed"
            module_path = root / "aoti_scratch_compat.py"
            module_path.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
            old_path = list(sys.path)
            old_digest = aoti.DIGESTS["aoti_scratch_compat"]
            try:
                sys.path.insert(0, temporary)
                importlib.invalidate_caches()
                aoti.DIGESTS["aoti_scratch_compat"] = "0" * 64
                with self.assertRaisesRegex(RuntimeError, "Unvalidated export adapter"):
                    aoti._load_adapter("aoti_scratch_compat")
                self.assertFalse(marker.exists())
            finally:
                sys.path[:] = old_path
                aoti.DIGESTS["aoti_scratch_compat"] = old_digest
                sys.modules.pop("aoti_scratch_compat", None)

    def test_validated_adapter_loads(self):
        from deepmd_musa_ext.export import aoti

        with tempfile.TemporaryDirectory() as temporary:
            module_path = Path(temporary) / "aoti_scratch_compat.py"
            module_path.write_text("VALUE = 7\n")
            old_path = list(sys.path)
            old_digest = aoti.DIGESTS["aoti_scratch_compat"]
            try:
                sys.path.insert(0, temporary)
                importlib.invalidate_caches()
                aoti.DIGESTS["aoti_scratch_compat"] = hashlib.sha256(
                    module_path.read_bytes()
                ).hexdigest()
                module = aoti._load_adapter("aoti_scratch_compat")
                self.assertEqual(module.VALUE, 7)
            finally:
                sys.path[:] = old_path
                aoti.DIGESTS["aoti_scratch_compat"] = old_digest
                sys.modules.pop("aoti_scratch_compat", None)


if __name__ == "__main__":
    unittest.main()
