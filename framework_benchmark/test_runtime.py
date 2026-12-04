import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from framework_benchmark import runtime


class RuntimeEnvironmentTests(unittest.TestCase):
    def test_flashinfer_workspace_defaults_to_project_root(self):
        with patch.dict(os.environ, {}, clear=True):
            environment = runtime.environment()
            self.assertEqual(environment['FLASHINFER_WORKSPACE_BASE'], str(runtime.ROOT))
            self.assertNotIn('FLASHINFER_WORKSPACE_BASE', os.environ)

    def test_flashinfer_workspace_preserves_explicit_override(self):
        with patch.dict(os.environ, {'FLASHINFER_WORKSPACE_BASE': '/custom/flashinfer'}):
            environment = runtime.environment()
        self.assertEqual(environment['FLASHINFER_WORKSPACE_BASE'], '/custom/flashinfer')

    def test_dangling_home_cache_does_not_block_workspace_cache_creation(self):
        with tempfile.TemporaryDirectory(prefix='slime-runtime-') as directory:
            root = Path(directory)
            home = root / 'home'
            cache = home / '.cache' / 'flashinfer'
            cache.parent.mkdir(parents=True)
            cache.symlink_to(root / 'missing-cache-target', target_is_directory=True)
            workspace = root / 'workspace'
            workspace.mkdir()

            with patch.dict(os.environ, {'HOME': str(home)}, clear=True), patch.object(
                runtime, 'ROOT', workspace
            ):
                environment = runtime.environment()

            # FlashInfer appends .cache/flashinfer/version to its workspace base.
            flashinfer_cache = (
                Path(environment['FLASHINFER_WORKSPACE_BASE']) / '.cache' / 'flashinfer' / 'test-version'
            )
            flashinfer_cache.mkdir(parents=True)
            self.assertTrue(flashinfer_cache.is_dir())
            self.assertTrue(flashinfer_cache.is_relative_to(workspace))
            self.assertTrue(cache.is_symlink())
            self.assertFalse(cache.exists())


if __name__ == '__main__':
    unittest.main()
