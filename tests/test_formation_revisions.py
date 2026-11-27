"""Check that historical Formation entry points can be recovered without private data."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from restore_formation_runtime import build, code_hashes, restore


class FormationRevisionTests(unittest.TestCase):
    def test_rebuilds_registered_sources(self):
        # Digests of the sorted filename-to-source-hash maps, excluding all run data.
        expected = {
            "formation_ssl_15360": "e7074ee1cfd2e562b4de1f8b00dd95d8768530e37ce8300d1a61b4d843e772ec",
            "formation_ssl_task_gate": "038767746cb6f84cfb7bbbcf4304b00ecbbb3aedb6ebac241ecf2f945a2e099a",
            "formation_ssl_ms_exploratory": "b1d61b4f46cabf3eaf5c31feec6927435a871f8fb4419363446768533d2c371a",
        }
        for revision, digest in expected.items():
            with self.subTest(revision=revision), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                build(revision, directory)
                content = json.dumps(code_hashes(directory), sort_keys=True).encode()
                self.assertEqual(hashlib.sha256(content).hexdigest(), digest)

    def test_existing_implementation_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "formation_ssl_15360"
            destination = run / "implementation"
            destination.mkdir(parents=True)
            script = destination / "expanded_train_formation_ssl.py"
            script.write_text("# local changes\n")
            with self.assertRaisesRegex(ValueError, "Existing implementation differs"):
                restore(run, check=False)
            self.assertEqual(list(destination.iterdir()), [script])
            self.assertEqual(script.read_text(), "# local changes\n")
