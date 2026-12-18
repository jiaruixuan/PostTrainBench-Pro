import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import fetch_datasets, publish_datasets


class DatasetAccessTest(unittest.TestCase):
    def test_publish_and_fetch_with_both_visibilities(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            src = root / "math/data/bench/test.jsonl"
            src.parent.mkdir(parents=True)
            src.write_bytes(b"{}\n")
            manifest = root / "manifest.json"
            build = ["--source-root", folder, "--bundle", "math", "--manifest", str(manifest),
                     "--repo", "owner/dataset"]
            fetch = ["--dest", str(root / "out"), "--manifest", str(manifest), "--force"]

            def copy(url, target, token):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(src.read_bytes())

            for public in (True, False):
                publish_datasets.main(build + (["--public"] if public else []))
                data = json.loads(manifest.read_text())
                self.assertEqual(data["private"], not public)
                self.assertEqual(data["bundles"][0]["source"], "public" if public else "private")
                with patch.dict(os.environ, HF_TOKEN=""), patch.object(fetch_datasets, "download", side_effect=copy) as download:
                    if public:
                        self.assertEqual(fetch_datasets.main(fetch), 0)
                        self.assertEqual(fetch_datasets.main(fetch[:4] + ["--check"]), 0)
                        download.reset_mock()
                    else:
                        self.assertEqual(fetch_datasets.main(fetch), 3)
                        download.assert_not_called()
                    self.assertEqual(fetch_datasets.main(fetch + ["--token", "fixture"]), 0)
                    download.assert_called_once_with(
                        "https://huggingface.co/datasets/owner/dataset/resolve/main/math/bench/test.jsonl",
                        root / "out/datasets/math/data/bench/test.jsonl", None if public else "fixture")
