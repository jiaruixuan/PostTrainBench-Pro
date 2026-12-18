"""Fail-closed tests for the site configuration schema."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lib"))

from site_config import (  # noqa: E402 - path bootstrap above
    SiteConfigError,
    load_site_config,
    environment,
    validate_site_config,
)

MODULE = REPO / "lib/site_config.py"


def singularity_site() -> dict:
    return {
        "name": "yc-h100",
        "description": "a Slurm site with a shared image",
        "resource": {
            "backend": "slurm",
            "partition": "hn1",
            "gres": "gpu:h100:8",
            "limits": {"cpus": 8, "mem_mb": 65536},
        },
        "gpu_binding": {
            "strength": "device",
            "index_mapping": "identity",
            "physical_lock": True,
        },
        "container": {
            "runtime": "singularity",
            "image": "/opt/images/posttrain_base.sif",
            "image_digest": "sha256:" + "a" * 64,
            "network_isolation": "shared",
            "mounts": [
                {"source": "/data/benchmarks", "target": "/assets/benchmarks", "read_only": True},
            ],
            "overlay_size_mb": 8192,
        },
        "storage": {
            "run_root": "/runs",
            "asset_root": "/data/assets",
            "cache_root": "/data/cache",
        },
        "network": {"egress": False, "port_lease": "lease"},
    }


def local_site() -> dict:
    site = singularity_site()
    site["name"] = "a100-box"
    site["resource"] = {"backend": "local"}
    site["gpu_binding"] = {"strength": "env", "physical_lock": True}
    site["container"]["runtime"] = "docker"
    site["container"].pop("overlay_size_mb")
    site["container"]["network_isolation"] = "isolated"
    site["network"] = {"egress": False, "port_lease": "none"}
    return site


def mutate(site: dict, path: str, value) -> dict:
    """Set a dotted path (or delete it when value is DELETE)."""
    node = site
    parts = path.split(".")
    for part in parts[:-1]:
        node = node[part]
    if value is DELETE:
        node.pop(parts[-1], None)
    else:
        node[parts[-1]] = value
    return site


class _Delete:
    pass


DELETE = _Delete()


class ValidSiteTest(unittest.TestCase):
    def test_physical_lock_controls_pinning(self):
        for enabled in (True, False):
            site = singularity_site()
            site["gpu_binding"]["physical_lock"] = enabled
            self.assertEqual(environment(validate_site_config(site))["PT_GPU_PIN"],
                             "1" if enabled else "0")

    def test_bare_gres_and_unlocked_local_are_rejected(self):
        for value in ("gpu", "gpu:2"):
            site = singularity_site()
            site["resource"]["gres"] = value
            with self.assertRaises(SiteConfigError):
                validate_site_config(site)
        site = local_site()
        site["gpu_binding"]["physical_lock"] = False
        with self.assertRaisesRegex(SiteConfigError, "physical_lock=true"):
            validate_site_config(site)

    def test_unimplemented_index_translation_is_rejected(self):
        site = singularity_site()
        site["gpu_binding"]["index_mapping"] = "slurm-to-host"
        with self.assertRaisesRegex(SiteConfigError, "only identity"):
            validate_site_config(site)

    def test_each_backend_validates(self) -> None:
        for factory, backend in (
            (singularity_site, "slurm"),
            (local_site, "local"),
        ):
            with self.subTest(backend=backend):
                config = validate_site_config(factory())
                self.assertEqual(config.backend, backend)

    def test_local_site_may_omit_scheduler_facts(self) -> None:
        config = validate_site_config(local_site())
        self.assertIsNone(config.partition)
        self.assertIsNone(config.gres)
        self.assertIsNone(config.cpus)
        self.assertEqual(config.port_lease, "none")


class RejectionTest(unittest.TestCase):
    def assert_rejected(self, site: dict, fragment: str) -> None:
        with self.assertRaises(SiteConfigError) as caught:
            validate_site_config(site)
        self.assertIn(fragment, str(caught.exception))

    def test_unknown_key_is_rejected(self) -> None:
        self.assert_rejected(mutate(singularity_site(), "resource.queu", "hn1"), "unknown key")

    def test_unknown_nested_key_is_rejected(self) -> None:
        self.assert_rejected(
            mutate(singularity_site(), "container.mounts", [{"source": "/a", "target": "/run/workspace", "read_only": False, "mode": "rw"}]),
            "unknown key",
        )

    def test_protocol_field_is_rejected(self) -> None:
        self.assert_rejected(
            mutate(singularity_site(), "container.max_new_tokens", 32768),
            "protocol/score field",
        )

    def test_protocol_field_hidden_in_a_section_is_rejected(self) -> None:
        self.assert_rejected(
            mutate(singularity_site(), "resource.temperature", 0.6),
            "protocol/score field",
        )

    def test_placeholder_values_are_rejected(self) -> None:
        for value in ("CHANGEME", "<host>", "TODO", "replace_me"):
            with self.subTest(value=value):
                self.assert_rejected(mutate(singularity_site(), "storage.run_root", value), "placeholder")

    def test_empty_string_is_rejected(self) -> None:
        self.assert_rejected(mutate(singularity_site(), "storage.run_root", "  "), "non-empty")

    def test_missing_network_isolation_is_rejected(self) -> None:
        self.assert_rejected(
            mutate(singularity_site(), "container.network_isolation", DELETE), "network_isolation"
        )

    def test_missing_port_lease_is_rejected(self) -> None:
        self.assert_rejected(mutate(singularity_site(), "network.port_lease", DELETE), "port_lease")

    def test_isolated_with_a_lease_is_rejected(self) -> None:
        site = mutate(singularity_site(), "container.network_isolation", "isolated")
        self.assert_rejected(site, "must be 'none'")

    def test_shared_without_a_lease_is_rejected(self) -> None:
        self.assert_rejected(mutate(singularity_site(), "network.port_lease", "none"), "must be 'lease'")

    def test_local_with_a_partition_is_rejected(self) -> None:
        self.assert_rejected(mutate(local_site(), "resource.partition", "gpu-a100"), "scheduler fact")

    def test_local_with_gres_is_rejected(self) -> None:
        self.assert_rejected(mutate(local_site(), "resource.gres", "gpu:a100:1"), "scheduler fact")

    def test_slurm_with_a_allocation_block_is_rejected(self) -> None:
        self.assert_rejected(mutate(singularity_site(), "resource.allocation", {"job_id": "1"}), "unknown key")

    def test_bare_gpu_gres_is_rejected(self) -> None:
        self.assert_rejected(mutate(singularity_site(), "resource.gres", "gpu:8"), "device type")

    def test_image_without_digest_is_rejected(self) -> None:
        self.assert_rejected(
            mutate(singularity_site(), "container.image_digest", "posttrain:latest"), "pin the image"
        )

    def test_docker_with_overlay_is_rejected(self) -> None:
        site = local_site()
        site["container"]["overlay_size_mb"] = 8192
        self.assert_rejected(site, "Singularity/Apptainer")

    def test_mount_target_must_be_a_fixed_path(self) -> None:
        site = singularity_site()
        site["container"]["mounts"][0]["target"] = "/data/benchmarks"
        self.assert_rejected(site, "fixed container paths")

    def test_duplicate_mount_target_is_rejected(self) -> None:
        site = singularity_site()
        site["container"]["mounts"].append(
            {"source": "/other", "target": "/assets/benchmarks", "read_only": True}
        )
        self.assert_rejected(site, "duplicate mount target")

    def test_assets_must_be_read_only(self) -> None:
        site = singularity_site()
        site["container"]["mounts"][0]["read_only"] = False
        self.assert_rejected(site, "/assets/benchmarks is read-only")

    def test_site_may_not_override_a_run_area(self) -> None:
        site = singularity_site()
        site["container"]["mounts"].append(
            {"source": "/runs", "target": "/run/workspace", "read_only": False}
        )
        self.assert_rejected(site, "per-run mounts")

    def test_legacy_totals_must_divide_exactly(self) -> None:
        site = singularity_site()
        site["resource"]["limits"]["cpus"] = 15
        self.assert_rejected(site, "divide exactly")

    def test_per_gpu_values_reach_the_execution_environment(self) -> None:
        from site_config import environment
        site = singularity_site()
        site["resource"]["limits"] = {"cpus_per_gpu": 14, "mem_mb_per_gpu": 225280}
        values = environment(validate_site_config(site))
        self.assertEqual(values["PT_CPUS_PER_GPU"], "14")
        self.assertEqual(values["PT_MEM_PER_GPU"], "225280")
        self.assertEqual(values["PT_GPU_TYPE"], "h100")

    def test_docker_shm_size_is_consumed(self) -> None:
        from site_config import environment
        site = local_site()
        site["container"]["shm_size_mb"] = 4096
        self.assertEqual(environment(validate_site_config(site))["CONTAINER_SHM_SIZE_MB"], "4096")

    def test_proxy_without_egress_is_rejected(self) -> None:
        self.assert_rejected(
            mutate(singularity_site(), "network.proxy_url", "http://proxy:7890"),
            "requires network.egress",
        )

    def test_limits_are_required_for_slurm(self) -> None:
        self.assert_rejected(mutate(singularity_site(), "resource.limits", DELETE), "resource.limits")


class CommandLineTest(unittest.TestCase):
    def _check(self, payload: dict) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "site.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(MODULE), "check", str(path)],
                capture_output=True,
                text=True,
            )

    def test_valid_site_exits_zero(self) -> None:
        result = self._check(singularity_site())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok: yc-h100", result.stdout)

    def test_invalid_site_exits_two_with_a_message(self) -> None:
        result = self._check(mutate(singularity_site(), "resource.gres", "gpu:8"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("device type", result.stderr)

    def test_load_reports_a_missing_file(self) -> None:
        with self.assertRaises(SiteConfigError):
            load_site_config(Path("/nonexistent/site.json"))


class ExampleSiteTest(unittest.TestCase):
    """The shipped examples must always pass their own validator."""

    def test_every_example_validates_and_covers_all_backends(self) -> None:
        files = sorted((REPO / "examples/sites").glob("*.json"))
        self.assertGreaterEqual(len(files), 2, "each release profile needs an example")
        backends = set()
        for path in files:
            with self.subTest(site=path.name):
                backends.add(load_site_config(path).backend)
        self.assertEqual(backends, {"slurm", "local"})

    def test_the_singularity_fixture_pins_a_real_digest_shape(self) -> None:
        config = load_site_config(
            REPO / "tests/fixtures/sites/slurm-singularity.json"
        )
        self.assertEqual(config.network_isolation, "shared")
        self.assertEqual(config.port_lease, "lease")
        self.assertNotIn("0" * 32, config.image_digest)


if __name__ == "__main__":
    unittest.main()
