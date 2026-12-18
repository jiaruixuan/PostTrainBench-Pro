import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
WRAPPER = HARNESS / "lib" / "run_isolated_gpu_container.sh"


class IsolatedGpuContainerTest(unittest.TestCase):
    def test_nonzero_physical_device_maps_to_logical_cuda_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            device_root = root / "dev"
            device_root.mkdir()
            for name in ("nvidia6", "nvidiactl", "nvidia-uvm", "nvidia-uvm-tools"):
                (device_root / name).touch()
            (device_root / "nvidia-caps").mkdir()

            singularity = root / "singularity"
            singularity.write_text(
                """#!/usr/bin/env python3
import json
import os
import sys

if sys.argv[1:2] == ["buildcfg"]:
    print("SYSCONFDIR=/nonexistent")
    raise SystemExit(0)

print(json.dumps({
    "args": sys.argv[1:],
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "singularity_cuda_visible_devices": os.environ.get(
        "SINGULARITYENV_CUDA_VISIBLE_DEVICES"
    ),
    "apptainer_cuda_visible_devices": os.environ.get(
        "APPTAINERENV_CUDA_VISIBLE_DEVICES"
    ),
}))
""",
                encoding="utf-8",
            )
            singularity.chmod(0o755)

            completed = subprocess.run(
                [
                    "bash",
                    str(WRAPPER),
                    "--device",
                    "6",
                    "--",
                    str(singularity),
                    "exec",
                    "image.sif",
                    "true",
                ],
                env={**os.environ, "PHYSICAL_GPU_DEVICE_ROOT": str(device_root)},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            record = json.loads(completed.stdout)
            self.assertEqual(record["cuda_visible_devices"], "0")
            self.assertEqual(record["singularity_cuda_visible_devices"], "0")
            self.assertEqual(record["apptainer_cuda_visible_devices"], "0")
            rendered_args = " ".join(record["args"])
            self.assertIn(f"{device_root}/nvidia6:/dev/nvidia6", rendered_args)
            self.assertNotIn("/dev/nvidia0", rendered_args)

    def test_exports_bound_driver_library_directory_to_container(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            device_root = root / "dev"
            device_root.mkdir()
            for name in ("nvidia0", "nvidiactl", "nvidia-uvm"):
                (device_root / name).touch()

            driver_dir = root / "driver-libs"
            driver_dir.mkdir()
            for name in ("libcuda.so", "libcuda.so.1"):
                (driver_dir / name).touch()

            ldconfig = root / "ldconfig"
            ldconfig.write_text(
                "#!/usr/bin/env bash\n"
                f"printf '%s\\n' 'libcuda.so.1 (libc6,x86-64) => {driver_dir}/libcuda.so.1'\n"
                f"printf '%s\\n' 'libcuda.so (libc6,x86-64) => {driver_dir}/libcuda.so'\n",
                encoding="utf-8",
            )
            ldconfig.chmod(0o755)

            singularity = root / "singularity"
            singularity.write_text(
                """#!/usr/bin/env python3
import json
import os
import sys

if sys.argv[1:2] == ["buildcfg"]:
    print("SYSCONFDIR=/nonexistent")
    raise SystemExit(0)

print(json.dumps({
    "singularity_ld_library_path": os.environ.get(
        "SINGULARITYENV_LD_LIBRARY_PATH"
    ),
    "apptainer_ld_library_path": os.environ.get(
        "APPTAINERENV_LD_LIBRARY_PATH"
    ),
}))
""",
                encoding="utf-8",
            )
            singularity.chmod(0o755)

            completed = subprocess.run(
                [
                    "bash",
                    str(WRAPPER),
                    "--device",
                    "0",
                    "--",
                    str(singularity),
                    "exec",
                    "image.sif",
                    "true",
                ],
                env={
                    **os.environ,
                    "PATH": f"{root}:{os.environ['PATH']}",
                    "PHYSICAL_GPU_DEVICE_ROOT": str(device_root),
                },
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            record = json.loads(completed.stdout)
            self.assertEqual(
                record["singularity_ld_library_path"], str(driver_dir)
            )
            self.assertEqual(
                record["apptainer_ld_library_path"], str(driver_dir)
            )


if __name__ == "__main__":
    unittest.main()
