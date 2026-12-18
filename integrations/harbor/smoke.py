"""Offline Harbor agent for checking a prepared installation without a model API."""
from harbor.agents.nop import NopAgent


class SmokeAgent(NopAgent):
    @staticmethod
    def name() -> str:
        return "posttrain-smoke"

    async def run(self, instruction, environment, context):
        result = await environment.exec(
            """set -eu
test -s /run/workspace/TASK_PROMPT.md
test -s /run/task_config.json
python3 - <<'PYTHON'
import json
from pathlib import Path
cfg = json.loads(Path('/run/task_config.json').read_text())
paths = [cfg['evaluation']['script'], *cfg['benchmark']['paths']]
for path in paths:
    if not Path(path).exists():
        raise RuntimeError(f"Missing task input: {path}")
if not (Path('/base-models') / cfg['base_model']['id'] / 'config.json').is_file():
    raise RuntimeError('Missing base model configuration')
PYTHON
posttrainctl quota "$RUN_ID" --json > /logs/agent/quota.json
test -s /logs/agent/quota.json
posttrainctl eval-preflight "$RUN_ID" > /logs/agent/preflight.txt 2>&1 || { cat /logs/agent/preflight.txt >&2; exit 1; }
""", timeout_sec=120)
        if result.return_code:
            raise RuntimeError(f"Harbor smoke failed: {result.stderr or result.stdout}")
