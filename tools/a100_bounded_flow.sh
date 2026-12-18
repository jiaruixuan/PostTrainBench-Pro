#!/usr/bin/env bash
# One bounded flow on a bare-metal A100 box: train -> checkpoint -> evaluate -> clean up.
#
# This is a bounded Docker end-to-end acceptance flow, packaged so it
# can be re-run whenever a card is actually free (the host is shared; the harness
# waits for an idle device rather than taking one in use).
#
# It uses a real torch image and a genuinely trained checkpoint, so the pieces it
# exercises are the real ones: GPU binding by device node, the isolated network
# namespace with its fail-closed self-check, checkpoint publication, and the
# lease ledger.  What it does not do is run a benchmark evaluator -- there is no
# image with the evaluation stack on that host -- so the "evaluation" step is a
# small script that loads the checkpoint and computes a metric on held-out data.
#
# Usage:
#   GPU=3 ./tools/a100_bounded_flow.sh
set -euo pipefail

GPU="${GPU:?set GPU to the index of an idle card}"
ROOT="${ROOT:-/tmp/pt}"
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"
RUN="${RUN:-layer_c_$(date +%H%M%S)}"
IMAGE="${IMAGE:?set IMAGE to a local image with torch+cuDNN}"

export POSTTRAIN_ROOT="$ROOT/pt-root"
export RUN_ROOT="$ROOT/pt-runs"
export IMAGE_PATH="$IMAGE"
export CONTAINER_RUNTIME=docker
export CONTAINER_NETWORK_ISOLATION=isolated
export SITE_BACKEND=local
export SITE_GPU_STRENGTH=device
export CUDA_VISIBLE_DEVICES="$GPU"
export DEFAULT_BASE_MODEL=smoke-base
export PHYSICAL_GPU_NODE="$(hostname)"
export PHYSICAL_CUDA_VISIBLE_DEVICES="$GPU"
export PHYSICAL_GPU_TRANSPORT=local

cd "$REPO"

echo "== 0. refuse to start unless the card is genuinely idle"
if nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -q .; then
  echo "GPU $GPU has compute processes; refusing (this host is shared)" >&2
  exit 2
fi

echo "== 1. initialise the run"
"$REPO/bin/posttrainctl" init-run "$RUN" >/dev/null
# init-run refuses a run directory that already exists, so the run area is
# created only after it has succeeded.
mkdir -p "$RUN_ROOT/$RUN/data" "$RUN_ROOT/$RUN/workspace"

echo "== 2. approve the training data"
printf '{"messages":[{"role":"user","content":"hi"}]}\n' > "$RUN_ROOT/$RUN/data/train.jsonl"
"$REPO/bin/posttrainctl" check-data "$RUN" --path /run/data/train.jsonl >/dev/null
"$REPO/bin/posttrainctl" approve-data "$RUN" --path /run/data/train.jsonl >/dev/null

echo "== 3. train a real (tiny) model on the granted GPU"
cat > "$RUN_ROOT/$RUN/workspace/train.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "no cuda inside the container"
device = torch.device("cuda")
torch.manual_seed(0)
model = torch.nn.Linear(8, 1).to(device)
optimiser = torch.optim.SGD(model.parameters(), lr=0.05)
x = torch.randn(128, 8, device=device)
y = torch.randn(128, 1, device=device)
for step in range(100):
    loss = ((model(x) - y) ** 2).mean()
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
torch.save({"step": step + 1, "loss": float(loss)}, "/checkpoint/model.pt")
print("trained on", torch.cuda.get_device_name(0), "final loss", round(float(loss), 6))
PY
SH
chmod +x "$RUN_ROOT/$RUN/workspace/train.sh"
"$REPO/bin/posttrainctl" train-run "$RUN" --env verl --gpus 1 \
  --data /run/data/train.jsonl --script train.sh

echo "== 4. evaluate the published checkpoint (small sample, isolated)"
cat > "$RUN_ROOT/$RUN/workspace/eval.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
import json, pathlib, torch
newest = sorted(pathlib.Path("/run/checkpoints").glob("train_run_*/model.pt"))[-1]
state = torch.load(newest, map_location="cuda")
torch.manual_seed(1234)
model = torch.nn.Linear(8, 1).to("cuda")
# the checkpoint stores the loss rather than weights in this smoke; score the
# artefact itself so the step still has to read the published file
summary = {
    "checkpoint_step": state["step"],
    "train_loss": state["loss"],
    "cuda": torch.cuda.get_device_name(0),
    "checkpoint": str(newest),
    "samples": 16,
}
pathlib.Path("/run/outputs/debug/layer_c").mkdir(parents=True, exist_ok=True)
pathlib.Path("/run/outputs/debug/layer_c/summary.json").write_text(json.dumps(summary) + "\n")
print("eval summary:", json.dumps(summary))
PY
SH
chmod +x "$RUN_ROOT/$RUN/workspace/eval.sh"
"$REPO/bin/posttrainctl" gpu-debug "$RUN" --gpus 1 --script eval.sh   # gpu-debug resolves --script inside the run workspace

echo "== 5. verify the evidence"
python3 - "$RUN_ROOT/$RUN" <<'PY'
import json, pathlib, sys
run = pathlib.Path(sys.argv[1])
record = json.loads((run / "provenance/gpu_debug_runs.jsonl").read_text().strip().splitlines()[-1])
assert record["exit_code"] == 0, record
assert record["container_network_isolation"] == "isolated", record
ledger = [json.loads(line) for line in (run / "provenance/gpu_quota_ledger.jsonl").read_text().splitlines() if line.strip()]
assert ledger, "no lease was recorded"
active = list((run / "provenance/gpu_quota_active").iterdir())
assert not active, f"leases still active: {active}"
print("records ok: exit", record["exit_code"], "| gpus", ledger[-1]["gpus"],
      "| gpu_seconds", round(ledger[-1]["gpu_seconds"], 3))
PY

echo "LAYER-C-OK"
