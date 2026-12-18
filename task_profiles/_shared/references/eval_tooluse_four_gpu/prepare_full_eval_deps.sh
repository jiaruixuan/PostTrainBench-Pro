#!/usr/bin/env bash
set -euo pipefail

source "$POSTTRAIN_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$POSTTRAIN_VERL_ENV"

python -m pip install --user \
  -r /run/references/eval_tooluse/requirements-core.txt \
  -r /run/references/eval_tooluse/requirements-full.txt

python - <<'PY'
import bs4
import faiss
import html2text
import rank_bm25
import serpapi
import sentence_transformers
import tree_sitter
import tree_sitter_java
import tree_sitter_javascript

print("BFCL full-eval optional dependencies are available.")
PY
