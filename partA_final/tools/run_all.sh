#!/usr/bin/env bash
set -euo pipefail

TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NB_DIR="${WF_NB_DIR:-$(cd "$TOOLS_DIR/../notebooks" && pwd)}"
PYTHON="${PYTHON:-python}"

if [ "$#" -gt 0 ]; then
  NOTEBOOKS=("$@")
else
  NOTEBOOKS=(01_preprocessing_eda.ipynb 02_leakage_ablation.ipynb 03_feature_analysis.ipynb)
fi

cd "$NB_DIR"
echo "notebook dir: $NB_DIR"
for var in WF_DATA_DIR WF_PRE_DIR WF_FEAT_DIR WF_SRC_DIR WF_N_TREES WF_N_TREES_DIAG; do
  echo "$var=${!var:-<default>}"
done

total_start=$(date +%s)
for nb in "${NOTEBOOKS[@]}"; do
  if [ ! -f "$nb" ]; then
    echo "missing notebook: $NB_DIR/$nb" >&2
    exit 1
  fi
  echo "running $nb"
  start=$(date +%s)
  "$PYTHON" - "$nb" <<'EOF'
import sys
import nbformat
from nbclient import NotebookClient

path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=None, kernel_name='python3', resources={'metadata': {'path': '.'}})
try:
    client.execute()
finally:
    nbformat.write(nb, path)
EOF
  end=$(date +%s)
  echo "finished $nb in $((end - start)) s"
done
echo "all done in $(( $(date +%s) - total_start )) s"
