#!/usr/bin/env bash
# Packs code, eval questions and the gold/index files into a private Kaggle dataset, then pushes the GPU kernel.
set -euo pipefail
cd "$(dirname "$0")/../.."
USER_NAME=$(kaggle config view 2>/dev/null | awk -F': ' '/username/ {print $2}')
DS="$USER_NAME/glp1-evidence-bundle"
STAGE=$(mktemp -d)
mkdir -p "$STAGE/dataset" "$STAGE/kernel" "$STAGE/bundle/data"
cp -R src eval "$STAGE/bundle/"
# code as of the v1 eval, so the holdout can be scored before and after the v2 changes
if [ -n "${V1_REF:-}" ]; then
  mkdir -p "$STAGE/bundle/src_v1" && git archive "$V1_REF" src | tar -x -C "$STAGE/bundle/src_v1" --strip-components=1
  cp src/evidence/evaluate.py "$STAGE/bundle/src_v1/evidence/evaluate.py"  # same scorer, v1 agent and tools
fi
cp -R data/export data/index "$STAGE/bundle/data/"
if [ -n "${RUNS:-}" ]; then echo "$RUNS" > "$STAGE/bundle/eval/kaggle_runs.json"; fi
find "$STAGE/bundle" -name __pycache__ -prune -exec rm -rf {} +
tar -czf "$STAGE/dataset/bundle.tar.gz" -C "$STAGE/bundle" .
cat > "$STAGE/dataset/dataset-metadata.json" <<JSON
{"title": "glp1-evidence-bundle", "id": "$DS", "licenses": [{"name": "other"}]}
JSON
if kaggle datasets status "$DS" >/dev/null 2>&1; then
  kaggle datasets version -p "$STAGE/dataset" -m "update bundle" -q
else
  kaggle datasets create -p "$STAGE/dataset" -q
fi
cp scripts/kaggle/agent_eval_kernel.py "$STAGE/kernel/agent_eval_kernel.py"
cat > "$STAGE/kernel/kernel-metadata.json" <<JSON
{"id": "$USER_NAME/glp1-evidence-agent-eval", "title": "glp1-evidence-agent-eval", "code_file": "agent_eval_kernel.py",
 "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["$DS"]}
JSON
echo "waiting for the dataset to be ready"
sleep 60  # status can still report the previous version as ready right after a new version upload
until kaggle datasets status "$DS" 2>/dev/null | grep -q ready; do sleep 10; done
kaggle kernels push -p "$STAGE/kernel"
