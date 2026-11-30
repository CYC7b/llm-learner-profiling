#!/usr/bin/env bash
#SBATCH --job-name=fi071_fatbin_diag
#SBATCH --partition=gpu-a100
#SBATCH --qos=short
#SBATCH --time=00:50:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --output=results/phase2_dynamic/logs/%x_%j.out
#SBATCH --error=results/phase2_dynamic/logs/%x_%j.err
# Driver version, a fatbin-compression A/B on one trivial kernel, then the FlashInfer 0.7.1 FP8 probe
# with nvcc wrapped to drop only --compress-mode=size. Every step runs even if an earlier one fails.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129-fi071/venv
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
unset CUDA_LAUNCH_BLOCKING
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/fi071-diag-${SLURM_JOB_ID:?}-XXXXXX")"
trap 'rm -rf -- "$CACHE_ROOT"' EXIT
OUT="$PWD/results/phase2_dynamic/flashinfer_fatbin_diag_20261012/job_${SLURM_JOB_ID}"
mkdir -p "$OUT"
status=0

nvidia-smi > "$OUT/nvidia_smi.txt" 2>&1
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv > "$OUT/driver.csv" 2>&1
python -c "import json, torch; print(json.dumps({'driver_api': torch._C._cuda_getDriverVersion(), 'torch_cuda': torch.version.cuda}))" \
  > "$OUT/torch_driver.json" 2>&1

python scripts/diagnose_flashinfer_fatbin_sm80.py fatbin --output "$OUT/fatbin_ab.json" --work "$CACHE_ROOT/fatbin" || status=1

WRAP="$CACHE_ROOT/nvcc_wrap"
mkdir -p "$WRAP"
cat > "$WRAP/nvcc" <<EOF
#!/usr/bin/env bash
args=()
for a in "\$@"; do
  if [[ "\$a" == "--compress-mode=size" ]]; then echo stripped >> "$OUT/nvcc_wrapper.log"; continue; fi
  args+=("\$a")
done
exec "$CUDA_HOME/bin/nvcc" "\${args[@]}"
EOF
chmod +x "$WRAP/nvcc"
export FLASHINFER_NVCC="$WRAP/nvcc" FLASHINFER_WORKSPACE_BASE="$CACHE_ROOT/flashinfer"
python scripts/probe_flashinfer_gemma_sm80.py --expected-flashinfer 0.7.1 \
  --output "$OUT/probe_without_compress_mode.json" --jit-cache "$FLASHINFER_WORKSPACE_BASE" || status=1
python scripts/diagnose_flashinfer_fatbin_sm80.py elf --root "$FLASHINFER_WORKSPACE_BASE" --output "$OUT/jit_elf.json" || status=1
echo "wrapper stripped the flag $(grep -c stripped "$OUT/nvcc_wrapper.log" 2>/dev/null || echo 0) times"
exit $status
