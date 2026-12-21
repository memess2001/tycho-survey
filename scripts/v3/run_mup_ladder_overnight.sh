#!/usr/bin/env bash
# Overnight Controlled μP Scale-Ladder Suite on s7 (RTX PRO 6000 96GB).
# Usage:
#   nohup bash scripts/v3/run_mup_ladder_overnight.sh [BASE_LR] > work/v3_mup_ladder/overnight.log 2>&1 &
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-$REPO_ROOT/.venv_gpu/bin/python}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/work/stage2_data}"
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/work/v3_mup_ladder}"
BASE_LR="${1:-2e-3}"
SP_LR="${SP_LR:-2e-3}"
BASE_WD="${BASE_WD:-0.1}"
TOTAL_STEPS="${TOTAL_STEPS:-15260}"
WARMUP_STEPS="${WARMUP_STEPS:-400}"
ANNEAL_STEPS="${ANNEAL_STEPS:-2000}"
MICRO_BATCH="${MICRO_BATCH:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
WAIT_IDLE="${WAIT_IDLE:-1}"

mkdir -p "$OUT_ROOT"
echo "=== μP Scale-Ladder Overnight Launcher ==="
echo "UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) | git: $(git rev-parse --short HEAD)"
echo "BASE_LR=$BASE_LR SP_LR=$SP_LR BASE_WD=$BASE_WD STEPS=$TOTAL_STEPS MB=$MICRO_BATCH GA=$GRAD_ACCUM WAIT_IDLE=$WAIT_IDLE"

wait_for_gpu_ready() {
  local need_mib="$1"
  local ok_streak=0
  while true; do
    local line util free_mib
    line=$(nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits | head -n 1)
    util=$(echo "$line" | awk -F',' '{gsub(/ /,"",$1); print $1}')
    free_mib=$(echo "$line" | awk -F',' '{gsub(/ /,"",$2); print $2}')
    if [[ "$WAIT_IDLE" == "1" ]]; then
      if [[ -n "$free_mib" && "$free_mib" -ge 80000 && -n "$util" && "$util" -le 20 ]]; then
        ok_streak=$((ok_streak + 1))
        if [[ "$ok_streak" -ge 2 ]]; then
          echo "[GPU IDLE OK] util=${util}% free=${free_mib} MiB ($(date -u +%H:%M:%SZ))"
          break
        fi
        sleep 15
        continue
      fi
      ok_streak=0
      echo "[GPU WAIT IDLE] util=${util:-?}% free=${free_mib:-0} MiB; sleeping 60s ($(date -u +%H:%M:%SZ))"
      sleep 60
    else
      if [[ -n "$free_mib" && "$free_mib" -ge "$need_mib" ]]; then
        echo "[VRAM OK] free=${free_mib} MiB >= ${need_mib} MiB ($(date -u +%H:%M:%SZ))"
        break
      fi
      echo "[VRAM WAIT] free=${free_mib:-0} MiB < ${need_mib} MiB; sleeping 60s ($(date -u +%H:%M:%SZ))"
      sleep 60
    fi
  done
}

# Step 0: Automated IC-μP1 Coordinate Check on real FineWeb-Edu val.bin
if [[ ! -f "$OUT_ROOT/coord_check/coord_check.json" ]]; then
  wait_for_gpu_ready 18000
  echo ">>> Running GPU IC-μP1 Coordinate Check..."
  "$PYTHON" -u scripts/v3/train_mup_ladder.py \
    --coord-check \
    --coord-widths 128 256 512 768 \
    --d-base 256 --n-layers 12 --seq-len 128 \
    --coord-lr 1e-3 --coord-steps 10 --base-wd "$BASE_WD" \
    --val-bin "$DATA_DIR/val.bin" \
    --out-dir "$OUT_ROOT/coord_check"
fi

run_arm() {
  local name="$1"
  local mode="$2"
  local d_model="$3"
  local seed="$4"
  local lr="$5"
  local density="$6"
  local need_mib="$7"
  local out_dir="$OUT_ROOT/$name"
  if [[ -f "$out_dir/DONE" ]]; then
    echo ">>> [SKIP] $name already DONE"
    return 0
  fi
  wait_for_gpu_ready "$need_mib"
  echo ">>> [START] $name (mode=$mode d=$d_model s=$seed lr=$lr density=$density) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PYTHON" -u scripts/v3/train_mup_ladder.py \
    --param-mode "$mode" \
    --wd-mode indep \
    --d-model "$d_model" --d-base 256 --n-layers 12 --seq-len 512 \
    --base-lr "$lr" --base-wd "$BASE_WD" \
    --seed "$seed" \
    --total-steps "$TOTAL_STEPS" --warmup-steps "$WARMUP_STEPS" --anneal-steps "$ANNEAL_STEPS" \
    --micro-batch "$MICRO_BATCH" --grad-accum "$GRAD_ACCUM" \
    --dataset bin --train-bin "$DATA_DIR/train.bin" --val-bin "$DATA_DIR/val.bin" \
    --compile --save-ckpts --ckpt-density "$density" --resume \
    --out-dir "$out_dir"
}

# Phase 1: Full 4-width μP Ladder (Seed 42, full 31-checkpoint density)
run_arm "mup_indep_d128_s42" "mup" 128 42 "$BASE_LR" "full" 10000
run_arm "mup_indep_d256_s42" "mup" 256 42 "$BASE_LR" "full" 12000
run_arm "mup_indep_d512_s42" "mup" 512 42 "$BASE_LR" "full" 18000
run_arm "mup_indep_d768_s42" "mup" 768 42 "$BASE_LR" "full" 24000

# Phase 2: SP Control Ladder (Seed 42, light 18-checkpoint density)
run_arm "sp_d128_s42" "sp" 128 42 "$SP_LR" "light" 10000
run_arm "sp_d512_s42" "sp" 512 42 "$SP_LR" "light" 18000

# Phase 3: Seed 43 Replication across all 4 widths (light 18-checkpoint density)
run_arm "mup_indep_d128_s43" "mup" 128 43 "$BASE_LR" "light" 10000
run_arm "mup_indep_d256_s43" "mup" 256 43 "$BASE_LR" "light" 12000
run_arm "mup_indep_d512_s43" "mup" 512 43 "$BASE_LR" "light" 18000
run_arm "mup_indep_d768_s43" "mup" 768 43 "$BASE_LR" "light" 24000

echo "=== ALL OVERNIGHT ARMS COMPLETED at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
