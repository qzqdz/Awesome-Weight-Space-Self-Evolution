#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-all}"
PY="/data/mhd-conda-h100/miniconda3/envs/vllm/bin/python"
SCRIPT="/data/yuyan/survey_exp/run_h100_planB_gsm8k.py"
GSM="/data/yuyan/survey_exp/gsm8k_test_full.json"
SHARD_DIR="/data/yuyan/survey_exp/shards"
OUT_JSON="/data/yuyan/survey_exp/h100_planB_gsm8k.json"
LOG_DIR="/data/yuyan/survey_exp/logs"

mkdir -p "$SHARD_DIR" "$LOG_DIR"

TIDAL_RESTORED=0
restore_tidal() {
  local rc=$?
  if [ "$TIDAL_RESTORED" -eq 1 ]; then
    return
  fi
  TIDAL_RESTORED=1
  echo ""
  echo "=== [TIDAL GUARD] Cleaning workers and restoring 3-GPU tidal load (exit_code=$rc) ==="
  pkill -P $$ 2>/dev/null || true
  sleep 1
  for gpu in 0 1 2; do
    TIDAL_GPU_INDEX="$gpu" bash /data/mhd-three-model-service/tidal-load/start.sh >/dev/null 2>&1 || true
    if ! tmux has-session -t "=qwen_tidal_$gpu" 2>/dev/null; then
      tmux new-session -d -s "qwen_tidal_$gpu" \
        "exec env TIDAL_GPU_INDEX=$gpu TIDAL_IDLE_RESUME=600 TIDAL_POLL_INTERVAL=1 TIDAL_METRICS_URL=http://127.0.0.1:8000/metrics TIDAL_LOAD_DIR=/data/mhd-three-model-service/tidal-load TIDAL_TMUX_SESSION=qwen_idle_$gpu python3 -u /data/mhd-three-model-service/tidal_controller.py >> /data/mhd-three-model-service/tidal$gpu.log 2>&1" || true
    fi
  done
  sleep 5
  echo "=== [TIDAL GUARD] Post-restore nvidia-smi ==="
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,power.draw --format=csv,noheader || true
}
trap restore_tidal EXIT INT TERM

run_3gpu_wave() {
  local tag="$1"
  shift
  if [ -s "$SHARD_DIR/${tag}_shard0.json" ] && [ -s "$SHARD_DIR/${tag}_shard1.json" ] && [ -s "$SHARD_DIR/${tag}_shard2.json" ]; then
    echo ">>> [SKIP COMPLETED] $tag (all 3 shards already exist)"
    return 0
  fi
  echo ""
  echo ">>> [LAUNCH 3xH100] $tag ($(date '+%H:%M:%S'))"
  local pids=()
  for gpu in 0 1 2; do
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u "$SCRIPT" "$@" \
      --shard-idx "$gpu" --num-shards 3 \
      --out "$SHARD_DIR/${tag}_shard${gpu}.json" \
      > "$LOG_DIR/${tag}_shard${gpu}.log" 2>&1 &
    pids+=($!)
  done

  # Sample GPU utilization once after model warm-up
  (
    sleep 25
    echo "  [GPU Telemetry @ $tag]:"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv,noheader 2>/dev/null | sed 's/^/    /'
  ) &
  local mon_pid=$!

  local fail=0
  for idx in 0 1 2; do
    if ! wait "${pids[$idx]}"; then
      echo "!!! [ERROR] $tag shard $idx failed! Tail of log:"
      tail -n 30 "$LOG_DIR/${tag}_shard${idx}.log" || true
      fail=1
    fi
  done
  kill "$mon_pid" 2>/dev/null || true
  wait "$mon_pid" 2>/dev/null || true

  if [ "$fail" -ne 0 ]; then
    echo "!!! Aborting due to failure in $tag"
    exit 1
  fi
  echo "<<< [DONE 3xH100] $tag ($(date '+%H:%M:%S'))"
}

echo "=== [STOP TIDAL] Releasing 3xH100 for Plan B mode=$MODE ==="
bash /data/mhd-three-model-service/stop_idle.sh
sleep 2
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

if [ "$MODE" = "phaseA" ] || [ "$MODE" = "all" ]; then
  # Wave 2: Qwen3.5-4B cross-compiled patch on FULL GSM8K (N=1,319)
  run_3gpu_wave "wave2_4b_gsm_full" \
    --task wave2_4b_gsm_full --gsm-path "$GSM" --total-n 1319 --batch-size 64

  # Wave 3a: Multi-scale 200-sigma fault repair on GSM8K (N=500) for 1.5B, 7B, 8B
  run_3gpu_wave "wave3_fault_1.5B" \
    --task wave3_fault --model-key 1.5B --gsm-path "$GSM" --total-n 500 --batch-size 64

  run_3gpu_wave "wave3_fault_7B" \
    --task wave3_fault --model-key 7B --gsm-path "$GSM" --total-n 500 --batch-size 64

  run_3gpu_wave "wave3_fault_8B" \
    --task wave3_fault --model-key 8B --gsm-path "$GSM" --total-n 500 --batch-size 64

  # Wave 3 Bonus: Distributed 4-layer 200-sigma stress test on Qwen3-8B (N=500)
  run_3gpu_wave "wave3_4layer_8b" \
    --task wave3_4layer_8b --gsm-path "$GSM" --total-n 500 --batch-size 64
fi

if [ "$MODE" = "phaseB" ] || [ "$MODE" = "all" ]; then
  # Wave 1: Qwen3.5-27B committed self-edited patch on GSM8K (N=500)
  run_3gpu_wave "wave1_27b_gsm500" \
    --task wave1_27b_gsm500 --gsm-path "$GSM" --total-n 500 --batch-size 16

  # Wave 3b: Qwen3.5-27B 200-sigma fault repair on GSM8K (N=500)
  run_3gpu_wave "wave3_fault_27B" \
    --task wave3_fault --model-key 27B --gsm-path "$GSM" --total-n 500 --batch-size 16
fi

echo ""
echo "=== [MERGE] Merging available shards -> $OUT_JSON ==="
"$PY" -u "$SCRIPT" --task merge --shard-dir "$SHARD_DIR" --out "$OUT_JSON"
echo "=== [COMPLETE] Plan B mode=$MODE finished cleanly ==="
