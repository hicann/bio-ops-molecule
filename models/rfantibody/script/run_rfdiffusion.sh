#!/usr/bin/env bash
set -euo pipefail

# 完整调用命令(性能记录用;须在参数解析前捕获)
INVOKED_CMD="$(printf ' %q' "$0" "$@")"
INVOKED_CMD="${INVOKED_CMD# }"

usage() {
  cat <<'EOF'
Usage:
  run_rfdiffusion.sh --run-dir RUN_DIR [options]

Step 1/5: RFdiffusion antibody design, sharded across NPUs.
Output: RUN_DIR/01_rfdiffusion/output_*.pdb (+ *.trb)

Options:
  --run-dir DIR              Pipeline run directory. Required.
  --num-designs N            Total designs to generate. Default: 600
  --app-dir DIR              MindSPONGE applications directory. Default: see pipeline_config.sh
  --python PYTHON            Python executable. Default: see pipeline_config.sh
  --npus LIST                Ascend NPU list, comma or a-b range (e.g. 1-6,7). Default: pipeline_config.sh (0,1)
  --workers-per-npu N        RFdiffusion workers per NPU. Default: 2
  --target-pdb PDB           Target PDB. Default: RF_DIFFUSION_DIR/rf_antibody/6DZM_A_renumbered.pdb
  --framework-pdb PDB        Antibody framework PDB.
                             Default: RF_DIFFUSION_DIR/examples/antibody_pdbs/hu-4D5-8_Fv.pdb (from the RFantibody example download step)
  --ckpt PATH                RFdiffusion checkpoint. Default: RF_DIFFUSION_DIR/models/RFdiffusion_Ab.ckpt
  --hotspots LIST            Default: [A13,A14,A15,A16,A17,A18,A19,A20]
  --design-loops LIST        Default: [H1:8,H2:6,H3:16]
  --final-step N             inference.final_step. Default: 160
  --diffuser-t N             diffuser.T. Default: 200
  --force                    Remove existing step output before running.
  -h, --help                 Show this help.
EOF
}

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 部署路径统一配置(见同目录 pipeline_config.sh;环境变量可覆盖,CLI 参数优先级最高)
# 部署配置为必需——脚本不再内联默认值, 单拷脚本需携带本文件
# shellcheck disable=SC1091
if [[ ! -f "$SELF_DIR/pipeline_config.sh" ]]; then
  echo "error: 缺少部署配置: $SELF_DIR/pipeline_config.sh" >&2
  exit 2
fi
source "$SELF_DIR/pipeline_config.sh"

RUN_DIR=""
NUM_DESIGNS=600
WORKERS_PER_NPU=2
TARGET_PDB=""
FRAMEWORK_PDB=""
RF_CKPT=""
HOTSPOTS="[A13,A14,A15,A16,A17,A18,A19,A20]"
DESIGN_LOOPS="[H1:8,H2:6,H3:16]"
FINAL_STEP=160
DIFFUSER_T=200
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --num-designs) NUM_DESIGNS="$2"; shift 2 ;;
    --app-dir) MINDSPONGE_APP_DIR="$2"; shift 2 ;;
    --python) PIPELINE_PYTHON_BIN="$2"; shift 2 ;;
    --npus) NPUS="$2"; shift 2 ;;
    --workers-per-npu) WORKERS_PER_NPU="$2"; shift 2 ;;
    --target-pdb) TARGET_PDB="$2"; shift 2 ;;
    --framework-pdb) FRAMEWORK_PDB="$2"; shift 2 ;;
    --ckpt) RF_CKPT="$2"; shift 2 ;;
    --hotspots) HOTSPOTS="$2"; shift 2 ;;
    --design-loops) DESIGN_LOOPS="$2"; shift 2 ;;
    --final-step) FINAL_STEP="$2"; shift 2 ;;
    --diffuser-t) DIFFUSER_T="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$RUN_DIR" ]]; then
  echo "error: --run-dir is required" >&2
  usage >&2
  exit 2
fi
if ! [[ "$NUM_DESIGNS" =~ ^[0-9]+$ ]] || [[ "$NUM_DESIGNS" -lt 1 ]]; then
  echo "error: --num-designs must be a positive integer" >&2
  exit 2
fi

RUN_DIR="${RUN_DIR%/}"
RF_DIFFUSION_DIR="$MINDSPONGE_APP_DIR/rf_diffusion"
RF_OUT="$RUN_DIR/01_rfdiffusion"
LOG_DIR="$RUN_DIR/logs"
METRICS_CSV="$RUN_DIR/performance_metrics.csv"

# 公共函数库(日志/计时 + NPU 区间展开等通用工具)
# shellcheck disable=SC1091
if [[ -f "$SELF_DIR/pipeline_utils.sh" ]]; then
  source "$SELF_DIR/pipeline_utils.sh"
fi
# shellcheck disable=SC1091

# NPU 列表归一化: 支持 "1-6,7" 区间写法 -> "1,2,3,4,5,6,7"
NPUS="$(expand_npu_list "$NPUS")" || exit 2

mkdir -p "$LOG_DIR"
init_metrics

TARGET_PDB="${TARGET_PDB:-$RF_DIFFUSION_DIR/rf_antibody/6DZM_A_renumbered.pdb}"
FRAMEWORK_PDB="${FRAMEWORK_PDB:-$RF_DIFFUSION_DIR/examples/antibody_pdbs/hu-4D5-8_Fv.pdb}"
RF_CKPT="${RF_CKPT:-models/RFdiffusion_Ab.ckpt}"

# RFdiffusion 多卡分片执行(设计任务均分给 NPUS x WORKERS_PER_NPU 个 worker)
run_rfdiffusion() {
  local out_dir="$1"
  local total_designs="$2"
  local shard_root="${out_dir}_shards"
  local ascend_device_env="${ASCEND_DEVICE_ENV:-ASCEND_RT_VISIBLE_DEVICES}"
  local rfdiffusion_script="run_inference.py"

  IFS=',' read -r -a npu_array <<< "$NPUS"
  if [[ "${#npu_array[@]}" -lt 1 ]]; then
    echo "error: NPUS is empty" >&2
    exit 2
  fi
  if ! [[ "$WORKERS_PER_NPU" =~ ^[0-9]+$ ]] || [[ "$WORKERS_PER_NPU" -lt 1 ]]; then
    echo "error: WORKERS_PER_NPU must be a positive integer" >&2
    exit 2
  fi

  mkdir -p "$out_dir/logs" "$shard_root"

  export PYTHONPATH="$MINDSPONGE_APP_DIR/../..:$RF_DIFFUSION_DIR/env:${PYTHONPATH:-}"

  local total_workers=$((${#npu_array[@]} * WORKERS_PER_NPU))
  if [[ "$total_workers" -gt "$total_designs" ]]; then
    total_workers="$total_designs"
  fi

  echo "RFdiffusion parallel settings"
  echo "  RF_DIFFUSION_DIR : $RF_DIFFUSION_DIR"
  echo "  OUT_DIR          : $out_dir"
  echo "  TOTAL_DESIGNS    : $total_designs"
  echo "  NPUS             : $NPUS"
  echo "  WORKERS_PER_NPU  : $WORKERS_PER_NPU"
  echo "  TOTAL_WORKERS    : $total_workers"
  echo "  PIPELINE_PYTHON_BIN       : $PIPELINE_PYTHON_BIN"
  echo "  SHARD_ROOT       : $shard_root"
  echo "  TARGET_PDB       : $TARGET_PDB"
  echo "  FRAMEWORK_PDB    : $FRAMEWORK_PDB"
  echo "  RF_CKPT          : $RF_CKPT"
  echo "  HOTSPOTS         : $HOTSPOTS"
  echo "  DESIGN_LOOPS     : $DESIGN_LOOPS"
  echo "  FINAL_STEP       : $FINAL_STEP"
  echo "  DIFFUSER_T       : $DIFFUSER_T"

  cd "$RF_DIFFUSION_DIR"

  local pids=()
  local worker=0
  local remaining="$total_designs"
  local npu slot workers_left shard_count shard_dir shard_prefix log_path

  for npu in "${npu_array[@]}"; do
    for slot in $(seq 1 "$WORKERS_PER_NPU"); do
      if [[ "$worker" -ge "$total_workers" ]]; then
        break 2
      fi
      workers_left=$((total_workers - worker))
      shard_count=$(((remaining + workers_left - 1) / workers_left))
      shard_dir="$shard_root/shard_$(printf "%03d" "$worker")"
      shard_prefix="$shard_dir/output"
      log_path="$out_dir/logs/rfdiffusion_shard_$(printf "%03d" "$worker")_npu${npu}.log"
      mkdir -p "$shard_dir"

      echo "[launch] worker=$worker npu=$npu designs=$shard_count log=$log_path"
      (
        export "$ascend_device_env=$npu"
        if [[ "$ascend_device_env" == "DEVICE_ID" ]]; then
          export DEVICE_ID="$npu"
        else
          export DEVICE_ID="0"
        fi
        "$PIPELINE_PYTHON_BIN" "$rfdiffusion_script" \
          --config-name antibody \
          "inference.output_prefix=$shard_prefix" \
          "inference.num_designs=$shard_count" \
          "inference.ckpt_override_path=$RF_CKPT" \
          "antibody.target_pdb=$TARGET_PDB" \
          "antibody.framework_pdb=$FRAMEWORK_PDB" \
          "ppi.hotspot_res=$HOTSPOTS" \
          "antibody.design_loops=$DESIGN_LOOPS" \
          "inference.final_step=$FINAL_STEP" \
          "diffuser.T=$DIFFUSER_T"
      ) >"$log_path" 2>&1 &
      pids+=("$!")

      worker=$((worker + 1))
      remaining=$((remaining - shard_count))
    done
  done

  local fail=0
  local pid
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done
  if [[ "$fail" -ne 0 ]]; then
    echo "error: one or more RFdiffusion shards failed; inspect $out_dir/logs" >&2
    exit 1
  fi

  local idx=0
  local pdb base trb new_base
  while IFS= read -r -d '' pdb; do
    base="${pdb%.pdb}"
    trb="${base}.trb"
    new_base="$out_dir/output_$(printf "%06d" "$idx")"
    cp "$pdb" "${new_base}.pdb"
    if [[ -f "$trb" ]]; then
      cp "$trb" "${new_base}.trb"
    fi
    idx=$((idx + 1))
  done < <(find "$shard_root" -mindepth 2 -maxdepth 2 -type f -name "output_*.pdb" -print0 | sort -z)

  if [[ "$idx" -ne "$total_designs" ]]; then
    echo "error: collected $idx PDB files, expected $total_designs" >&2
    exit 1
  fi
  echo "Collected $idx RFdiffusion designs into $out_dir"
}

echo "Step 1/5: RFdiffusion"
echo "  RUN_DIR        : $RUN_DIR"
echo "  NUM_DESIGNS    : $NUM_DESIGNS"
echo "  NPUS           : $NPUS"
echo "  WORKERS_PER_NPU: $WORKERS_PER_NPU"

rf_count=$(count_top_files "$RF_OUT" "output_*.pdb")
stage_ts=$(date +%s)
if [[ "$rf_count" -eq "$NUM_DESIGNS" ]]; then
  echo "[skip] RFdiffusion already has $rf_count top-level PDB files"
  record_stage rfdiffusion "$stage_ts" "$stage_ts" skipped
else
  if [[ "$rf_count" -ne 0 && "$FORCE" != "1" ]]; then
    echo "error: RFdiffusion output has $rf_count PDB files, expected $NUM_DESIGNS." >&2
    echo "       Use a fresh --run-dir, or rerun with --force." >&2
    exit 1
  fi
  reset_dir "$RF_OUT"
  mkdir -p "$RF_OUT"
  source_cann_env
  run_rfdiffusion "$RF_OUT" "$NUM_DESIGNS"

  rf_count=$(count_top_files "$RF_OUT" "output_*.pdb")
  require_count "RFdiffusion top-level PDB" "$rf_count" "$NUM_DESIGNS"
  record_stage rfdiffusion "$stage_ts" "$(date +%s)" done
fi

echo "Step 1/5 done. Output: $RF_OUT"
