#!/usr/bin/env bash
set -euo pipefail

# 完整调用命令(性能记录用;须在参数解析前捕获)
INVOKED_CMD="$(printf ' %q' "$0" "$@")"
INVOKED_CMD="${INVOKED_CMD# }"

usage() {
  cat <<'EOF'
Usage:
  run_af3.sh --run-dir RUN_DIR [options]

Step 3/5: convert ProteinMPNN PDBs to AF3 input JSON, then run AlphaFold 3
sharded across NPUs (one process per NPU, JSON files round-robin).
Input : RUN_DIR/02_proteinmpnn/*.pdb
Output: RUN_DIR/03_af3_input_json/*.json, RUN_DIR/04_af3_output/

Options:
  --run-dir DIR              Pipeline run directory. Required.
  --rf-dir DIR               RFdiffusion output dir. Default: RUN_DIR/01_rfdiffusion
  --mpnn-dir DIR             ProteinMPNN output dir. Default: RUN_DIR/02_proteinmpnn
  --num-designs N            Expected design count. Default: 200
  --app-dir DIR              MindSPONGE applications directory. Default: see pipeline_config.sh
  --python PYTHON            Python executable. Default: see pipeline_config.sh
  --npus LIST                Ascend NPU list, comma or a-b range (e.g. 1-6,7). Default: pipeline_config.sh (0,1)
  --af3-db-dir DIR           AF3 database directory. Default: see pipeline_config.sh (alias: --db-dir)
  --af3-model-dir DIR        AF3 checkpoint directory. Default: see pipeline_config.sh (alias: --model-dir)
  --hmmer-home DIR           HMMER home. Default: see pipeline_config.sh
  --force                    Remove existing step output before running.
  -h, --help                 Show this help.
EOF
}

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 部署配置为必需——脚本不再内联默认值, 单拷脚本需携带本文件
# shellcheck disable=SC1091
if [[ ! -f "$SELF_DIR/pipeline_config.sh" ]]; then
  echo "error: 缺少部署配置: $SELF_DIR/pipeline_config.sh" >&2
  exit 2
fi
source "$SELF_DIR/pipeline_config.sh"

RUN_DIR=""
RF_DIR=""
MPNN_DIR=""
NUM_DESIGNS=200
FORCE=0
: "${ASCEND_DEVICE_ENV:=ASCEND_RT_VISIBLE_DEVICES}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --rf-dir) RF_DIR="$2"; shift 2 ;;
    --mpnn-dir) MPNN_DIR="$2"; shift 2 ;;
    --num-designs) NUM_DESIGNS="$2"; shift 2 ;;
    --app-dir) MINDSPONGE_APP_DIR="$2"; shift 2 ;;
    --python) PIPELINE_PYTHON_BIN="$2"; shift 2 ;;
    --npus) NPUS="$2"; shift 2 ;;
    --af3-db-dir) AF3_DB_DIR="$2"; shift 2 ;;
    --db-dir)
      echo "[deprecated] --db-dir is an alias of --af3-db-dir; please use the new name" >&2
      AF3_DB_DIR="$2"; shift 2 ;;
    --af3-model-dir) AF3_MODEL_DIR="$2"; shift 2 ;;
    --model-dir)
      echo "[deprecated] --model-dir is an alias of --af3-model-dir; please use the new name" >&2
      AF3_MODEL_DIR="$2"; shift 2 ;;
    --hmmer-home) HMMER_HOME="$2"; shift 2 ;;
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
RF_DIR="${RF_DIR:-$RUN_DIR/01_rfdiffusion}"
MPNN_DIR="${MPNN_DIR:-$RUN_DIR/02_proteinmpnn}"
AF3_DIR="$MINDSPONGE_APP_DIR/AlphaFold3"
AF3_RUN_SCRIPT="$AF3_DIR/run_alphafold.py"
AF3_INPUT_DIR="$RUN_DIR/03_af3_input_json"
AF3_OUTPUT_DIR="$RUN_DIR/04_af3_output"
LOG_DIR="$RUN_DIR/logs"
METRICS_CSV="$RUN_DIR/performance_metrics.csv"

# shellcheck disable=SC1091
if [[ -f "$SELF_DIR/pipeline_utils.sh" ]]; then
  source "$SELF_DIR/pipeline_utils.sh"
fi
# shellcheck disable=SC1091

# NPU 列表归一化: 支持 "1-6,7" 区间写法 -> "1,2,3,4,5,6,7"
NPUS="$(expand_npu_list "$NPUS")" || exit 2

mkdir -p "$LOG_DIR"
init_metrics

# 统计 AF3 输出中有效 design 的 ranking_scores.csv 数量
# (仅顶层 design 目录;忽略 AF3 时间戳重命名目录与 _duplicate 隔离目录)
count_af3_ranking() {
  local dir="$1"
  if [[ ! -d "$dir" ]]; then
    echo 0
    return
  fi
  find "$dir" -mindepth 2 -maxdepth 2 -type f -name ranking_scores.csv \
    | grep -E '/output_[0-9]+_dldesign_[^/]+/ranking_scores\.csv$' \
    | grep -Ev '/output_[0-9]+_dldesign_[^/]+_[0-9]{8}_[0-9]{6}/' \
    | grep -Ev '/_duplicate' \
    | wc -l
}

# AF3 多卡分片执行:JSON 文件轮询分给 NPUS 中每张卡,每卡一个进程
run_af3_inline() {
  local json_dir="$1"
  local output_dir="$2"

  source_cann_env

  cd "$AF3_DIR"
  if [[ -f "$AF3_DIR/set_path.sh" ]]; then
    # shellcheck disable=SC1090
    source "$AF3_DIR/set_path.sh"
  fi

  AF3_RUN_SCRIPT="$(readlink -f "$AF3_RUN_SCRIPT")"
  export PYTHONPATH="$AF3_DIR:$MINDSPONGE_APP_DIR/../..:${PYTHONPATH:-}"
  export PYTHONNOUSERSITE=1

  for hmmer_bin_dir in "$HMMER_HOME/bin" "$AF3_DIR/hmmer/bin" "/hmmer/bin"; do
    if [[ -d "$hmmer_bin_dir" ]]; then
      export PATH="$hmmer_bin_dir:$PATH"
    fi
  done

  if [[ ! -d "$json_dir" ]]; then
    echo "error: AF3 JSON directory does not exist: $json_dir" >&2
    exit 2
  fi
  if [[ ! -f "$AF3_RUN_SCRIPT" ]]; then
    echo "error: AF3 run script not found: $AF3_RUN_SCRIPT" >&2
    exit 2
  fi
  if [[ ! -x "$PIPELINE_PYTHON_BIN" ]]; then
    echo "error: Python executable not found or not executable: $PIPELINE_PYTHON_BIN" >&2
    exit 2
  fi

  mkdir -p "$output_dir"
  local af3_log_dir="$output_dir/logs"
  mkdir -p "$af3_log_dir"

  mapfile -d '' JSON_FILES < <(find "$json_dir" -maxdepth 1 -type f -name '*.json' -print0 | sort -z)
  if (( ${#JSON_FILES[@]} == 0 )); then
    echo "error: no .json files found in $json_dir" >&2
    exit 1
  fi

  IFS=',' read -r -a NPU_LIST <<< "$NPUS"
  if (( ${#NPU_LIST[@]} == 0 )); then
    echo "error: NPUS is empty" >&2
    exit 2
  fi

  local shard_root
  shard_root="$(mktemp -d "${output_dir%/}/af3_input_shards.XXXXXX")"

  local shard_idx file_idx src dst npu shard_dir shard_count log_path status failures
  for shard_idx in "${!NPU_LIST[@]}"; do
    mkdir -p "$shard_root/shard_${shard_idx}"
  done

  for file_idx in "${!JSON_FILES[@]}"; do
    shard_idx=$((file_idx % ${#NPU_LIST[@]}))
    src="${JSON_FILES[$file_idx]}"
    dst="$shard_root/shard_${shard_idx}/$(basename "$src")"
    ln -s "$(readlink -f "$src")" "$dst" 2>/dev/null || cp "$src" "$dst"
  done

  echo "AF3 inline parallel settings"
  echo "Invocation command   : $INVOKED_CMD"
  echo "JSON files           : ${#JSON_FILES[@]}"
  echo "NPUs                 : $NPUS"
  echo "Device env           : $ASCEND_DEVICE_ENV"
  echo "Python               : $PIPELINE_PYTHON_BIN"
  echo "AF3 script           : $AF3_RUN_SCRIPT"
  echo "Output dir           : $output_dir"
  echo "Log dir              : $af3_log_dir"
  echo "Shard root           : $shard_root"
  echo "PYTHONPATH           : $PYTHONPATH"
  echo "AF3 import check:"
  "$PIPELINE_PYTHON_BIN" - <<'PY'
import importlib.util
import sys
import alphafold3
print("  python:", sys.version.split()[0])
print("  exe:", sys.executable)
print("  alphafold3:", alphafold3.__file__)
print("  alphafold3.cpp:", importlib.util.find_spec("alphafold3.cpp"))
from alphafold3.cpp import cif_dict
print("  cif_dict import ok:", cif_dict)
PY

  failures=0
  pids=()
  for shard_idx in "${!NPU_LIST[@]}"; do
    npu="${NPU_LIST[$shard_idx]}"
    shard_dir="$shard_root/shard_${shard_idx}"
    shard_count=$(find "$shard_dir" -maxdepth 1 -name '*.json' | wc -l)
    if (( shard_count == 0 )); then
      continue
    fi

    log_path="$af3_log_dir/npu_${npu}.log"
    (
      set +e
      {
        echo "[$(date '+%F %T')] start shard $shard_idx ($shard_count json files) on NPU $npu"
        echo "[$(date '+%F %T')] shard import check on NPU $npu"
        env "$ASCEND_DEVICE_ENV=$npu" DEVICE_ID=0 PYTHONPATH="$PYTHONPATH" PYTHONNOUSERSITE=1 "$PIPELINE_PYTHON_BIN" - <<'PY'
import importlib.util
import sys
import alphafold3
print("  python:", sys.version.split()[0])
print("  exe:", sys.executable)
print("  alphafold3:", alphafold3.__file__)
print("  alphafold3.cpp:", importlib.util.find_spec("alphafold3.cpp"))
from alphafold3.cpp import cif_dict
print("  cif_dict import ok:", cif_dict)
PY
      } >"$log_path" 2>&1
      status=$?
      if (( status != 0 )); then
        echo "[$(date '+%F %T')] preflight failed on NPU $npu, status=$status" >>"$log_path"
        exit "$status"
      fi

      env "$ASCEND_DEVICE_ENV=$npu" DEVICE_ID=0 PYTHONPATH="$PYTHONPATH" PYTHONNOUSERSITE=1 "$PIPELINE_PYTHON_BIN" "$AF3_RUN_SCRIPT" \
        --input_dir="$shard_dir" \
        --output_dir="$output_dir" \
        --run_data_pipeline=true \
        --run_inference=true \
        --db_dir="$AF3_DB_DIR" \
        --model_dir="$AF3_MODEL_DIR" \
        --buckets=256 \
        >>"$log_path" 2>&1
      status=$?
      echo "[$(date '+%F %T')] done shard $shard_idx on NPU $npu, status=$status" >>"$log_path"
      exit "$status"
    ) &
    pids+=("$!")
  done

  for pid in "${pids[@]}"; do
    wait "$pid" || failures=$((failures + 1))
  done

  rm -rf "$shard_root"

  if (( failures > 0 )); then
    echo "Finished with $failures failed AF3 shard(s). Check logs in $af3_log_dir" >&2
    exit 1
  fi

  echo "All AF3 shards finished successfully."
}

echo "Step 3/5: AF3 (JSON conversion + inference)"
echo "  MPNN_DIR       : $MPNN_DIR"
echo "  NUM_DESIGNS    : $NUM_DESIGNS"
echo "  NPUS           : $NPUS"
echo "  AF3_DB_DIR     : $AF3_DB_DIR"
echo "  AF3_MODEL_DIR  : $AF3_MODEL_DIR"

# ---- 3a. pdb_to_af3_json ----
json_count=$(count_top_files "$AF3_INPUT_DIR" "*.json")
stage_ts=$(date +%s)
if [[ "$json_count" -eq "$NUM_DESIGNS" ]]; then
  echo "[skip] pdb_to_af3_json already has $json_count JSON files"
  record_stage pdb_to_af3_json "$stage_ts" "$stage_ts" skipped
else
  if [[ "$json_count" -ne 0 && "$FORCE" != "1" ]]; then
    echo "error: AF3 JSON input has $json_count files, expected $NUM_DESIGNS; rerun with --force to rebuild" >&2
    exit 1
  fi
  reset_dir "$AF3_INPUT_DIR"
  mkdir -p "$AF3_INPUT_DIR"
  run_logged pdb_to_af3_json "$PIPELINE_PYTHON_BIN" "$(find_helper pdb_to_af3_json.py)" "$MPNN_DIR" -o "$AF3_INPUT_DIR"
  json_count=$(count_top_files "$AF3_INPUT_DIR" "*.json")
  require_count "AF3 JSON" "$json_count" "$NUM_DESIGNS"
  record_stage pdb_to_af3_json "$stage_ts" "$(date +%s)" done
fi

# ---- 3b. AlphaFold3 inference ----
af3_count=$(count_af3_ranking "$AF3_OUTPUT_DIR")
af3_count=${af3_count// /}
stage_ts=$(date +%s)
if [[ "$af3_count" -eq "$NUM_DESIGNS" ]]; then
  echo "[skip] AF3 already has $af3_count ranking_scores.csv files"
  record_stage alphafold3 "$stage_ts" "$stage_ts" skipped
else
  if [[ "$af3_count" -ne 0 && "$FORCE" != "1" ]]; then
    echo "error: AF3 output has $af3_count ranking files, expected $NUM_DESIGNS; rerun with --force to rebuild" >&2
    exit 1
  fi
  reset_dir "$AF3_OUTPUT_DIR"
  mkdir -p "$AF3_OUTPUT_DIR"
  run_logged af3 run_af3_inline "$AF3_INPUT_DIR" "$AF3_OUTPUT_DIR"
  af3_count=$(count_af3_ranking "$AF3_OUTPUT_DIR")
  af3_count=${af3_count// /}
  require_count "AF3 ranking_scores.csv" "$af3_count" "$NUM_DESIGNS"
  record_stage alphafold3 "$stage_ts" "$(date +%s)" done
fi

echo "Step 3/5 done. Output: $AF3_OUTPUT_DIR"
