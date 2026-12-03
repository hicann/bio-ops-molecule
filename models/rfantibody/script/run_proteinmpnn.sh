#!/usr/bin/env bash
set -euo pipefail

# 完整调用命令(性能记录用;须在参数解析前捕获)
INVOKED_CMD="$(printf ' %q' "$0" "$@")"
INVOKED_CMD="${INVOKED_CMD# }"

usage() {
  cat <<'EOF'
Usage:
  run_proteinmpnn.sh --run-dir RUN_DIR [options]

Step 2/5: ProteinMPNN sequence design on RFdiffusion backbones.
Input : RUN_DIR/01_rfdiffusion/output_*.pdb
Output: RUN_DIR/02_proteinmpnn/*.pdb

Options:
  --run-dir DIR              Pipeline run directory. Required.
  --rf-dir DIR               RFdiffusion output dir. Default: RUN_DIR/01_rfdiffusion
  --num-designs N            Expected design count. Default: 200
  --app-dir DIR              MindSPONGE applications directory. Default: see pipeline_config.sh
  --python PYTHON            Python executable. Default: see pipeline_config.sh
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
NUM_DESIGNS=200
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --rf-dir) RF_DIR="$2"; shift 2 ;;
    --num-designs) NUM_DESIGNS="$2"; shift 2 ;;
    --app-dir) MINDSPONGE_APP_DIR="$2"; shift 2 ;;
    --python) PIPELINE_PYTHON_BIN="$2"; shift 2 ;;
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
PROTEINMPNN_DIR="$MINDSPONGE_APP_DIR/proteinmpnn"
MPNN_OUT="$RUN_DIR/02_proteinmpnn"
LOG_DIR="$RUN_DIR/logs"
METRICS_CSV="$RUN_DIR/performance_metrics.csv"

# shellcheck disable=SC1091
if [[ -f "$SELF_DIR/pipeline_utils.sh" ]]; then
  source "$SELF_DIR/pipeline_utils.sh"
fi

mkdir -p "$LOG_DIR"
init_metrics

echo "Step 2/5: ProteinMPNN"
echo "  RF_DIR         : $RF_DIR"
echo "  NUM_DESIGNS    : $NUM_DESIGNS"
echo "  MPNN_OUT       : $MPNN_OUT"

mpnn_count=$(count_files "$MPNN_OUT" "*.pdb")
stage_ts=$(date +%s)
if [[ "$mpnn_count" -eq "$NUM_DESIGNS" ]]; then
  echo "[skip] proteinmpnn already has $mpnn_count PDB files"
  record_stage proteinmpnn "$stage_ts" "$stage_ts" skipped
else
  if [[ "$mpnn_count" -ne 0 && "$FORCE" != "1" ]]; then
    echo "error: ProteinMPNN output has $mpnn_count PDB files, expected $NUM_DESIGNS; rerun with --force to rebuild" >&2
    exit 1
  fi
  reset_dir "$MPNN_OUT"
  mkdir -p "$MPNN_OUT"
  run_logged proteinmpnn bash -lc "set +u; if [[ -z $ASCEND_TOOLKIT_HOME ]]; then source '$CANN_SET_ENV' 2>/dev/null || true; fi; cd '$PROTEINMPNN_DIR' && '$PIPELINE_PYTHON_BIN' proteinmpnn_interface_design.py -pdbdir '$RF_DIR' -outpdbdir '$MPNN_OUT'"
  mpnn_count=$(count_files "$MPNN_OUT" "*.pdb")
  require_count "ProteinMPNN PDB" "$mpnn_count" "$NUM_DESIGNS"
  record_stage proteinmpnn "$stage_ts" "$(date +%s)" done
fi

echo "Step 2/5 done. Output: $MPNN_OUT"
