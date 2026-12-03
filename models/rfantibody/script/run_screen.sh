#!/usr/bin/env bash
set -euo pipefail

# 完整调用命令(性能记录用;须在参数解析前捕获)
INVOKED_CMD="$(printf ' %q' "$0" "$@")"
INVOKED_CMD="${INVOKED_CMD# }"

usage() {
  cat <<'EOF'
Usage:
  run_screen.sh --run-dir RUN_DIR [options]

Step 4/4: AF3 confidence screening.
Ranks designs by AlphaFold3 confidence and interface metrics
(ranking_score / ipTM / pTM / PAE), the standard screening approach of
the RFantibody workflow.
Input : RUN_DIR/04_af3_output
Output: RUN_DIR/05_screening/ (af3_screening_report.md + summary CSVs)

Options:
  --run-dir DIR              Pipeline run directory. Required.
  --af3-dir DIR              AF3 output dir. Default: RUN_DIR/04_af3_output
  --num-designs N            Design count (accepted for uniform step interface; unused). Default: 200
  --app-dir DIR              MindSPONGE applications directory. Default: see pipeline_config.sh
  --python PYTHON            Python executable. Default: see pipeline_config.sh
  --hotspots LIST            Screening hotspot residues. Default: T13,T14,T15,T16,T17,T18,T19,T20
  --hotspot-offset N         Offset for hotspot residue numbers. Default: 0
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
AF3_DIR_OUT=""
NUM_DESIGNS=200
HOTSPOTS="T13,T14,T15,T16,T17,T18,T19,T20"
HOTSPOT_OFFSET=0
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --af3-dir) AF3_DIR_OUT="$2"; shift 2 ;;
    --num-designs) NUM_DESIGNS="$2"; shift 2 ;;
    --app-dir) MINDSPONGE_APP_DIR="$2"; shift 2 ;;
    --python) PIPELINE_PYTHON_BIN="$2"; shift 2 ;;
    --hotspots) HOTSPOTS="$2"; shift 2 ;;
    --hotspot-offset) HOTSPOT_OFFSET="$2"; shift 2 ;;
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

RUN_DIR="${RUN_DIR%/}"
AF3_DIR_OUT="${AF3_DIR_OUT:-$RUN_DIR/04_af3_output}"
SCREEN_DIR="$RUN_DIR/05_screening"
LOG_DIR="$RUN_DIR/logs"
METRICS_CSV="$RUN_DIR/performance_metrics.csv"

# shellcheck disable=SC1091
if [[ -f "$SELF_DIR/pipeline_utils.sh" ]]; then
  source "$SELF_DIR/pipeline_utils.sh"
fi

mkdir -p "$LOG_DIR"
init_metrics

echo "Step 4/4: Screening"
echo "  AF3_OUTPUT_DIR : $AF3_DIR_OUT"
echo "  SCREEN_DIR     : $SCREEN_DIR"

stage_ts=$(date +%s)
if [[ -f "$SCREEN_DIR/af3_screening_report.md" && "$FORCE" != "1" ]]; then
  echo "[skip] screening report already exists in $SCREEN_DIR"
  record_stage screening "$stage_ts" "$stage_ts" skipped
else
  reset_dir "$SCREEN_DIR"
  mkdir -p "$SCREEN_DIR"

  SCREEN_AF3_SCRIPT="$(find_helper screen_af3_results.py)"
  SCREEN_AF3_ARGS=(
    --af3-root "$AF3_DIR_OUT"
    --out-dir "$SCREEN_DIR"
    --include-prefix output_
    --top-n 1000
    --hotspots "$HOTSPOTS"
  )
  if "$PIPELINE_PYTHON_BIN" "$SCREEN_AF3_SCRIPT" --help 2>&1 | grep -q -- '--hotspot-offset'; then
    SCREEN_AF3_ARGS+=(--hotspot-offset "$HOTSPOT_OFFSET")
  else
    echo "[info] screen_af3_results.py does not support --hotspot-offset; skipping that option"
  fi
  run_logged screen_af3 "$PIPELINE_PYTHON_BIN" "$SCREEN_AF3_SCRIPT" "${SCREEN_AF3_ARGS[@]}"

  record_stage screening "$stage_ts" "$(date +%s)" done
fi

echo "Step 4/4 done. Output: $SCREEN_DIR"
echo "Reports:"
echo "  $SCREEN_DIR/af3_screening_report.md"
