#!/usr/bin/env bash
set -euo pipefail

# 完整调用命令(性能报告用;须在参数解析前捕获)
INVOKED_CMD="$(printf ' %q' "$0" "$@")"
INVOKED_CMD="${INVOKED_CMD# }"

usage() {
  cat <<'EOF'
Usage:
  run_full_antibody_pipeline.sh [options]

Run the antibody design pipeline by chaining the 4 step scripts:
  1. RFdiffusion        (run_rfdiffusion.sh)
  2. ProteinMPNN        (run_proteinmpnn.sh)
  3. AlphaFold3         (run_af3.sh)
  4. AF3 screening      (run_screen.sh, confidence-based; --skip-screening to skip)
Each step can also be run standalone: run_rfdiffusion.sh / run_proteinmpnn.sh / run_af3.sh / run_screen.sh
Step outputs under RUN_DIR support resume: completed steps are skipped automatically.

Options:
  --run-dir DIR              Pipeline run directory.
                             Default: MINDSPONGE_APP_DIR/pipeline_runs/antibody_full_<num-designs>_<timestamp>
  --num-designs N            Total designs to generate. Default: 600
  --app-dir DIR              MindSPONGE applications directory. Default: see pipeline_config.sh
  --python PYTHON            Python executable. Default: see pipeline_config.sh
  --npus LIST                Ascend NPU list, comma or a-b range (e.g. 1-6,7). Default: pipeline_config.sh (0,1)
  --workers-per-npu N        RFdiffusion workers per NPU (step1 only). Default: 2
  --target-pdb PDB           Target PDB (step1).
  --framework-pdb PDB        Antibody framework PDB (step1).
  --ckpt PATH                RFdiffusion checkpoint path (step1).
  --hotspots LIST            RFdiffusion hotspot list. Default: [A13,A14,A15,A16,A17,A18,A19,A20]
  --design-loops LIST        RFdiffusion design loops. Default: [H1:8,H2:6,H3:16]
  --final-step N             RFdiffusion inference.final_step. Default: 160
  --diffuser-t N             RFdiffusion diffuser.T. Default: 200
  --af3-db-dir DIR           AF3 database directory. Default: see pipeline_config.sh (alias: --db-dir)
  --af3-model-dir DIR        AF3 checkpoint directory. Default: see pipeline_config.sh (alias: --model-dir)
  --hmmer-home DIR           HMMER home (step3). Default: see pipeline_config.sh
  --skip-screening           Skip step4 AF3 confidence screening.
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
SKIP_SCREENING=0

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
    --af3-db-dir) AF3_DB_DIR="$2"; shift 2 ;;
    --db-dir)
      echo "[deprecated] --db-dir is an alias of --af3-db-dir; please use the new name" >&2
      AF3_DB_DIR="$2"; shift 2 ;;
    --af3-model-dir) AF3_MODEL_DIR="$2"; shift 2 ;;
    --model-dir)
      echo "[deprecated] --model-dir is an alias of --af3-model-dir; please use the new name" >&2
      AF3_MODEL_DIR="$2"; shift 2 ;;
    --hmmer-home) HMMER_HOME="$2"; shift 2 ;;
    --skip-screening) SKIP_SCREENING=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! [[ "$NUM_DESIGNS" =~ ^[0-9]+$ ]] || [[ "$NUM_DESIGNS" -lt 1 ]]; then
  echo "error: --num-designs must be a positive integer" >&2
  exit 2
fi

RUN_DIR="${RUN_DIR:-$MINDSPONGE_APP_DIR/pipeline_runs/antibody_full_${NUM_DESIGNS}_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR%/}"
LOG_DIR="$RUN_DIR/logs"
METRICS_CSV="$RUN_DIR/performance_metrics.csv"
REPORT_FILE="$RUN_DIR/performance_report.txt"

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
PIPELINE_START_TS=$(date +%s)
# 退出兜底提示: run_logged 会打印每步 done/FAILED, 但若失败发生在 run_logged 之外
# (如脚本自身路径/变量错误), 这行保证顶层日志仍能看到"非正常结束"标记
PIPELINE_COMPLETED=0
on_pipeline_exit() {
  write_report
  if [[ "$PIPELINE_COMPLETED" != "1" ]]; then
    echo "[$(date '+%F %T')] PIPELINE ABORTED —— 找各步日志中最近一条 FAILED 行定位首个出错点" >&2
  fi
}
trap on_pipeline_exit EXIT

echo "Antibody design pipeline (4 steps)"
echo "  RUN_DIR        : $RUN_DIR"
echo "  NUM_DESIGNS    : $NUM_DESIGNS"
echo "  MINDSPONGE_APP_DIR : $MINDSPONGE_APP_DIR"
echo "  PIPELINE_PYTHON_BIN: $PIPELINE_PYTHON_BIN"
echo "  NPUS           : $NPUS"
echo "  WORKERS_PER_NPU: $WORKERS_PER_NPU"
echo "  SKIP_SCREENING : $SKIP_SCREENING"
echo

# 流水线 4 步,按顺序串联(每步对应本目录一个独立脚本,可单独运行):
#   Step 1  run_rfdiffusion.sh   RFdiffusion 抗体骨架设计(多卡分片)
#   Step 2  run_proteinmpnn.sh   ProteinMPNN 序列设计
#   Step 3  run_af3.sh           PDB 转 AF3 输入 JSON + AlphaFold3 多卡推理
#   Step 4  run_screen.sh        AF3 置信度筛选(ranking_score/ipTM/pTM/PAE)
# 各步公共参数(路径均来自 pipeline_config.sh;各步支持断点续跑)
COMMON_ARGS=(--run-dir "$RUN_DIR" --num-designs "$NUM_DESIGNS" --app-dir "$MINDSPONGE_APP_DIR" --python "$PIPELINE_PYTHON_BIN")

# ---- step1: RFdiffusion(支持断点续跑,不加 --force) ----
STEP1_ARGS=("${COMMON_ARGS[@]}" --npus "$NPUS" --workers-per-npu "$WORKERS_PER_NPU")
[[ -n "$TARGET_PDB" ]] && STEP1_ARGS+=(--target-pdb "$TARGET_PDB")
[[ -n "$FRAMEWORK_PDB" ]] && STEP1_ARGS+=(--framework-pdb "$FRAMEWORK_PDB")
[[ -n "$RF_CKPT" ]] && STEP1_ARGS+=(--ckpt "$RF_CKPT")
STEP1_ARGS+=(--hotspots "$HOTSPOTS" --design-loops "$DESIGN_LOOPS" --final-step "$FINAL_STEP" --diffuser-t "$DIFFUSER_T")
echo "[$(date '+%F %T')] Step 1/4: RFdiffusion"
run_logged 1_rfdiffusion bash "$SELF_DIR/run_rfdiffusion.sh" "${STEP1_ARGS[@]}"

# ---- step2: ProteinMPNN ----
echo "[$(date '+%F %T')] Step 2/4: ProteinMPNN"
run_logged 2_proteinmpnn bash "$SELF_DIR/run_proteinmpnn.sh" "${COMMON_ARGS[@]}"

# ---- step3: AlphaFold3(JSON 转换 + 多卡推理) ----
echo "[$(date '+%F %T')] Step 3/4: AlphaFold3"
run_logged 3_af3 bash "$SELF_DIR/run_af3.sh" "${COMMON_ARGS[@]}" \
  --npus "$NPUS" \
  --af3-db-dir "$AF3_DB_DIR" \
  --af3-model-dir "$AF3_MODEL_DIR"

# ---- Step 4: Screening(AF3 置信度筛选) ----
if [[ "$SKIP_SCREENING" == "1" ]]; then
  echo "[$(date '+%F %T')] Step 4/4: Screening skipped (--skip-screening)"
else
  echo "[$(date '+%F %T')] Step 4/4: Screening"
  run_logged 4_screen bash "$SELF_DIR/run_screen.sh" "${COMMON_ARGS[@]}"
fi

end_ts=$(date +%s)
PIPELINE_COMPLETED=1

echo
echo "Done."
echo "Elapsed seconds: $((end_ts - PIPELINE_START_TS))"
echo "Run dir: $RUN_DIR"
echo "Performance report : $REPORT_FILE"
echo "Performance metrics: $METRICS_CSV"
echo "Outputs:"
echo "  $RUN_DIR/01_rfdiffusion"
echo "  $RUN_DIR/02_proteinmpnn"
echo "  $RUN_DIR/03_af3_input_json"
echo "  $RUN_DIR/04_af3_output"
if [[ "$SKIP_SCREENING" != "1" ]]; then
  echo "  $RUN_DIR/05_screening"
fi
