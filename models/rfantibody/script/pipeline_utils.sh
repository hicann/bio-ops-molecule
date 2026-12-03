#!/usr/bin/env bash
# ============================================================
# Antibody 流水线公共函数库:日志、性能计时与通用辅助
# 由 run_full_antibody_pipeline.sh 与 run_*.sh(g) source。
#
# 函数在"调用时"读取以下调用方变量(source 顺序不限,调用前赋值即可):
#   LOG_DIR                       run_logged 的步骤日志目录
#   RUN_DIR / METRICS_CSV / REPORT_FILE / INVOKED_CMD   性能记录
#   NUM_DESIGNS / NPUS / WORKERS_PER_NPU(可选)        报告头部信息
#   RUN_DIR / FORCE(可选)                            reset_dir
#   SCRIPTS_DIR / SELF_DIR                            find_helper
#   CANN_SET_ENV                                      source_cann_env
# ============================================================

# 将某步骤的输出重定向到 LOG_DIR/<name>.log
# 成功/失败各回显一行状态到调用方输出流(顶层步骤 -> nohup 日志可直接看到每步结局,
# 不必再翻子日志排查"日志戛然而止"); 失败行打到 stderr, 返回原退出码供 set -e 级联
run_logged() {
  local name="$1"
  shift
  local log="$LOG_DIR/${name}.log"
  local rc=0 t0 t1
  t0=$(date +%s)
  echo "[$(date '+%F %T')] $name"
  echo "  log: $log"
  "$@" >"$log" 2>&1 || rc=$?
  t1=$(date +%s)
  if (( rc != 0 )); then
    echo "[$(date '+%F %T')] FAILED: $name (exit $rc, elapsed $((t1 - t0))s) —— 详情见 $log" >&2
  else
    echo "[$(date '+%F %T')] done  : $name (elapsed $((t1 - t0))s)"
  fi
  return "$rc"
}

# ---- 性能计时 ----
# 初始化 metrics CSV(不存在时写入表头)
init_metrics() {
  mkdir -p "$RUN_DIR"
  if [[ ! -f "$METRICS_CSV" ]]; then
    printf 'stage,start_time,end_time,elapsed_seconds,status\n' > "$METRICS_CSV"
  fi
}

# 追加一行阶段耗时记录:record_stage <stage> <start_ts> <end_ts> [status=done]
record_stage() {
  local stage="$1" start_ts="$2" end_ts="$3" status="${4:-done}"
  local elapsed=$(( end_ts - start_ts ))
  printf '%s,%s,%s,%s,%s\n' \
    "$stage" \
    "$(date -d "@$start_ts" '+%F %T')" \
    "$(date -d "@$end_ts" '+%F %T')" \
    "$elapsed" \
    "$status" >> "$METRICS_CSV"
}

# 生成人读性能报告(RUN_DIR/performance_report.txt)
# 由调用方通过 `trap write_report EXIT` 挂载,成功/失败退出时都会生成
write_report() {
  {
    echo "============================================================"
    echo " Antibody Pipeline Performance Report"
    echo "============================================================"
    echo "Generated   : $(date '+%F %T')"
    echo "Host        : $(hostname)"
    echo "Run dir     : $RUN_DIR"
    echo "Num designs : $NUM_DESIGNS"
    echo "NPUs        : $NPUS"
    if [[ -n "${WORKERS_PER_NPU:-}" ]]; then
      echo "Workers/NPU : $WORKERS_PER_NPU"
    fi
    echo
    echo "[Invocation command]"
    echo "  $INVOKED_CMD"
    echo
    echo "[Per-stage timing]  (detail: $METRICS_CSV)"
    if [[ -f "$METRICS_CSV" ]]; then
      if command -v column >/dev/null 2>&1; then
        column -s',' -t "$METRICS_CSV"
      else
        cat "$METRICS_CSV"
      fi
      local total
      total=$(awk -F',' 'NR>1 && $5=="done" {s+=$4} END {print s+0}' "$METRICS_CSV")
      echo
      echo "Total (sum of completed stages): ${total}s"
    else
      echo "  (no metrics recorded)"
    fi
  } > "$REPORT_FILE" 2>/dev/null || true
}

# ---- 通用辅助(step 脚本共用) ----

# 递归统计目录下匹配文件数
count_files() {
  local dir="$1" pattern="$2"
  if [[ ! -d "$dir" ]]; then
    echo 0
    return
  fi
  find "$dir" -type f -name "$pattern" | wc -l
}

# 仅统计目录顶层匹配文件数
count_top_files() {
  local dir="$1" pattern="$2"
  if [[ ! -d "$dir" ]]; then
    echo 0
    return
  fi
  find "$dir" -maxdepth 1 -type f -name "$pattern" | wc -l
}

# 删除目录(FORCE=1 时才生效;拒绝 RUN_DIR 之外的路径)
reset_dir() {
  local dir="$1"
  case "$dir" in
    "$RUN_DIR"/*) ;;
    *) echo "error: refusing to remove path outside run dir: $dir" >&2; exit 2 ;;
  esac
  if [[ "${FORCE:-0}" == "1" && -e "$dir" ]]; then
    rm -rf "$dir"
  fi
}

# 校验数量一致,不一致时报错退出
require_count() {
  local label="$1" actual="$2" expected="$3"
  if [[ "$actual" -ne "$expected" ]]; then
    echo "error: $label count is $actual, expected $expected" >&2
    exit 1
  fi
}

# 加载 CANN 环境(幂等):
#   1. 同一进程内已 source 过 -> 跳过
#   2. 运行环境已加载 CANN(ASCEND_TOOLKIT_HOME 非空,通常由 /etc/profile 或
#      用户 shell 配置加载,子进程继承) -> 直接复用,避免重复追加 PATH/LD_LIBRARY_PATH
#   3. 以上都不满足时才 source CANN_SET_ENV 兜底(如 cron/干净 shell 场景)
source_cann_env() {
  if [[ -n "${CANN_ENV_SOURCED:-}" ]]; then
    return 0
  fi
  if [[ -n "${ASCEND_TOOLKIT_HOME:-}" ]]; then
    CANN_ENV_SOURCED=1
    return 0
  fi
  if [[ -f "${CANN_SET_ENV:-}" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "$CANN_SET_ENV" >/dev/null 2>&1 || true
    set -u
    CANN_ENV_SOURCED=1
  else
    echo "warning: CANN set_env.sh not found: ${CANN_SET_ENV:-<unset>}" >&2
  fi
}

# 在 SCRIPTS_DIR / SELF_DIR 中查找辅助脚本
helper_candidates() {
  printf '%s\n' "${SCRIPTS_DIR:-}" "${SELF_DIR:-}"
}

find_helper() {
  local name="$1"
  local candidate
  while IFS= read -r candidate; do
    if [[ -n "$candidate" && -f "$candidate/$name" ]]; then
      printf '%s\n' "$candidate/$name"
      return 0
    fi
  done < <(helper_candidates)

  echo "error: cannot find helper script: $name" >&2
  echo "       searched these directories:" >&2
  helper_candidates | sed 's/^/       - /' >&2
  exit 2
}

# ============================================================
# 通用函数(原 pipeline_utils.sh 并入): 与日志无关的公共工具
# ============================================================

# 展开 NPU 列表中的区间: "1-6,7" -> "1,2,3,4,5,6,7"
# 支持纯数字与 a-b 区间混写, 空白段忽略;
# 非法 token(如 6-1、x)或整体为空时报错到 stderr 并返回非零。
expand_npu_list() {
  local out="" tok first last i
  local -a toks=()
  IFS=',' read -r -a toks <<< "$1"
  for tok in "${toks[@]}"; do
    tok="${tok//[[:space:]]/}"
    [[ -z "$tok" ]] && continue
    if [[ "$tok" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      first="${BASH_REMATCH[1]}" last="${BASH_REMATCH[2]}"
      if (( first > last )); then
        echo "expand_npu_list: 区间 $tok 起点大于终点" >&2
        return 1
      fi
      for ((i = first; i <= last; i++)); do
        out+="${out:+,}$i"
      done
    elif [[ "$tok" =~ ^[0-9]+$ ]]; then
      out+="${out:+,}$tok"
    else
      echo "expand_npu_list: 无效 NPU 编号 '$tok' (支持逗号分隔或 a-b 区间)" >&2
      return 1
    fi
  done
  [[ -z "$out" ]] && { echo "expand_npu_list: NPU 列表为空" >&2; return 1; }
  echo "$out"
}
