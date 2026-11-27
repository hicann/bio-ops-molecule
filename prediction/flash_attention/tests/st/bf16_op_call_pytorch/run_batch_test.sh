#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# 批量测试脚本：测试多个S1/S2值
# 用法: ./batch_test.sh [start] [end] [step] [N] [B] [--help|-h]
# 示例: ./batch_test.sh 1 550 50 4 0  (测试S1=S2从1到550，步长50，N=4，B=S)
#        ./batch_test.sh 100 200 10 4 1  (测试S1=S2从100到200，步长10，N=4，B=1)
#        ./batch_test.sh 100 200 10 4  (测试S1=S2从100到200，步长10，N=4，B=1默认)

# 显示帮助信息
show_help() {
    cat << EOF
用法: ./batch_test.sh [start] [end] [step] [N] [B] [--help|-h]

参数说明:
  start          起始S1/S2值 (Start value for S1/S2)
                默认值: 1
                示例: 1, 100

  end            结束S1/S2值 (End value for S1/S2)
                默认值: 550
                示例: 550, 200

  step           步长 (Step size)
                默认值: 50
                示例: 10, 50

  N              头数 (Number of heads)
                默认值: 4
                示例: 4, 8

  B              批次大小 (Batch size)
                默认值: 1
                特殊值: 0 表示 B=S (B等于S1/S2的值)
                示例: 0 (B=S), 1, 2

  --help, -h     显示此帮助信息

使用示例:
  ./batch_test.sh                              # 使用所有默认值
  ./batch_test.sh 1 550 50 4                    # S1/S2从1到550，步长50，N=4，B=1
  ./batch_test.sh 1 550 50 4 0                 # S1/S2从1到550，步长50，N=4，B=S
  ./batch_test.sh 100 200 10 4 1              # S1/S2从100到200，步长10，N=4，B=1
  ./batch_test.sh --help                       # 显示帮助信息

说明:
  - 数据类型: BF16
  - 测试范围: S1=S2，从start到end，步长为step
  - 当B=0时，每个测试用例的B值等于对应的S值
  - 当B>0时，所有测试用例使用相同的B值
  - 结果文件会自动生成，文件名包含时间戳
  - 脚本会在开始时编译一次，后续测试跳过编译以提高效率

结果文件格式:
  batch_test_result_<N>N_<start>-<end>S_<B_DESC>_<timestamp>.txt
  示例: batch_test_result_4N_1-550S_B=S_20250101_120000.txt
EOF
    exit 0
}

# 检查help参数
for arg in "$@"; do
    if [ "$arg" = "--help" ] || [ "$arg" = "-h" ]; then
        show_help
    fi
done

START=${1:-1}      # 起始S1/S2值，默认1
END=${2:-550}      # 结束S1/S2值，默认550
STEP=${3:-50}      # 步长，默认50
FAG_N=${4:-4}      # 头数，默认4
FAG_B=${5:-1}      # 批次大小，默认1。如果设置为0，则B=S（等于S1/S2）

# 生成结果文件名（包含时间戳）
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
if [ "$FAG_B" -eq 0 ]; then
    B_DESC="B=S"
else
    B_DESC="B=${FAG_B}"
fi
RESULT_FILE="batch_test_result_${FAG_N}N_${START}-${END}S_${B_DESC}_${TIMESTAMP}.txt"

# 函数：同时输出到控制台和文件
log_both() {
    echo "$1" | tee -a "$RESULT_FILE"
}

# 初始化结果文件
echo "==========================================" > "$RESULT_FILE"
echo "Batch Test Report (BF16)" >> "$RESULT_FILE"
echo "Generated: $(date '+%Y-%m-%d %H:%M:%S')" >> "$RESULT_FILE"
echo "==========================================" >> "$RESULT_FILE"
echo "" >> "$RESULT_FILE"

log_both "=========================================="
log_both "Batch Test Configuration:"
log_both "  N (heads) = $FAG_N"
log_both "  S1/S2 range: $START to $END (step: $STEP)"
if [ "$FAG_B" -eq 0 ]; then
    log_both "  B (batch) = S (same as S1/S2)"
else
    log_both "  B (batch) = $FAG_B"
fi
log_both "  Data type: BF16"
log_both "=========================================="
log_both "Result file: $RESULT_FILE"
log_both ""



PASSED=0
FAILED=0
FAILED_CASES=()
PASSED_CASES=()

# 记录测试开始时间
TEST_START_TIME=$(date +%s)

for S in $(seq $START $STEP $END); do
    # if FAG_B is 0, B=S, else use B's value
    if [ "$FAG_B" -eq 0 ]; then
        B=$S
    else
        B=$FAG_B
    fi
    log_both ""
    log_both "=========================================="
    log_both "Testing: N=$FAG_N, S1=$S, S2=$S, B=$B"
    log_both "=========================================="

    # execute single test
    TEST_START=$(date +%s)
    bash run_bf16.sh $FAG_N $S $S $B > /tmp/test_output_$$.txt 2>&1
    TEST_EXIT_CODE=$?
    TEST_END=$(date +%s)
    TEST_DURATION=$((TEST_END - TEST_START))

    if [ $TEST_EXIT_CODE -eq 0 ]; then
        log_both "✓ PASSED: N=$FAG_N, S1=$S, S2=$S, B=$B (Duration: ${TEST_DURATION}s)"
        ((PASSED++))
        PASSED_CASES+=("N=$FAG_N, S1=$S, S2=$S, B=$B")
    else
        log_both "✗ FAILED: N=$FAG_N, S1=$S, S2=$S, B=$B (Duration: ${TEST_DURATION}s)"
        ((FAILED++))
        FAILED_CASES+=("N=$FAG_N, S1=$S, S2=$S, B=$B")
        # 将失败测试的输出追加到结果文件
        echo "--- Test Output ---" >> "$RESULT_FILE"
        cat /tmp/test_output_$$.txt >> "$RESULT_FILE"
        echo "--- End of Test Output ---" >> "$RESULT_FILE"
        echo "" >> "$RESULT_FILE"
    fi
    rm -f /tmp/test_output_$$.txt
done

# 记录测试结束时间
TEST_END_TIME=$(date +%s)
TOTAL_DURATION=$((TEST_END_TIME - TEST_START_TIME))

log_both ""
log_both "=========================================="
log_both "Batch Test Summary:"
log_both "  Test completed: $(date '+%Y-%m-%d %H:%M:%S')"
log_both "  Total duration: ${TOTAL_DURATION}s"
log_both "  Total tests: $((PASSED + FAILED))"
log_both "  Passed: $PASSED"
log_both "  Failed: $FAILED"
log_both "  Success rate: $(awk "BEGIN {printf \"%.2f%%\", ($PASSED / ($PASSED + $FAILED)) * 100}")"
log_both "=========================================="
log_both ""

# 记录通过的测试用例
if [ ${#PASSED_CASES[@]} -gt 0 ]; then
    log_both "Passed test cases (${#PASSED_CASES[@]}):"
    for case in "${PASSED_CASES[@]}"; do
        log_both "  ✓ $case"
    done
    log_both ""
fi

# 记录失败的测试用例
if [ $FAILED -gt 0 ]; then
    log_both "Failed test cases (${#FAILED_CASES[@]}):"
    for case in "${FAILED_CASES[@]}"; do
        log_both "  ✗ $case"
    done
    log_both ""
    log_both "=========================================="
    log_both "Test completed with failures. See details above."
    log_both "Result saved to: $RESULT_FILE"
    log_both "=========================================="
    exit 1
else
    log_both "=========================================="
    log_both "All tests passed!"
    log_both "Result saved to: $RESULT_FILE"
    log_both "=========================================="
    exit 0
fi
