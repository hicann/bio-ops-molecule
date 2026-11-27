# flash_attention 测试

本目录存放 FlashAttention 算子工程的测试用例，覆盖 FlashAttentionScore 前向、FlashAttentionScoreGrad 反向（dPse 实现版本）的精度验证。
用例整理自 [Ascend-SACT/FAG-dpse-ops-test](https://gitcode.com/Ascend-SACT/FAG-dpse-ops-test)，版权头已对齐本仓 License 版本。

## 目录结构

按调用路径组织套件（aclnn 直调 / torch_npu 框架集成），体现在套件名中：

```
tests/
└── st/                     # ST：上板系统测试（需 NPU + 已安装本工程算子包）
    ├── bf16_Test_aclnn/    # aclnn 直调路径，bf16 前向+反向+dPse 精度
    ├── f16_Test_aclnn/     # aclnn 直调路径，f16
    ├── f32_Test_aclnn/     # aclnn 直调路径，f32
    ├── bf16_op_call_pytorch/   # torch_npu 集成路径，bf16（需 torch_npu，见工程 README 第 2/5 节 A3 ops 包说明）
    └── f32_op_call_pytorch/    # torch_npu 集成路径，f32
```

## 前置条件

1. 已按工程 README 第 2 节安装 CANN 9.0.0，并按第 4 节完成算子包构建与安装（`build.sh --pkg` 产出的 `.run`）。
2. 配置环境变量：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
```

3. 测试环境（Python 3.10 / 3.11）：aclnn 直调路径仅需 `torch` CPU 版与 `numpy`（数据生成用）；
   torch_npu 集成路径安装全套 `pip3 install -r tests/requirements.txt`（含 `torch==2.6.0`、
   `torch-npu==2.6.0` 与 tbe 编译器依赖 decorator/sympy/scipy 等）。
   910C（A3）环境另需安装 A3 ops 包（见工程 README 第 2 节）。

## 运行

```bash
# aclnn 直调（三选一，均需真实 NPU）
cd tests/st/bf16_Test_aclnn && bash run.sh
cd tests/st/f16_Test_aclnn  && bash run.sh
cd tests/st/f32_Test_aclnn  && bash run.sh

# torch_npu 集成路径
cd tests/st/bf16_op_call_pytorch && bash run_bf16.sh               # 默认 shape
cd tests/st/bf16_op_call_pytorch && bash run_bf16.sh 4 1024 1024  # 指定 S1=S2=1024
cd tests/st/f32_op_call_pytorch  && bash run_f32.sh
```

每个用例的流程：`gen_data.py` 生成输入与 golden → cmake 编译 aclnn 直调可执行件 → 上板执行 → `verify_result.py` 与 golden 逐项比对（dq/dk/dv/dpse），全部通过输出 `you have passed the Precision!`。
