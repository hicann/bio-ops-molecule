# FlashAttention 独立工程（CANN 9.0.0）

本工程是从 [ops-transformer](https://gitcode.com/cann/ops-transformer.git) 仓库 CANN 9.0.0 配套代码（commit `8e9babb1d9450e7f7240fc26b7769ca541c2acdd`）剥离出的 **FlashAttention 最小化算子工程**，并应用 dPse 梯度实现补丁，仅包含：

- **FlashAttentionScore**（前向算子）：`attention/flash_attention_score/`
- **FlashAttentionScoreGrad**（反向算子，含 dPse 梯度计算）：`attention/flash_attention_score_grad/`
- 两者共同依赖的公共代码：`attention/common/`、`gmm/common/cgmct/`（AscendC 公共模板）、`common/`、`cmake/`、`scripts/`

提供基于 CANN 9.0.0 的 FAG 自定义算子构建、安装与精度验证方法，已在昇腾 910B 与 910C（A3）服务器完成全链路实测。

## 1. 环境要求

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 910B / 910C（A3）服务器 |
| CANN | 9.0.0（开源组合包） |
| 驱动 | 与 CANN 9.0.0 配套（实测 npu-smi 25.2.1 可正常构建与运行） |
| OS | Ubuntu 22.04 / openEuler 24.03（aarch64），容器或宿主机均可 |

确认设备与 SoC 识别：

```bash
npu-smi info                                       # 确认 NPU 在位、驱动版本
ls /dev/davinci*                                   # 确认设备文件存在
source /usr/local/Ascend/cann-9.0.0/set_env.sh
python3 -c "import acl;print(acl.get_soc_name())"  # 910B 上输出 Ascend910B2；910C 上输出 Ascend910_9362
```

> 说明：容器方式运行时，需按宿主机实际 NPU 挂载 `/dev/davinci*`、`davinci_manager`、`devmm_svm`、`hisi_hdc` 等设备文件，并挂载宿主机驱动目录（如 `/usr/local/Ascend/driver`、`/usr/local/sbin/npu-smi`）；容器内不可安装驱动组件。若环境 CANN 版本低于 9.0.0，按第 2 节安装组合包；已具备 9.0.0 的环境直接跳到第 3 节。

## 2. 安装 CANN 9.0.0（环境已具备可跳过）

下载 CANN 9.0.0 组合包：

```
https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/CANN/CANN%209.0.0/Ascend-cann_9.0.0_linux-aarch64.run
```

安装（容器内以 root 运行，无需 sudo）：

```bash
# 仅安装 toolkit 组件。
# 注意：容器内 /usr/local/Ascend/driver 为宿主机驱动的挂载点，
# 不能在容器内安装驱动组件（会写穿到宿主机），驱动由宿主机提供。
chmod +x Ascend-cann_9.0.0_linux-aarch64.run
./Ascend-cann_9.0.0_linux-aarch64.run --install --whitelist=toolkit --quiet
```

**仅 910C（A3）服务器**还需安装 A3 ops 包（提供 910C 内置算子与运行时算子库。**构建本身不依赖此包**——编译支持由组合包 toolkit 自带（含 910_93 系编译数据），仅构建出包可不装；但运行 aclnn 直调用例与 PyTorch（torch_npu）路径前需安装：PyTorch 框架执行时会调用内置算子（如 EqualAiCore），而组合包 opbase 内置算子库仅覆盖 310P / 910 / 910B 系列——`opp/built-in/data/op/` 下无 910C 目录，910C 的内置算子与运行时算子库只能由该包补齐；910B 在覆盖列表内，实测无需安装，见第 5 节说明。910C + 组合包流程已实测装包后全通过）：

```
https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.0.0/Ascend-cann-A3-ops_9.0.0_linux-aarch64.run
```

```bash
chmod +x Ascend-cann-A3-ops_9.0.0_linux-aarch64.run
./Ascend-cann-A3-ops_9.0.0_linux-aarch64.run --install --quiet
```

安装完成后验证环境：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
python3 -c "import acl;print(acl.get_soc_name())"  # 910B 上输出 Ascend910B2；910C 上输出 Ascend910_9362
```

> 说明：CANN 9.0.0 的 opbase 以标准包（`cann-opbase`）形式随组合包 toolkit 安装，无需再源码编译 opbase、无需设置 `ASCEND_OPS_BASE_PATH`（与 8.3.RC1 流程不同）。

## 3. 安装构建依赖

```bash
# patch：构建第三方依赖（abseil 等）的 patch 步骤需要；gawk：build.sh 依赖
# Ubuntu:
apt install -y patch gawk
# openEuler:
dnf install -y patch gawk

# python 依赖（也可使用国内镜像，如 -i https://repo.huaweicloud.com/repository/pypi/simple）
pip3 install -r requirements.txt
```

## 4. 自定义算子构建（dpse 实现版本）

编译本工程中的 flash_attention_score（前向）与 flash_attention_score_grad（反向，dPse 实现版本）算子，并安装，安装后所在目录：`/usr/local/Ascend/cann-9.0.0/opp/vendors/`。

### 4.1 在本工程根目录下执行构建

```bash
bash build.sh --pkg --soc=${soc_version} [--vendor_name=${vendor_name}] [--ops=${op_list}]
```

昇腾910C（A3）服务器上构建命令（同时编译前向与反向算子）：

```bash
bash build.sh --pkg --soc=ascend910_93 --ops=flash_attention_score,flash_attention_score_grad
```

也可单独编译前向或反向算子：

```bash
bash build.sh --pkg --soc=ascend910_93 --ops=flash_attention_score
bash build.sh --pkg --soc=ascend910_93 --ops=flash_attention_score_grad
```

昇腾910B 服务器上构建命令：

```bash
bash build.sh --pkg --soc=ascend910b --ops=flash_attention_score,flash_attention_score_grad
```

**注意**：构建目标 soc 必须与实际 NPU 硬件一致，否则安装后运行会报 errno 561108 (Parse dynamic kernel config fail) —— runtime 会去 opp/vendors/<vendor>/op_impl/ai_core/tbe/kernel/config/ascend910_93/ 找 kernel 配置，而 910b 目标的包中只有 ascend910b 目录。

### 4.2 安装构建出的 run 包

```bash
cd build_out
./cann-ops-transformer-custom_linux-aarch64.run
```

### 4.3 安装后配置环境变量

安装成功后会给出环境变量设置命令，按提示执行即可，例如：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
```

## 5. 测试

测试用例位于本工程 `tests/` 目录（整理自 [Ascend-SACT/FAG-dpse-ops-test](https://gitcode.com/Ascend-SACT/FAG-dpse-ops-test)），覆盖 FlashAttentionScore 前向、FlashAttentionScoreGrad 反向及 dPse 梯度计算用例，结构与跑法详见 [tests/README.md](tests/README.md)。

运行测试前需配置环境变量：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
pip3 install torch numpy   # gen_data.py 生成测试数据需要（CPU 版即可）；torch_npu 路径用 tests/requirements.txt 全套安装
```

### aclnn 直调用例

```bash
cd tests/st/bf16_Test_aclnn && bash run.sh      # f16_Test_aclnn / f32_Test_aclnn 同理
```

### PyTorch 用例（torch_npu npu_fusion_attention 调用）

```bash
pip3 install torch==2.6.0 torch-npu==2.6.0
cd tests/st/bf16_op_call_pytorch && bash run_bf16.sh               # 默认 shape
cd tests/st/bf16_op_call_pytorch && bash run_bf16.sh 4 1024 1024  # 指定 S1=S2=1024
cd tests/st/f32_op_call_pytorch  && bash run_f32.sh
```

> 说明：PyTorch 路径经 torch_npu 调用，过程中会用到 CANN 内置算子（如 EqualAiCore）。**910B 环境实测无需安装 A3 ops 包**——CANN 9.0.0 组合包自带的内置算子即可同时跑通 aclnn 直调与 PyTorch 两条路径；910C（A3）环境仍需安装 A3 ops 包（见第 2 节）。

### 实测结果

**ascend910b 包，CANN 9.0.0，910B2 硬件（Ubuntu 22.04 aarch64 容器）**

- 环境：CANN 9.0.0 组合包，驱动 npu-smi 25.2.1，未安装 A3 ops 包，torch 2.6.0 + torch-npu 2.6.0；
- aclnn 直调：bf16 / f16 / f32 三组反向+dPse 用例，dq/dk/dv/dPse 四项精度比对全部通过；
- PyTorch：bf16（默认 shape 与 1024×1024）与 f32 用例，前向+反向+dPse 梯度精度比对全部通过。

**ascend910_93 包，CANN 9.0.0，910C 硬件**

- aclnn 直调：bf16 / f16 / f32 三组反向+dPse 用例，dq/dk/dv/dPse 四项精度比对全部通过；
- PyTorch（torch 2.6.0 + torch-npu 2.6.0）：bf16（默认 shape 与 1024×1024）与 f32 用例，前向+反向+dPse 梯度精度比对全部通过。

## 目录结构

```
flash_attention
├── attention                      # attention类算子（本工程仅保留 FlashAttention）
│   ├── common                     # attention 类算子公共依赖（FA 前向/反向共用）
│   ├── flash_attention_score      # FlashAttentionScore 前向算子所有交付件
│   │   ├── CMakeLists.txt         # 算子编译配置文件
│   │   ├── docs                   # 算子说明文档
│   │   ├── examples               # 算子使用示例
│   │   ├── op_api                 # aclnn 算子 API 封装（安装后位于 op_api/lib）
│   │   ├── op_host                # 算子信息库、Tiling、InferShape相关实现目录
│   │   ├── op_kernel              # 算子Kernel目录
│   │   ├── tests                  # 算子测试工程（utest / utest_aclnn）
│   │   └── README.md              # 算子说明文档
│   ├── flash_attention_score_grad # FlashAttentionScoreGrad 反向算子（dPse 实现版本），结构同上
│   └── CMakeLists.txt             # 算子编译配置文件
├── gmm                            # gmm 类公共依赖（common/cgmct AscendC 公共模板，构建系统引用）
├── cmake                          # 项目工程编译目录
├── common                         # 项目公共头文件和公共源码
├── scripts                        # 打包与工具脚本
├── CMakeLists.txt
├── README.md
├── build.sh                       # 项目工程编译脚本
├── install_deps.sh                # 安装依赖包脚本
├── classify_rule.yaml             # 算子分类规则
├── version.info                   # 版本信息
└── requirements.txt               # 本项目需要的第三方依赖包
```
