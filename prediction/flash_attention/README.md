# ops-transformer_dpse (FlashAttention 独立工程)

本工程是从 [ops-transformer](https://gitcode.com/Ascend-SACT/ops-transformer_dpse.git) 仓库 `fag_dpse` 分支剥离出的 **FlashAttention 最小化算子工程**，仅包含：

- **FlashAttentionScore**（前向算子）：`attention/flash_attention_score/`
- **FlashAttentionScoreGrad**（反向算子，含 dPse 梯度计算）：`attention/flash_attention_score_grad/`
- 两者共同依赖的公共代码：`attention/common/`、`common/`、`cmake/`、`scripts/`

通过容器方式，提供基于 CANN 8.3.RC1 版本的 FAG 自定义算子构建方法。

CANN8.3RC1版本：
```
# 服务器是OpenEuler操作系统
docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.3.rc1-910b-openeuler24.03-py3.11
```

容器中自带CANN包8.3.RC1，假设您的NPU设备安装在/dev/davinci1上，并且您的NPU驱动程序安装在/usr/local/Ascend上

```
# need to change your_cann83 and /home/your_dir
docker run -it --ipc=host --name your_cann83 \
--network=host \
--privileged -u=root \
--device=/dev/davinci0 \
--device=/dev/davinci1 \
--device=/dev/davinci2 \
--device=/dev/davinci3 \
--device=/dev/davinci4 \
--device=/dev/davinci5 \
--device=/dev/davinci6 \
--device=/dev/davinci7 \
--device=/dev/davinci_manager \
--device=/dev/devmm_svm \
--device=/dev/hisi_hdc \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /usr/bin/hccn_tool:/usr/bin/hccn_tool \
-v /home/your_dir:/home/your_dir \
swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.3.rc1-910b-openeuler24.03-py3.11 \
/bin/bash
```

## 在容器内准备环境、构建和测试

进入容器

### 下载、构建与安装ops-base

```
# 1.opbase项目源码下载，以master分支为例
git clone https://gitcode.com/cann/opbase.git
```

**注意**
opbase代码仓的环境安装指导为准。如果最新的opbase代码仓，存在build过程中编译报错的问题。构建CANN8.3.RC1环境下的版本需要把代码仓进行回退。

回退到此提交 c37f8781fc6a54fea77f91f497db445c88c017da 。

```
git reset --hard c37f8781fc6a54fea77f91f497db445c88c017da
```

编译构建和安装

```
# 2.进入项目根目录编译生成run包，默认在根目录build_out目录下，【构建过程需要参考opbase中指导，安装前置软件】
#    opbase包构建不区分NPU版本和代际
bash build.sh
# 3.安装编译包，${install_path}需与toolkit包指定路径一致
# ./cann-opbase_${cann_version}_linux-${arch}.run --full --install-path=${install_path}/ascend-toolkit
# 实际命令，具体参见 build_out 目录下生成的run包名
./cann-opbase_8.5.0.alpha001_linux-aarch64.run --full  --install-path=/usr/local/Ascend/ascend-toolkit


# 4. 设置环境变量，跟进安装成功的末尾命令，例如
export ASCEND_OPS_BASE_PATH=/usr/local/Ascend/ascend-toolkit/8.5.0.alpha001/ops_base
```

本项ops-base目源码编译用到的依赖如下，请注意版本要求（更多信息参加opbase代码仓构建说明）。

- python >= 3.7.0, < 3.10
- gcc >= 7.3.0
- cmake >= 3.16.0
- pigz（可选，安装后可提升打包速度，建议版本 >= 2.4）
- patch >= 2.7（用于给第三方源码打补丁，如protobuf）
- dos2unix

### 自定义算子构建（dpse实现版本）

编译本工程中的 flash_attention_score（前向）与 flash_attention_score_grad（反向，dPse 实现版本）算子，并安装，安装后所在目录：/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/。

#### 1. 在本工程根目录下执行构建

```bash
bash build.sh --pkg --soc=${soc_version} [--vendor_name=${vendor_name}] [--ops=${op_list}]
```

##### 1.1 昇腾910B服务器上构建命令（同时编译前向与反向算子）

```bash
bash build.sh --pkg --soc=ascend910b --ops=flash_attention_score,flash_attention_score_grad
```

##### 1.2 也可单独编译前向算子

```bash
bash build.sh --pkg --soc=ascend910b --ops=flash_attention_score
```

##### 1.3 也可单独编译反向算子

```bash
bash build.sh --pkg --soc=ascend910b --ops=flash_attention_score_grad
```

##### 1.4 昇腾910C服务器上构建命令（需要A3服务器+对应CANN版本的A3容器）

```bash
bash build.sh --pkg --soc=ascend910_93 --ops=flash_attention_score,flash_attention_score_grad
```

**注意**：构建目标 soc 必须与实际 NPU 硬件一致，否则安装后运行会报 errno 561108 (Parse dynamic kernel config fail) —— runtime 会去 opp/vendors/<vendor>/op_impl/ai_core/tbe/kernel/config/ascend910_93/ 找 kernel 配置，而 910b 目标的包中只有 ascend910b 目录。

#### 2. 安装构建出的 run 包

```bash
./cann-ops-transformer-custom_linux-aarch64.run
```

#### 3. 安装后配置环境变量

build_out 目录安装后配置环境变量，安装成功后会给出环境变量设置命令，例如：

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custum/op_api/lib/:${LD_LIBRARY_PATH}
```

## 测试

用ops-test代码仓（[https://gitcode.com/Ascend-SACT/FAG-dpse-ops-test](https://gitcode.com/Ascend-SACT/FAG-dpse-ops-test)）进行测试，覆盖 FlashAttentionScore 前向、FlashAttentionScoreGrad 反向及 dPse 梯度计算用例。

**容器与硬件匹配提示**：
- `*_Test_aclnn` 直调用例只调用 FA 自定义算子，910C 硬件上用 910B 容器（`--soc=ascend910_93` 构建的包）即可运行；
- `*_op_call_pytorch` 用例经 torch_npu 的 `npu_fusion_attention` 调用，过程中会用到 CANN **内置算子**（如 EqualAiCore），而 910B 容器的内置算子库只含 ascend910b 目标，在 910C 硬件上会报 `EZ9999 Parse dynamic kernel config fail`。此时需换用 A3（910C）容器：`swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.3.rc1-a3-openeuler24.03-py3.11`。

实测结果（ascend910_93 包，A3 容器）：
- aclnn 直调：bf16 / f16 / f32 三组反向+dPse 用例，dq/dk/dv/dPse 四项精度比对全部通过；
- PyTorch：bf16（默认 shape 与 1024×1024）与 f32 用例，前向+反向+dPse 梯度精度比对全部通过。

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
