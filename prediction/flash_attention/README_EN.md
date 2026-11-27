# FlashAttention Standalone Project (CANN 9.0.0)

This project is a **minimal FlashAttention operator project** extracted from the code matched to CANN 9.0.0 (commit `8e9babb1d9450e7f7240fc26b7769ca541c2acdd`) in the [ops-transformer](https://gitcode.com/cann/ops-transformer.git) repository, with the dPse gradient implementation patch applied. It contains only:

- **FlashAttentionScore** (forward operator): `attention/flash_attention_score/`
- **FlashAttentionScoreGrad** (backward operator, including dPse gradient computation): `attention/flash_attention_score_grad/`
- Common code shared by both operators: `attention/common/`, `gmm/common/cgmct/` (AscendC common templates), `common/`, `cmake/`, `scripts/`

This document describes how to build, install, and verify the accuracy of the FAG custom operators based on CANN 9.0.0. End-to-end testing has been completed on Ascend 910B and 910C (A3) servers.

## 1. Environment Requirements

| Item | Requirement |
| --- | --- |
| Hardware | Ascend 910B / 910C (A3) server |
| CANN | 9.0.0 (open-source combined package) |
| Driver | Matched with CANN 9.0.0 (verified with npu-smi 25.2.1: build and run work correctly) |
| OS | Ubuntu 22.04 / openEuler 24.03 (aarch64); either a container or the host machine works |

Verify that the device and SoC are recognized:

```bash
npu-smi info                                       # Confirm the NPU is present and check the driver version
ls /dev/davinci*                                   # Confirm the device files exist
source /usr/local/Ascend/cann-9.0.0/set_env.sh
python3 -c "import acl;print(acl.get_soc_name())"  # Outputs Ascend910B2 on 910B; Ascend910_9362 on 910C
```

> Note: When running in a container, mount the device files of the host's actual NPUs (`/dev/davinci*`, `davinci_manager`, `devmm_svm`, `hisi_hdc`, etc.) and the host driver directories (such as `/usr/local/Ascend/driver` and `/usr/local/sbin/npu-smi`). Driver components must not be installed inside the container. If the CANN version in your environment is lower than 9.0.0, install the combined package as described in Section 2; if CANN 9.0.0 is already available, go directly to Section 3.

## 2. Installing CANN 9.0.0 (skip if already installed)

Download the CANN 9.0.0 combined package:

```
https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/CANN/CANN%209.0.0/Ascend-cann_9.0.0_linux-aarch64.run
```

Install it (run as root inside the container; no sudo required):

```bash
# Install only the toolkit component.
# Note: /usr/local/Ascend/driver inside the container is the mount point of the host driver.
# Driver components must not be installed inside the container (the installation would write through to the host);
# the driver is provided by the host.
chmod +x Ascend-cann_9.0.0_linux-aarch64.run
./Ascend-cann_9.0.0_linux-aarch64.run --install --whitelist=toolkit --quiet
```

**For 910C (A3) servers only**, the A3 ops package must also be installed (it provides the built-in operators and runtime operator library for 910C. **Building itself does not depend on this package** — compilation support is included in the toolkit of the combined package (including 910_93-series compilation data), so a build-only setup can skip it; install this package before running the direct aclnn test cases and the PyTorch (torch_npu) path: the PyTorch framework invokes built-in operators (such as EqualAiCore) at runtime, while the opbase built-in operator library of the combined package only covers the 310P / 910 / 910B series — there is no 910C directory under `opp/built-in/data/op/`, so the 910C built-in operators and runtime operator library can only be provided by this package. 910B is within the coverage list and, based on actual testing, does not require this package — see the note in Section 5. The 910C + combined package workflow has been fully verified after installing this package):

```
https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.0.0/Ascend-cann-A3-ops_9.0.0_linux-aarch64.run
```

```bash
chmod +x Ascend-cann-A3-ops_9.0.0_linux-aarch64.run
./Ascend-cann-A3-ops_9.0.0_linux-aarch64.run --install --quiet
```

After the installation is complete, verify the environment:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
python3 -c "import acl;print(acl.get_soc_name())"  # Outputs Ascend910B2 on 910B; Ascend910_9362 on 910C
```

> Note: In CANN 9.0.0, opbase is installed as a standard package (`cann-opbase`) together with the combined package toolkit. There is no need to build opbase from source or set `ASCEND_OPS_BASE_PATH` (unlike the 8.3.RC1 workflow).

## 3. Installing Build Dependencies

```bash
# patch: required by the patch step for building third-party dependencies (abseil, etc.); gawk: required by build.sh
# Ubuntu:
apt install -y patch gawk
# openEuler:
dnf install -y patch gawk

# Python dependencies (a mirror can also be used, e.g., -i https://repo.huaweicloud.com/repository/pypi/simple)
pip3 install -r requirements.txt
```

## 4. Building the Custom Operators (dPse Implementation)

This section builds and installs the flash_attention_score (forward) and flash_attention_score_grad (backward, dPse implementation) operators from this project. After installation, they are located in `/usr/local/Ascend/cann-9.0.0/opp/vendors/`.

### 4.1 Run the build from the project root

```bash
bash build.sh --pkg --soc=${soc_version} [--vendor_name=${vendor_name}] [--ops=${op_list}]
```

To build on an Ascend 910C (A3) server (building both the forward and backward operators):

```bash
bash build.sh --pkg --soc=ascend910_93 --ops=flash_attention_score,flash_attention_score_grad
```

You can also build only the forward or backward operator:

```bash
bash build.sh --pkg --soc=ascend910_93 --ops=flash_attention_score
bash build.sh --pkg --soc=ascend910_93 --ops=flash_attention_score_grad
```

To build on an Ascend 910B server:

```bash
bash build.sh --pkg --soc=ascend910b --ops=flash_attention_score,flash_attention_score_grad
```

**Note**: The target SoC of the build must match the actual NPU hardware. Otherwise, running the operator after installation fails with errno 561108 (Parse dynamic kernel config fail) — the runtime looks for the kernel configuration under `opp/vendors/<vendor>/op_impl/ai_core/tbe/kernel/config/ascend910_93/`, whereas a package built for the 910b target contains only the `ascend910b` directory.

### 4.2 Install the built run package

```bash
cd build_out
./cann-ops-transformer-custom_linux-aarch64.run
```

### 4.3 Configure environment variables after installation

After a successful installation, the command for setting the environment variables is printed. Run it as prompted, for example:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
```

## 5. Testing

The test cases are located in the `tests/` directory of this project (ported from [Ascend-SACT/FAG-dpse-ops-test](https://gitcode.com/Ascend-SACT/FAG-dpse-ops-test)), covering the FlashAttentionScore forward operator, the FlashAttentionScoreGrad backward operator, and dPse gradient computation test cases. See [tests/README_EN.md](tests/README_EN.md) for the structure and usage.

Configure the environment variables before running the tests:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
pip3 install torch numpy   # required by gen_data.py (CPU builds suffice); for the torch_npu path install the full set via tests/requirements.txt
```

### Direct aclnn call test cases

```bash
cd tests/st/bf16_Test_aclnn && bash run.sh      # Likewise for f16_Test_aclnn / f32_Test_aclnn
```

### PyTorch test cases (torch_npu npu_fusion_attention invocation)

```bash
pip3 install torch==2.6.0 torch-npu==2.6.0
cd tests/st/bf16_op_call_pytorch && bash run_bf16.sh               # Default shapes
cd tests/st/bf16_op_call_pytorch && bash run_bf16.sh 4 1024 1024  # Specify S1=S2=1024
cd tests/st/f32_op_call_pytorch  && bash run_f32.sh
```

> Note: The PyTorch path goes through torch_npu and uses CANN built-in operators (such as EqualAiCore) during execution. **On 910B, actual testing shows that the A3 ops package is not required** — the built-in operators shipped with the CANN 9.0.0 combined package are sufficient for both the direct aclnn call path and the PyTorch path. On 910C (A3), the A3 ops package is still required (see Section 2).

### Verified Results

**ascend910b package, CANN 9.0.0, 910B2 hardware (Ubuntu 22.04 aarch64 container)**

- Environment: CANN 9.0.0 combined package, npu-smi 25.2.1 driver, A3 ops package not installed, torch 2.6.0 + torch-npu 2.6.0.
- Direct aclnn calls: all three backward + dPse test groups (bf16 / f16 / f32) passed the accuracy comparison for all four outputs — dq/dk/dv/dPse.
- PyTorch: the bf16 (default shapes and 1024×1024) and f32 test cases all passed the forward + backward + dPse gradient accuracy comparison.

**ascend910_93 package, CANN 9.0.0, 910C hardware**

- Direct aclnn calls: all three backward + dPse test groups (bf16 / f16 / f32) passed the accuracy comparison for all four outputs — dq/dk/dv/dPse.
- PyTorch (torch 2.6.0 + torch-npu 2.6.0): the bf16 (default shapes and 1024×1024) and f32 test cases all passed the forward + backward + dPse gradient accuracy comparison.

## Directory Structure

```
flash_attention
├── attention                      # Attention operators (only FlashAttention is retained in this project)
│   ├── common                     # Common dependencies of attention operators (shared by FA forward/backward)
│   ├── flash_attention_score      # All deliverables of the FlashAttentionScore forward operator
│   │   ├── CMakeLists.txt         # Operator build configuration file
│   │   ├── docs                   # Operator documentation
│   │   ├── examples               # Operator usage examples
│   │   ├── op_api                 # aclnn operator API wrappers (located under op_api/lib after installation)
│   │   ├── op_host                # Operator information library, Tiling, and InferShape implementations
│   │   ├── op_kernel              # Operator kernel directory
│   │   ├── tests                  # Operator test project (utest / utest_aclnn)
│   │   └── README.md              # Operator documentation
│   ├── flash_attention_score_grad # FlashAttentionScoreGrad backward operator (dPse implementation); same structure as above
│   └── CMakeLists.txt             # Operator build configuration file
├── gmm                            # gmm common dependencies (common/cgmct AscendC common templates, referenced by the build system)
├── cmake                          # Project build files
├── common                         # Project common headers and common source code
├── scripts                        # Packaging and utility scripts
├── CMakeLists.txt
├── README.md
├── build.sh                       # Project build script
├── install_deps.sh                # Dependency installation script
├── classify_rule.yaml             # Operator classification rules
├── version.info                   # Version information
└── requirements.txt               # Third-party dependencies required by this project
```
