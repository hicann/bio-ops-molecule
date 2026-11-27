# flash_attention Tests

This directory holds the test cases of the FlashAttention operator project, covering precision verification of the FlashAttentionScore forward operator and the FlashAttentionScoreGrad backward operator (dPse implementation).
The cases are ported from [Ascend-SACT/FAG-dpse-ops-test](https://gitcode.com/Ascend-SACT/FAG-dpse-ops-test), with license headers aligned to this repository.

## Directory Layout

Suites are organized by calling path (aclnn direct call / torch_npu framework integration), which is reflected in the suite names:

```
tests/
└── st/                     # ST: on-device system tests (NPU + installed operator package required)
    ├── bf16_Test_aclnn/    # aclnn direct-call path, bf16 forward+backward+dPse precision
    ├── f16_Test_aclnn/     # aclnn direct-call path, f16
    ├── f32_Test_aclnn/     # aclnn direct-call path, f32
    ├── bf16_op_call_pytorch/   # torch_npu integration path, bf16 (torch_npu required, see A3 ops package notes in project README sections 2/5)
    └── f32_op_call_pytorch/    # torch_npu integration path, f32
```

## Prerequisites

1. CANN 9.0.0 installed per project README section 2, and the operator package built and installed per section 4 (the `.run` produced by `build.sh --pkg`).
2. Configure environment variables:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
```

3. Test environment (Python 3.10 / 3.11): the aclnn direct-call path only needs the CPU build of `torch` plus `numpy` (for data generation);
   the torch_npu integration path installs the full set via `pip3 install -r tests/requirements.txt` (includes `torch==2.6.0`,
   `torch-npu==2.6.0`, and tbe compiler dependencies such as decorator/sympy/scipy).
   On 910C (A3) environments the A3 ops package is also required (see project README section 2).

## Running

```bash
# aclnn direct call (pick one, real NPU required)
cd tests/st/bf16_Test_aclnn && bash run.sh
cd tests/st/f16_Test_aclnn  && bash run.sh
cd tests/st/f32_Test_aclnn  && bash run.sh

# torch_npu integration path
cd tests/st/bf16_op_call_pytorch && bash run_bf16.sh               # default shapes
cd tests/st/bf16_op_call_pytorch && bash run_bf16.sh 4 1024 1024  # specify S1=S2=1024
cd tests/st/f32_op_call_pytorch  && bash run_f32.sh
```

Each suite runs as follows: `gen_data.py` generates inputs and golden results → cmake builds the aclnn direct-call executable → run on device → `verify_result.py` compares against golden outputs item by item (dq/dk/dv/dpse); on full success it prints `you have passed the Precision!`.
