# Directory Structure

English | [简体中文](../../zh/context/dir_structure.md)

```text
bio-ops-molecule
├── prediction/                  # Prediction operators
│   └── flash_attention/         # Standalone FlashAttention operator project (CANN custom operator)
│       ├── attention/           # Attention-class operators
│       │   ├── common/          # Shared dependencies of attention-class operators (common to FA fwd/bwd)
│       │   ├── flash_attention_score/      # FlashAttentionScore forward operator deliverables
│       │   └── flash_attention_score_grad/ # FlashAttentionScoreGrad backward operator (dPse implementation)
│       ├── gmm/                 # GMM-class shared dependencies (common/cgmct AscendC templates, referenced by the build system)
│       ├── common/              # Common components (stubs, shared headers, tiling_base)
│       ├── cmake/               # Build system
│       ├── scripts/             # Packaging and utility scripts
│       ├── tests/              # Test cases (aclnn direct-call / PyTorch paths, see tests/README.md)
│       ├── build.sh             # Build entry
│       ├── README.md            # Build and test guide (container environment, SoC versions)
│       └── README_EN.md         # English version of the build and test guide
├── simulation/                  # Simulation operators (molecular dynamics and similar scenarios)
├── models/                      # Industry models (models / model adaptation examples)
│   ├── README.md                # Directory guide and conventions for adding models (one snake_case subdirectory per model)
│   └── README_EN.md             # English version of the directory guide
├── docs/                        # Project documentation
│   ├── zh/context/              # Chinese documents
│   └── en/context/              # English documents (file-by-file mirror of zh/)
├── .gitcode/                    # GitCode issue templates and CI pipeline configuration
├── build.sh                     # CI build entry: builds packages for every operator project in the repo (--soc supported)
├── README.md                    # Project overview (version compatibility, source download, build, operator notes, etc.)
├── README_EN.md                 # English version of the project overview
├── LICENSE                      # CANN Open Software License Agreement Version 2.0
├── CONTRIBUTING.md              # Contribution guide
├── SECURITY.md                  # Security statement
├── OAT.xml                      # Open-source review configuration
└── Third_Party_Open_Source_Software_Notice  # Third-party open-source software notice
```

## Directory Notes

- **prediction/**: Prediction operator directory, hosting operator projects for AI inference/training acceleration. Currently contains FlashAttention (forward + backward dPse version).
- **simulation/**: Simulation operator directory, targeting scientific computing scenarios such as molecular dynamics. Operator projects are organized as `simulation/<operator_class>/`; for structure and build, refer to [prediction/flash_attention](../../../prediction/flash_attention/README.md).
- **models/**: Industry model directory, hosting industry models and model adaptation examples. It is orthogonal to the operator directories (`prediction/`, `simulation/`): models are not required to call operators from this repo, and a model that does use them should note the corresponding operator project in its README. Each model lives in one `models/<model>/` (snake_case) subdirectory, organized after the `models/` layout of [cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer); see [models/README.md](../../../models/README.md). This directory is not part of the root `build.sh` operator packaging.
- **docs/**: Project documentation, split by language into `zh/` and `en/` subdirectories with matching file sets.
- **build.sh**: CI build entry script that builds packages for every operator project in the repo. It defaults to `soc=ascend910b` and accepts `--soc=xxx` to specify the target SoC. When adding an operator, update the `OPERATOR_PROJECTS` array accordingly (see the "Build" section of the root README).
