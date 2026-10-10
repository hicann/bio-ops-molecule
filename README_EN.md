# bio-ops-molecule

A vertical operator repository of the Ascend ecosystem for the life sciences industry, building an autonomous computing foundation that balances physical laws, biological priors, computational performance, and scientific interpretability.

## Version Compatibility

The CANN versions verified with this repository and the supported hardware platforms are as follows:

| CANN Version | Release Date | Supported Hardware Platforms | Branch |
| --- | --- | --- | --- |
| `9.0.0` | `2026/04/30` | Ascend 910B / 910C (A3) | master |

## Downloading the Source Code

Once the environment is ready, download the repository source code with the following commands:

> Note: If the matching source code already exists in your environment, **you can skip this step**.

```bash
git clone https://gitcode.com/cann/bio-ops-molecule.git
cd bio-ops-molecule
```

## Building

The `build.sh` script in the repository root is the CI build entry point. It iterates over all operator projects in the repository and builds their packages:

```bash
bash build.sh                        # Build all operators for the default soc=ascend910b
bash build.sh --soc=ascend910_93     # Specify the target SoC(s) (A3/910C); multiple values can be comma-separated
```

For environment preparation and detailed build instructions for each operator project, see the README of the corresponding project (currently: [prediction/flash_attention/README_EN.md](prediction/flash_attention/README_EN.md)).

### Adding a New Operator

`build.sh` registers all operator projects in the repository through the `OPERATOR_PROJECTS` array. Each entry uses the format `<project-relative-path>:<comma-separated operator list>`:

```bash
OPERATOR_PROJECTS=(
    "prediction/flash_attention:flash_attention_score,flash_attention_score_grad"
)
```

Update this array accordingly when adding a new operator:

- **Adding an operator to an existing project**: append the operator name (in snake_case, i.e., the operator directory name, matching the value of the `--ops` parameter of the sub-project's `build.sh`) to the operator list of the corresponding project.
- **Adding a new operator project** (a directory with its own `build.sh`): append a new `<project-relative-path>:<comma-separated operator list>` entry to the array.

## Directory Structure

For details, see the [directory structure documentation](docs/zh/context/dir_structure.md).

## Operator Description

### FlashAttention (prediction/flash_attention)

A minimal operator project extracted from the code matched to CANN 9.0.0 (commit `8e9babb`) in the [ops-transformer](https://gitcode.com/cann/ops-transformer.git) repository, with the dPse gradient implementation patch applied. It includes:

- **FlashAttentionScore** (forward operator)
- **FlashAttentionScoreGrad** (backward operator, including dPse gradient computation)

The operator Kernel/Tiling/OpHost implementations are identical to those upstream. For build instructions, the container environment (CANN 9.0.0), and verified results, see [prediction/flash_attention/README_EN.md](prediction/flash_attention/README_EN.md).

## Contributing

For details, see the [contributing guide](CONTRIBUTING.md).

## Security Statement

For details, see the [security statement](SECURITY.md).

## License

For details, see the [license](LICENSE).

## Affiliated SIG

For details, see the [Biomolecule Computing SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/biomolecule-computing).

## Feedback

For details, see [issue feedback](https://gitcode.com/cann/bio-ops-molecule/issues).
