# RFantibody Antibody Design Pipeline (MindSpore)

> 📖 **Language**: [中文](README.md) | [English](README_EN.md)

## Background

RFantibody is an end-to-end antibody design pipeline: starting from a target protein, it sequentially performs "backbone generation → sequence design → structure prediction and screening":

```
1. RFdiffusion   —— Antibody/nanobody backbone generation (RFantibody AbSampler)
2. ProteinMPNN   —— Sequence design on the generated backbones
3. AlphaFold3    —— Complex structure prediction and scoring
4. screen        —— AF3 confidence screening (ranking_score/ipTM/pTM/PAE, optional)
```

This directory is built on [MindScience](https://gitcode.com/mindspore/mindscience) `MindSPONGE/applications`: the `rf_diffusion` and `proteinmpnn` models are optimized here, `AlphaFold3` directly reuses the upstream MindScience implementation, and a new `script` directory chains the three inference stages into one end-to-end pipeline.

The three models support:

- **RFdiffusion**: unconditional protein generation, motif scaffolding, symmetric oligomer design, binder design, antibody/nanobody design (RFantibody), partial diffusion, etc.
- **ProteinMPNN**: sequence design on given backbones, integrated with the RFantibody antibody tooling.
- **AlphaFold3**: structure and confidence prediction for protein/DNA/RNA/small-molecule complexes.

## Installation

1. Create the deployment root and clone this repository and the MindScience base
   repository:

   ```bash
   ROOT=$HOME/rfantibody
   mkdir -p $ROOT && cd $ROOT
   git clone https://gitcode.com/cann/bio-ops-molecule.git
   git clone https://gitcode.com/mindspore/mindscience.git
   ```

2. Copy this directory's `script/` into the upstream applications directory
   (this directory sits side by side with `mindscience/`; adjust paths as needed):

   ```bash
   RFANTIBODY=$ROOT/bio-ops-molecule/models/rfantibody
   APP=$ROOT/mindscience/MindSPONGE/applications
   cp -rf $RFANTIBODY/script $APP/
   ```

   Alternatively, run the `script/` in place (`bash $RFANTIBODY/script/...`)
   without copying — just make sure `MINDSPONGE_APP_DIR` in
   `pipeline_config.sh` points to the applications directory (or pass
   `--app-dir`).

3. Install the three models following their upstream MindScience READMEs
   (dependencies, environment, weights and databases; use a single conda env
   with python>=3.11):

   - RFdiffusion: [rf_diffusion README](https://gitcode.com/mindspore/mindscience/blob/master/MindSPONGE/applications/rf_diffusion/README.md)
   - ProteinMPNN: [proteinmpnn README](https://gitcode.com/mindspore/mindscience/blob/master/MindSPONGE/applications/proteinmpnn/README.md)
   - AlphaFold3: [AlphaFold3 README](https://gitcode.com/mindspore/mindscience/blob/master/MindSPONGE/applications/AlphaFold3/README.md)

   Tips: RFdiffusion weights can be downloaded with the upstream
   `scripts/download_models.sh`; the PYTHONPATH required by RFdiffusion is set
   automatically by the pipeline at runtime.

## Deployment Configuration

All machine-specific paths (databases, weights, Python interpreter, CANN, NPU list, etc.) are maintained in one place: `$APP/script/pipeline_config.sh`. Changing machines only requires editing this file. Priority: command-line arguments > environment variables with the same name > config file defaults.

## Model Run Steps

Fill in the database/weight/interpreter paths in `$APP/script/pipeline_config.sh` first, then:

```bash
ROOT=$HOME/rfantibody
APP=$ROOT/mindscience/MindSPONGE/applications

# Use a unique directory per run (timestamp), or a meaningful id (e.g. ab_rsv_001)
RUN_ID=$(date +%Y%m%d_%H%M%S)
RUN_DIR=$ROOT/runs/$RUN_ID
mkdir -p $RUN_DIR

# Example inputs (RSV target rsv_site3.pdb / antibody framework hu-4D5-8_Fv.pdb)
# come from the official RFantibody examples
mkdir -p $APP/rf_diffusion/examples/antibody_pdbs
wget -P $APP/rf_diffusion/examples/antibody_pdbs \
  https://raw.githubusercontent.com/RosettaCommons/RFantibody/main/scripts/examples/example_inputs/rsv_site3.pdb \
  https://raw.githubusercontent.com/RosettaCommons/RFantibody/main/scripts/examples/example_inputs/hu-4D5-8_Fv.pdb

nohup bash $APP/script/run_full_antibody_pipeline.sh \
  --run-dir $RUN_DIR \
  --num-designs 600 \
  --npus 0,1 \
  --workers-per-npu 2 \
  --target-pdb "$APP/rf_diffusion/examples/antibody_pdbs/rsv_site3.pdb" \
  --framework-pdb "$APP/rf_diffusion/examples/antibody_pdbs/hu-4D5-8_Fv.pdb" \
  --ckpt $APP/rf_diffusion/models/RFdiffusion_Ab.ckpt \
  --diffuser-t 200 \
  --hotspots "[T305,T456]" \
  > $RUN_DIR/run.nohup.log 2>&1 &
```

Full argument reference, output directory structure, standalone step runs and
performance records: `script/README.md`.
