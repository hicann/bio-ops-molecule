# Antibody Design Pipeline Scripts

> 📖 **Language**: [中文](README.md) | [English](README_EN.md)

This directory contains the orchestration scripts and helper tools of the
antibody design pipeline, running on Ascend NPU servers. Pipeline order:

```
1. RFdiffusion -> 2. ProteinMPNN -> 3. AlphaFold3
  -> 4. AF3 confidence screening (--skip-screening to skip)
```

## Directory Contents

| File | Description |
|---|---|
| `pipeline_config.sh` | Centralized deployment path configuration (the only machine-specific file) |
| `pipeline_utils.sh` | Common function library: step logging (`run_logged`), timing/performance reports, NPU list expansion (`expand_npu_list`), helpers (count/reset/require/find_helper/source_cann_env) |
| `run_full_antibody_pipeline.sh` | Full-pipeline entry: chains the 4 steps linearly, resumable |
| `run_rfdiffusion.sh` | Step 1: RFdiffusion antibody backbone design (multi-NPU sharding, `--npus` x `--workers-per-npu`) |
| `run_proteinmpnn.sh` | Step 2: ProteinMPNN sequence design |
| `run_af3.sh` | Step 3: PDB to AF3 input JSON conversion + AlphaFold3 multi-NPU inference |
| `run_screen.sh` | Step 4: AF3 confidence screening (ranking_score/ipTM/pTM/PAE) |
| `pdb_to_af3_json.py` | Converts ProteinMPNN output PDBs to AF3 input JSON |
| `screen_af3_results.py` | AF3 confidence and interface-metric screening |
| `run_af3_batch.py` | AF3 batch two-pool driver: MSA pool (CPU) + NPU inference pool, resumable (see "AF3 Batch Two-Pool Toolchain" below) |

Each `run_*.sh` step script can run standalone (`--run-dir` required), with built-in
argument parsing, resume checks (completed steps are skipped; `--force` rebuilds)
and timing records (`performance_metrics.csv`).

## Deployment Configuration (pipeline_config.sh)

All machine-specific paths are maintained in this single file; changing machines only
requires editing it. Priority (high -> low):

1. Script command-line arguments (e.g. `--af3-db-dir`)
2. Environment variables of the same name (e.g. `export AF3_DB_DIR=...`)
3. Config file defaults

| Variable | Meaning | Default |
|---|---|---|
| `MINDSPONGE_APP_DIR` | MindSPONGE applications directory (rf_diffusion/ AlphaFold3/ proteinmpnn/ all ship with upstream MindScience) | `/path/to/mindscience/MindSPONGE/applications` |
| `PIPELINE_PYTHON_BIN` | Pipeline Python interpreter (rfantibody conda env) | `/mnt/nvme/miniconda3/envs/rfantibody/bin/python` |
| `AF3_DB_DIR` | AlphaFold3 database directory | `/path/to/databases/alphafold3` |
| `AF3_MODEL_DIR` | AlphaFold3 model weight directory | `/path/to/weights/alphafold3` |
| `HMMER_HOME` | HMMER installation directory (used by the AF3 data pipeline, `$HMMER_HOME/bin`) | `/usr/local` |
| `CANN_SET_ENV` | Ascend CANN environment script (fallback only; skipped when CANN is already loaded, see "Notes") | `/usr/local/Ascend/ascend-toolkit/set_env.sh` |
| `NPUS` | Default NPU list | `0,1` |

CLI argument to variable mapping: `--af3-db-dir` -> `AF3_DB_DIR`,
`--af3-model-dir` -> `AF3_MODEL_DIR`, `--app-dir` -> `MINDSPONGE_APP_DIR`,
`--python` -> `PIPELINE_PYTHON_BIN`.
Deprecated aliases: `--db-dir` / `--model-dir` still work but print a
`[deprecated]` hint; prefer the new names.

## Usage Examples

### 1. Full pipeline (recommended entry)

```bash
ROOT=/path/to/models/rfantibody
APP_DIR=$ROOT/mindscience/MindSPONGE/applications

# Use a unique directory per run (timestamp), or a meaningful id
RUN_ID=$(date +%Y%m%d_%H%M%S)
RUN_DIR=$ROOT/runs/$RUN_ID
mkdir -p $RUN_DIR

# Example inputs (RSV target rsv_site3.pdb / antibody framework hu-4D5-8_Fv.pdb)
# come from the official RFantibody examples
mkdir -p $APP_DIR/rf_diffusion/examples/antibody_pdbs
wget -P $APP_DIR/rf_diffusion/examples/antibody_pdbs \
  https://raw.githubusercontent.com/RosettaCommons/RFantibody/main/scripts/examples/example_inputs/rsv_site3.pdb \
  https://raw.githubusercontent.com/RosettaCommons/RFantibody/main/scripts/examples/example_inputs/hu-4D5-8_Fv.pdb

nohup bash $APP_DIR/script/run_full_antibody_pipeline.sh \
  --run-dir $RUN_DIR \
  --num-designs 2 \
  --npus 0,1 \
  --workers-per-npu 1 \
  --target-pdb "$APP_DIR/rf_diffusion/examples/antibody_pdbs/rsv_site3.pdb" \
  --framework-pdb "$APP_DIR/rf_diffusion/examples/antibody_pdbs/hu-4D5-8_Fv.pdb" \
  --ckpt $APP_DIR/rf_diffusion/models/RFdiffusion_Ab.ckpt \
  --diffuser-t 200 \
  --hotspots "[T305,T456]" \
  --final-step 1 \
  > $RUN_DIR/run.nohup.log 2>&1 &
```

Notes:

- Database/weight/interpreter/CANN paths are all taken from `pipeline_config.sh`;
  no need to pass them on the command line;
- Step 4 screening is enabled by default; add `--skip-screening` to skip it;
- Reusing an existing `--run-dir` auto-resumes: steps with complete outputs are
  skipped; to force-rebuild a step, run its script standalone with `--force`;
- If a step fails, re-run the same command after fixing, or run that step's
  script standalone.

### 2. Running a single step

```bash
# Example: re-run AF3 alone (incl. JSON conversion)
bash $APP_DIR/script/run_af3.sh \
  --run-dir $RUN_DIR \
  --num-designs 2 \
  --npus 0,1,2,3 \
  --force

```

## Output Directory Structure (under RUN_DIR)

```
RUN_DIR/
├── 01_rfdiffusion/        RFdiffusion design PDBs (output_*.pdb + *.trb)
├── 02_proteinmpnn/        ProteinMPNN sequence design PDBs
├── 03_af3_input_json/     AF3 input JSONs
├── 04_af3_output/         AF3 predictions (ranking_scores.csv per design)
├── 05_screening/          AF3 confidence screening report (absent with --skip-screening)
│   ├── af3_screening_report.md  human-readable screening report
│   └── af3_screening_summary.csv per-design details
├── performance_metrics.csv per-stage timing detail: start/end/elapsed(s)/status (done|skipped)
├── performance_report.txt  performance report: invoked command + per-stage timings + total
└── logs/                  per-step logs
```

## Performance Testing

Performance data is recorded automatically, no extra steps needed:

- `RUN_DIR/performance_metrics.csv`: one row per stage, columns
  `stage,start_time,end_time,elapsed_seconds,status`; stages are
  `rfdiffusion`, `proteinmpnn`, `pdb_to_af3_json`, `alphafold3`, `screening`,
  recorded by each step script;
- `RUN_DIR/performance_report.txt`: human-readable report with the full invoked
  command, num-designs/NPU configuration, per-stage timing table and the total
  time of completed stages; generated on both success and failure exits
  (via EXIT trap);
- Multi-NPU concurrency: RFdiffusion uses `--npus` x `--workers-per-npu` to
  control per-NPU process count; AF3 runs 1 process per NPU, JSON files are
  round-robin sharded across `--npus`;
  `--npus` accepts comma lists or a-b ranges (e.g. `1-6,7` expands to
  `1,2,3,4,5,6,7`);
- Scaling test: fix `--num-designs` (e.g. 32) and run four rounds with
  `--npus 0` / `0,1` / `0,1,2,3` / `0,1,2,3,4,5,6,7`, then compare the total
  runtime in `performance_report.txt` for the speedup ratio.

## Notes

- The pipeline Python uses the rfantibody conda environment (see
  `PIPELINE_PYTHON_BIN`); RFdiffusion/AF3/ProteinMPNN dependencies live there;
- CANN handling is idempotent: when the running shell already has CANN loaded
  (`ASCEND_TOOLKIT_HOME` non-empty, usually provided by /etc/profile or shell
  config and inherited by subprocesses), it is reused as-is; only in clean
  shell/cron scenarios does it fall back to sourcing `CANN_SET_ENV` from
  `pipeline_config.sh`, no manual argument needed;
- Step 4 screening is pure AF3-metric based; HMMER is only used by the step 3
  AF3 data pipeline (`/usr/local/bin`);
- When a step fails midway, check the corresponding log under `RUN_DIR/logs/`.

## AF3 Batch Two-Pool Toolchain (MSA pool / NPU inference pool)

For large batches of designs (hundreds~thousands), the architecture is an
"MSA pool (CPU-only processes) + NPU inference pool (1~N processes per NPU)"
connected by a `_data.json` file queue, with resume support.

### run_af3_batch.py —— two-pool batch driver

```bash
python3 $APP_DIR/script/run_af3_batch.py \
  --input-dir  <RUN_DIR>/03_af3_input_json \   # AF3 input JSONs (without MSA)
  --msa-dir    <RUN_DIR>/msa_stage \           # MSA intermediate outputs
  --output-dir <RUN_DIR>/04_af3_output \       # final inference results
  --msa-workers 6 \                            # MSA pool concurrency (CPU budget: threads <= physical cores)
  --npus 0,1,2,3,4,5,6,7 \
  --workers-per-npu 1 \                        # recommended 1 for two-pool (utilization already near 100%)
  > <RUN_DIR>/run.nohup.log 2>&1 &
```

Key points:

- MSA workers use **static round-robin sharding + batching**: each worker runs
  one `run_alphafold.py --input_dir` process over all its assigned designs
  sequentially — the target chain T of the same target hits the process-level
  cache within one worker (searched only once per worker);
- Inference workers claim designs dynamically: whichever design's `_data.json`
  is ready first gets inferred first, automatic load balancing;
- Resume: re-running the same command continues (completed `_data.json` /
  `ranking_scores.csv` are skipped); failed tasks are isolated and retried with
  `--retry-failed`; `--dry-run` only reports pending work;
- Progress: `run.nohup.log` prints `MSA x/N inference y/N failed z` every
  minute; on completion it prints MSA-pool / inference-pool / end-to-end
  total times;
- **Note: MSA assignment is static without claim locks — do not start two
  driver instances on the same --msa-dir concurrently**;
- Related configuration: `_DEFAULT_JACKHMMER_N_CPU_BY_DB` in
  `AlphaFold3/alphafold3/data/pipeline.py` (jackhmmer thread count per database,
  default mgnify/uniprot=8, uniref90/small_bfd=2; override via
  `DataPipelineConfig.jackhmmer_n_cpu_by_db`).

Outputs: `msa_stage/<design>/<design>_data.json` (MSA products),
`msa_stage/logs/batch_<wid>.log` (per-worker MSA logs),
`04_af3_output/<design>/ranking_scores.csv` (inference results),
`04_af3_output/logs/infer_<design>_npu<k>.log` (per-design inference logs).
