# Lung CT Generative Model: Ascend Adaptation Example (PyTorch / Ascend 910C)

> 📖 **Language**: [中文](README.md) | English
> ⚠️ Research/engineering baseline. **Not a medical device; not for clinical diagnosis.**

## Background

We are exploring generative CT: given an anatomy label map, synthesize the corresponding 3D
chest CT with a generative model, then evaluate the generated images quantitatively with the
same segmentation and feature-extraction pipeline used for real images — checking whether lung
volume, airway, vessel and other structural features fall within the range seen in real
populations. Generated images serve both as controls for mechanism studies and as data
augmentation.

A core goal of this exploration is to support more airway generations. Small-airway research
(e.g. COPD) needs bronchi beyond generation 5, whereas existing generative-CT work centers on
large structures (lung lobes, mediastinum) being close to real images — public generative
models do not render that scale. We measured this boundary with public weights: VAE
round-trip airway-branch recovery is only 46%/34% at 384^3, tracing to the representation
ceiling of the 4x latent compression (see
[`docs/BENCHMARK.md §6`](docs/BENCHMARK.md)). The route therefore combines MAISI with an
explicit tree: MAISI renders the airway trunk, an anatomically plausible explicit airway
tree is planted into the label to supply conditioning at deeper generations, and peripheral
airways are stamped back in at read-back — supporting more generations than the generative
model renders on its own. This directory is the publicly reproducible segment of that route:
the Ascend platform adaptation, rendering pipeline, and operator optimization. Tree planting
and stamping are model-side components not distributed here (stamping awaits pathology
conditioning). The purely geometric airway tree bundled in the toy label is a minimal
example of the "label carries a tree" conditioning form (see `--tree-gen` in
[`scripts/make_toy_label.py`](scripts/make_toy_label.py)).

Generation uses [MONAI MAISI](https://huggingface.co/MONAI/maisi_ct_generative), an open-source
3D latent diffusion model with ControlNet conditioning: a 132-class anatomy label (RAS, with
spacing/origin) in, a chest CT in HU out. Segmentation uses
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator). Both are used as provided, with
unmodified architecture and weights; this directory provides the Ascend NPU adaptation of the
pipeline.

```text
132-class label -> 8-bit bit-plane condition -> ControlNet + 3D latent UNet (RFlow, 30 steps)
                -> VAE sliding-window decode (4x upsample) -> CT (HU)
                -> TotalSegmentator -> lung volume / airway / vessel structural features
```

The scope of this example should be stated plainly. Large structures such as lung lobes and
mediastinal organs match real images. For airways, the generative model reliably renders down to
about generation 5, with marked loss from generation 6 onward (that generation-level observation
comes from the ft-marked internal fine-tuned records in
[`docs/BENCHMARK.md §6`](docs/BENCHMARK.md); weights not distributed here — the
same-direction ablation can be run with base weights). The mechanistic evidence for the limit is
measured with public base weights: VAE round-trip airway-branch recovery degrades monotonically
as latent voxels grow (46%/34% at 384^3), tracing the limit to the model's 4x image compression,
independent of the hardware; the adaptation and optimization in this directory do not change it
(see [`docs/BENCHMARK.md §6`](docs/BENCHMARK.md) known limits).

Relation to upstream: **model architecture/weights are unmodified** (MONAI bundle v1.0.2).
What this directory adds: the Ascend adaptation layer, a **fused MaisiGroupNorm3D optimization
patch**, and an operator-level time-attribution method. Key measured results (910C single die,
512^3 @1.0 mm):

- **512^3 whole-chest rendering runs**: sw48 sliding window, 18.2 GB peak, ~127 s/case baseline
  (first run; ~118 s steady state);
- **GroupNorm patch: decode 69.3 -> 25.6 s (-63%)**, MAE 0.057 HU (0% voxels >50 HU),
  end-to-end -35% (steady-state 118 -> 76.3 s); profiling confirms var/VarCorrection fragment
  kernels eliminated, Free -92%;
- attention is **fully fused (no math fallback)** and TS has **no operator-level CPU fallback**
  (two popular hypotheses empirically falsified);
- **operator-level profiling** attributes wall-clock time to operators: the bottleneck of this
  workload is not math kernels but memory release, dtype conversion, and scheduling/sync.

Full numbers and measurement caveats: [`docs/BENCHMARK.md`](docs/BENCHMARK.md).
This directory is **not part of the root `build.sh` operator packaging**. If the GroupNorm
rework is later written as an Ascend C operator, it will go through `prediction/` separately.
No in-repo operator project (e.g. `prediction/flash_attention`) is used at present.

## Installation

1. Environment (the baseline verified here): CANN **9.2.1** + torch **2.10.0** +
   torch_npu **2.10.0.post7** + Python 3.12 (aarch64 container; `--shm-size=16g`;
   device nodes must include `devmm_svm`/`hisi_hdc`). Other CANN/torch_npu pairings are not
   verified with this example (torch and torch_npu must be installed as a matched pair).
   - **Never let pip touch torch/torch_npu** (the image guarantees the pairing;
     see [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) for the dependency-tree pitfall).

   ```bash
   source /usr/local/Ascend/cann/set_env.sh   # adjust to your CANN path
   python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.is_available())"
   pip install -r requirements.txt
   ```

2. Compatibility shim injection (**needed for third-party CLIs like TS**; all scripts in
   this package load the shim themselves and do not depend on the injection):

   ```bash
   cp deploy/ascend/sitecustomize.py "$(python -c 'import site;print(site.getsitepackages()[0])')/"
   ```

   Every python process in that environment then loads `transfer_to_npu` at startup
   (`torch.cuda.*` transparently maps to NPU; zero third-party changes; silent no-op off Ascend).

3. Weights and data: **not committed**. See [`docs/WEIGHTS.md`](docs/WEIGHTS.md) for the
   MAISI bundle (~2.5 GB, pinned tag 1.0.2), optional TS weights, offline transfer, and
   LIDC-IDRI public-data terms.

   ```bash
   HF_ENDPOINT=https://hf-mirror.com hf download MONAI/maisi_ct_generative \
     --revision 1.0.2 --local-dir models/maisi/maisi_ct_generative \
     --include "configs/*" "scripts/*" "models/autoencoder.pt" \
               "models/controlnet.pt" "models/diffusion_unet.pt" "LICENSE"
   ```
   `--include` fetches only the rendering pieces, ~2.5 GB (the full repo is 16.5 GB: `datasets/`
   at 12.2 GB plus ~1.8 GB of mask-library/training-side weights are not needed, see
   `docs/WEIGHTS.md`).

## Deployment Configuration

Machine-specific settings live in [`env.sh`](env.sh) (**source it, do not execute**):

- `PYTORCH_NPU_ALLOC_CONF`: two-piece anti-fragmentation recipe
  (**do NOT add expandable_segments on torch_npu 2.10 — mutually exclusive hard error**);
- `MAISI_GN_OPT`: GroupNorm patch switch (default `1` = fused + release-off native16_noec;
  `0` = original path; other values = patch mode names, see `scripts/gn_patch.py`);
- `MAISI_SW_BATCH`: decode sliding-window batch (default `1` = original behavior;
  measured `4` is 5.6x SLOWER — multiple resident windows hit an allocator slow path;
  negative result, do not change blindly, see
  [`docs/BENCHMARK.md §2`](docs/BENCHMARK.md));
- `OOM_SNAPSHOT_ENABLE=1`; `TASK_QUEUE_ENABLE` is already 1 in the container image
  (measured: 2 gives no gain — do not change blindly).

All paths in `scripts/render.py` (bundle/label/output) are CLI arguments; no machine hardcoding.

## Model Run Steps

```bash
source env.sh

# 1) Synthetic toy label (no patient data; smoke test only, not anatomical ground truth;
#    includes a trachea + purely geometric small airway tree)
python scripts/make_toy_label.py --size 512 --spacing 1.0 --out examples/toy_label_512.nii.gz
#    Tree defaults to 4 generations; --tree-gen 6 deepens it to probe the §6 representation
#    ceiling hands-on (fine branches not coming back in the render is the expected result)

# 2) Render (512^3 @1.0 mm; sw_size is the LATENT window = output/4; 48 is the verified
#    path for single-die 64 GB-class cards)
python scripts/render.py \
  --bundle models/maisi/maisi_ct_generative \
  --label examples/toy_label_512.nii.gz \
  --output-size 512 --spacing 1.0 --steps 30 --seed 0 --sw-size 48 \
  --out outputs/toy_ct_512.nii.gz
# Throughput tier: --steps 20 (quality-neutral, metrics within +/-0.7%)

# 3) HU readout (no TS dependency)
python scripts/eval_hu.py --ct outputs/toy_ct_512.nii.gz --label examples/toy_label_512.nii.gz

# 4) GroupNorm patch verification (CPU numerics/restore selftest -> NPU four-group A/B)
python scripts/gn_ab.py --selftest
python scripts/gn_ab.py --ab --label examples/toy_label_512.nii.gz \
  --bundle models/maisi/maisi_ct_generative --out outputs/gn_ab

# 5) Operator-level profiling (torch_npu 2.10 method quirks handled;
#    for the original-path baseline set MAISI_GN_OPT=0 first)
python scripts/op_profile.py --help
```

Real-data path (optional; install TotalSegmentator and use data you are licensed to use):

```bash
# --fast on total (3 mm single model) matches the measured configuration in BENCHMARK;
# drop --fast to use the 1.5 mm five-partition models (more accurate, slower,
# ~1.4 GB of weights, see docs/WEIGHTS.md §2)
TotalSegmentator -i case_ct.nii.gz -o ts_total -ta total --fast
TotalSegmentator -i case_ct.nii.gz -o ts_lv -ta lung_vessels
python scripts/build_label.py --dseg ts_total --lvseg ts_lv \
  --out examples/case_label.nii.gz --include-body
# then render with --label examples/case_label.nii.gz (command as above)
```

## Performance Records

See [`docs/BENCHMARK.md`](docs/BENCHMARK.md) (environment/caveats/co-tenancy timing warnings
annotated per item). Summary:

| Item | Original | Patched | Notes |
|---|---|---|---|
| 512^3 decode (64 windows) | 69.3-71.6 s | **25.6 s (-63%)** | MAE 0.057 HU; reproduced 3/3 seeds |
| 512^3 end-to-end | ~118 s (steady) / ~127 s (first) | **76.3 s (-35%)** | steps20 throughput tier: see [`docs/BENCHMARK.md §2`](docs/BENCHMARK.md) (quality-neutral) |
| Peak memory | 18.2 GB | 18.2 GB | Gain is in time; sw80 OOM mechanism in upstream notes |
| TS single case | total 19.7 s (--fast mode) / lung_vessels 90 s | — | Fallback list empty |

## Known Issues & Upstream Feedback

- Pitfall list (ALLOC_CONF exclusivity, /dev/shm, weights_only, device nodes, representation
  limits): [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md).
- **Two NPU compatibility defects + one performance suggestion for MONAI 1.6.2**
  (`_cat_inputs` cuda-only special case; GroupNorm per-group materialization; save_mem
  per-block full-pool release), with fix suggestions and measured evidence:
  [`docs/MONAI_UPSTREAM_NOTES.md`](docs/MONAI_UPSTREAM_NOTES.md) — forwarding upstream welcome.

## Data & License

- No patient data / weights / DICOM committed; the toy label is synthetic geometry;
  for quantitative reproduction use LIDC-IDRI (TCIA terms, see [`docs/WEIGHTS.md`](docs/WEIGHTS.md)).
- Third-party notices (MONAI Apache-2.0 / torch_npu BSD-3 / MAISI·TS weights upstream terms):
  [`docs/license_notices.md`](docs/license_notices.md).
- Contributions to this directory follow the target repo's CANN Open Software License 2.0.

## Acknowledgement

MONAI / MAISI (Project MONAI), TotalSegmentator (Wasserthal et al.),
TorchNPU (Ascend for PyTorch community, `transfer_to_npu` compatibility shim).
