# Beyond Image–Text Pairs: Aligning Semantic Changes for Fine-Grained Visual Understanding

[![arXiv](https://img.shields.io/badge/arXiv-2611.32817-b31b1b.svg)](https://arxiv.org/abs/2611.32817)
[![GitHub](https://img.shields.io/badge/GitHub-06Yujie%2FSDA-181717.svg)](https://github.com/06Yujie/SDA)
[![Project Page](https://img.shields.io/badge/Project-Page-7ba83b.svg)](https://06yujie.github.io/SDA/)
[![Dataset](https://img.shields.io/badge/Hugging%20Face-VarFamily--40K-ffd21e.svg)](https://huggingface.co/datasets/Yuuuuu0709/VarFamily-40K)

## Method
SDA loss-based post-training learns corresponding changes in visual and textual representations. Each VarFamily group contains an original image–text pair and an edited counterpart. The training objective combines pairwise sigmoid matching with directional alignment and margin-based discrimination.

![Overview of VarFamily-40K construction and SDA loss-based post-training](assets/method.png)

VarFamily-40K pairs targeted caption edits with corresponding image edits, followed by pixel and semantic consistency checks. SDA loss aligns paired visual and textual changes and separates them from changes in other groups. Post-training combines SDA loss with pairwise sigmoid matching.

## Installation

Use Python 3.10 or later:

```bash
pip install -e ".[plots]"
```

For dataset construction:

```bash
pip install -e ".[data,plots]"
```

Image generation additionally requires the official [FLUX.2 implementation](https://github.com/black-forest-labs/flux2), its model weights, and a CUDA device. The caption rewriting and semantic filtering scripts connect to OpenAI-compatible servers hosting Qwen3.5-9B and Qwen3-VL-8B-Instruct, respectively.

## Post-training

The following configuration uses SigLIP-So400M/14 at its native 384 × 384 resolution:

```bash
python train.py \
  --train-jsonl data/train.jsonl \
  --val-jsonl data/val.jsonl \
  --test-jsonl data/test.jsonl \
  --image-root data/images \
  --model ViT-SO400M-14-SigLIP-384 \
  --pretrained webli \
  --batch-size 24 \
  --epochs 5 \
  --lr 9.375e-7 \
  --lora-r 8 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --lambda-dir 1.0 \
  --lambda-margin 0.5 \
  --margin 0.2 \
  --out outputs/sda
```

A local pretrained checkpoint can replace `webli`. Both encoders are frozen before adapters are added; adapter parameters and the matching scale and bias are optimized. Dropout is applied to the input of each LoRA update during training, including native MultiheadAttention output projections, and is disabled during evaluation. Use `--lora-dropout 0` to disable adapter dropout.

`--batch-size` counts variant groups, so each batch contains twice as many images and captions. `--loss-type clip` retains symmetric InfoNCE matching for experiments with CLIP backbones; the paper's SigLIP objective is the default.

For a new source-disjoint split, use `--jsonl data/accepted.jsonl` instead of the three explicit split arguments. Splits are grouped by original image identity and written to the output directory. Generated split counts can differ from the published split because groups sharing a source image remain together; use the fixed manifests for the published partition.

The training command saves adapter-only best and final checkpoints, the matching parameters, run configuration, selected splits, CSV metrics, and an optional loss curve. The best checkpoint is selected by validation loss. An optional test split is evaluated before training and after loading the best checkpoint; these are loss diagnostics, not downstream benchmark evaluations.

## Manifest format

Each JSONL line is one variant group:

```json
{"id":"example_001","image_id":1,"image":"original/001.jpg","edit_image":"edited/001.png","orig_caption":"A white truck on a road.","new_caption":"A red truck on a road."}
```

Paths must point to images on the current machine. `--image-root` is prepended only to relative paths. The construction pipeline and the training loader use this manifest schema.

| Paper notation | Code | Meaning |
|---|---|---|
| xᵢ⁰, xᵢ¹ | `x0`, `x1` | Original and edited images |
| cᵢ⁰, cᵢ¹ | `c0`, `c1` | Original and edited captions |
| vᵢ⁰, vᵢ¹ | `v0`, `v1` | Normalized visual embeddings |
| tᵢ⁰, tᵢ¹ | `t0`, `t1` | Normalized textual embeddings |
| Δvᵢ, Δtᵢ | `delta_v`, `delta_t` | Cross-modal representation changes |
| Dᵢⱼ | `D` | Cosine similarities between changes |
| α, β | `alpha`, `beta` | Pairwise matching scale and bias |
| m | `m` | Separation margin |
| 𝓛pair, 𝓛dir, 𝓛margin, 𝓛SDA | `L_pair`, `L_dir`, `L_margin`, `L_SDA` | Loss terms |

`alpha` is optimized through `log_alpha`, with an effective value of `min(exp(log_alpha), 100)`. LoRA's separate `--lora-alpha` controls adapter scaling.

## Dataset construction

The three construction stages use JSONL manifests. Model prompts and semantic validation rules are in `sda/data/prompts.py` and `sda/data/validation.py`.

### Caption rewriting

This example creates object edits:

```bash
python rewrite_captions.py \
  --annotations data/coco/annotations/captions_train2017.json \
  --images-dir data/coco/train2017 \
  --base-url http://localhost:8000/v1 \
  --output data/rewrites.jsonl \
  --target-type noun \
  --count 1000 \
  --max-candidates 10000
```

The `--target-type` choices are `noun` (objects), `adjective` (attributes), `verb` (actions), `quantity`, and `background`. Use separate manifests for each type and `--exclude-jsonl` to exclude previously selected caption IDs. Validated caption edits preserve all text outside a single replaced span. Retry temperatures are 0, 0.4, 0.7, and 0.9.

### Image editing

```bash
python edit_images_flux2.py \
  --manifest data/rewrites.jsonl \
  --output-dir data/edited \
  --output-manifest data/edits.jsonl
```

The generator uses FLUX.2 Klein 9B with four steps and guidance 1.0. Dimensions are aligned to multiples of 16. The pixel prefilter compares blurred images using mean absolute difference and the fraction of changed pixels. Gaussian radius defaults to 2 and the changed-pixel threshold to 20 on the 0–255 scale.

### Semantic filtering

```bash
python filter_edits_qwen3_vl.py \
  --manifest data/edits.jsonl \
  --output data/accepted.jsonl \
  --base-url http://localhost:8000/v1 \
  --four-way \
  --min-score 4 \
  --process-all
```

Four-way checking is enabled by default. Accepted groups must have `accept=true`, score ≥ 4, matching original and edited pairs, and nonmatching crossed pairs. Rejections and request failures are logged separately so transient failures remain retryable. `--no-four-way` retains single-pair inspection for diagnostics.

Set `OPENAI_API_KEY` or pass `--api-key` if the local model server requires authentication.

## Layout

| Location | Contents |
|---|---|
| `sda/losses.py` | Pairwise matching, SDA loss, and total objective |
| `sda/models/` | Pretrained encoders and LoRA adapters |
| `sda/training/` | Configuration, loaders, optimization, evaluation, and checkpoints |
| `sda/data/` | Manifests, group dataset, splits, prompts, construction, and filtering |
| `tests/` | CPU tests for losses, adapters, dropout, data handling, and training |

## Tests

```bash
pip install -e ".[data,plots]"
python -m unittest discover -s tests -v
```

The tests use small synthetic encoders and generated images; they do not download pretrained weights or run the full data-generation models.

## Citation

```bibtex
@article{sun2026beyond,
  title={Beyond Image-Text Pairs: Aligning Semantic Changes for Fine-Grained Visual Understanding},
  author={Sun, Yujie and Wang, Zeqing and Liang, Shuang and Zhao, Zhenlin and Zhang, Kunyu and Sun, Xiaowu},
  journal={arXiv preprint arXiv:2611.32817},
  year={2026},
  url={https://arxiv.org/abs/2611.32817}
}
```
