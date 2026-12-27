# Mastermind v1

**Mastermind v1** is a generalist Clash Royale policy built on a Dual-Stream Spatial-Temporal Transformer architecture (`19.36M` active actor parameters) targeting [`crforge`](https://github.com/voonhous/crforge) (`17.456.261213`, commit `00739ac`, Schema 4, Level 11, 4 Hz) and [TowerBench](https://ofthevalley.cc/towerbench).

This release is a self-contained, **generic pure-PyTorch** package with **zero custom kernels, zero native C++ extensions, and zero external data-path requirements**. It runs unmodified on NVIDIA CUDA GPUs (Volta V100 / Turing T4 in FP32; Ampere / Ada / Hopper and newer in native BF16) as well as CPU fallback (FP32).

## Model Summary

| Property | Value |
|---|---|
| Model | `Mastermind v1` (`mastermind_v1`) |
| Type | Generalist (plays standard 1v1 ladder Clash Royale decks, Evolutions, Champions, Heroes, and Tower Troops) |
| Active inference parameters | `19,355,347` (`262` FP32 tensors, `77.5 MB`) |
| Runtime | Generic pure PyTorch (`Python>=3.11`, `torch>=2.3`, `numpy>=1.24`), `weights_only=True` safe checkpoint |
| Target environment | `crforge` `17.456.261213` (commit `00739ac`, Schema 4, Mask Rule 2, Level 11, 4 Hz / 5 ticks per decision) |
| Fair-play interface | `needs_fields = False`, `hidden_reads = ()`, `needs_oracle = False` (stock Schema-4 public seat observations only) |
| License | **GNU AGPL-3.0-only** for original source code and model weights (see [License & Third-Party Notices](#license--third-party-notices)) |

### Architecture

- **Entity-set spatial backbone:** Per-role periodic Fourier encoders (`PeriodicEncoder`) + learned card/entity/buff/misc embeddings, followed by 5 `SpatialBlock` layers (`d_model=384`, `12` heads, SwiGLU FFN, QK-RMSNorm) with pairwise RBF distance attention biases.
- **Dual-stream streaming memory:**
  - **Macro stream (64 s):** 2 RoPE `TemporalBlock` layers with a 128-step KV ring buffer tracking macro elixir tempo, opponent public card reveals, and public enemy ability impulses.
  - **Tactical stream (4 s):** 8 learned scene summary tokens (cross-attended + self-attended from the board) processed by 1 RoPE `TemporalBlock` over a 16-step KV ring buffer.
- **Factored action head:**
  1. `gate_head`: Binary act vs WAIT decision conditioned on legal-candidate attention pooling (`gate_temp=1.0`).
  2. `cand_head`: Cosine-normalized scaled dot-product selection over 4 hand slots + 2 canonical Champion/Hero ability slots (`cand_temp=0.25`, `cand_top_p=0.9`).
  3. `tile_head`: Hybrid 576-tile (`18 x 32`) placement head combining cross-attention (with RBF geometric bias over board + tactical tokens) and a two-resolution FiLM-conditioned 2D ResNet (`tile_temp=0.25`, `tile_top_p=0.9`).

## Quick Start

### 1. Prerequisites & dependencies

Requires **Python 3.11+**, a local [`crforge`](https://github.com/voonhous/crforge) build pinned to commit `00739ac` with `17.456.261213` game tables (see [`towerbench-eval` setup](https://github.com/ofthevalley/towerbench-eval)), and PyTorch (`>=2.3`):

```bash
pip install -r requirements.txt
pip install towerbench
```

### 2. Run TowerBench diagnostics

From the repository root (passing `--install` and `--tables` if not already configured via your local `crforge` environment):

```bash
PYTHONPATH=. python -m towerbench.cli test --bot bot:make --diagnostics --strict
```

### 3. Run local TowerBench evaluation

```bash
PYTHONPATH=. python -m towerbench.cli eval --bot bot:make --budget standard --out ./tb_report
```

## Runtime Configuration

`bot:make(**kwargs)` accepts optional keyword arguments (or standard TowerBench environment variables):

- `device`: `"auto"` (default; respects `TOWERBENCH_TORCH_DEVICE`), `"cuda"`, `"cuda:0"`, or `"cpu"`.
- `dtype`: `None` / `"auto"` (default: native `bf16` only on CUDA GPUs with compute capability `>= 8.0`, else `fp32` on Volta/Turing GPUs and CPU), `"bf16"` (requires compute capability `>= 8.0`), or `"fp32"`.
- `checkpoint` (alias `model_path`): Path to weights file (default: `weights/mastermind_v1.pt`).
- `sha256` / `tables_sha256`: Optional hex SHA-256 digests to enforce checkpoint or static-table integrity on load.
- `gate_temp` (`1.0`), `cand_temp` (`0.25`), `tile_temp` (`0.25`), `cand_top_p` (`0.9`), `tile_top_p` (`0.9`): Sampling temperatures and nucleus thresholds.
- `threads`: Optional CPU thread count (`torch.set_num_threads`) when running on CPU.

### Hardware Compatibility Notes

- **NVIDIA V100 / T4 (Volta / Turing, SM 7.x):** Automatically selects FP32 via `torch.cuda.get_device_capability(device)[0] >= 8`, avoiding FP16 dynamic-range overflow or software-emulated BF16 stalls.
- **NVIDIA Ampere / Ada / Hopper (SM 8.0+):** Automatically uses `torch.amp.autocast("cuda", dtype=torch.bfloat16)` on the selected CUDA device without mutating global PyTorch TF32 flags.
- **CPU fallback:** Automatically runs in FP32 (`TOWERBENCH_TORCH_DEVICE=cpu`).
- **Warm-up:** `bind()` runs a lightweight dummy forward pass through the temporal step and 2D convolutional tile head before tick 0 to reduce first-decision kernel initialization overhead.

## Weights & Verification

| File | Size | SHA-256 |
|---|---|---|
| `weights/mastermind_v1.pt` | `77,502,779` bytes | `b6cdfdbeb722ad5202749f63187d874ef12c1113d7c7d38af689fc4946186514` |
| `mastermind/data/tables.json.gz` | `30,787` bytes | `cae81bb2f7bc44603aacb1c399b3f40faf4fe5724f3be24a70be196a652d9f7e` |

`weights/mastermind_v1.pt` contains strictly inference actor tensors + primitive JSON config metadata and loads safely with `torch.load(..., map_location="cpu", weights_only=True)`.

## Fair-Play Guarantee & Input Transparency

- Reads only its own seat's stock `crforge` Schema-4 `observations`, `masks`, own deck/forms, and bundled static game-data lookup tables (`mastermind/data/tables.json.gz`).
- Declares `needs_fields = False`, `hidden_reads = ()`, and `needs_oracle = False`.
- Never inspects opponent hand, unrevealed opponent deck, true opponent elixir, battle RNG seed, or lookahead rollouts.
- For full transparency: `Mastermind v1` consumes standard Schema-4 seat-visible fields including its own 4-card upcoming queue and public entity combat/ability timers (`attack_ms`, `load_ms`, `ability_ticks`) exposed directly in stock Schema-4 observations.

## Repository Layout

```text
.
├── LICENSE                         # GNU AGPL-3.0-only
├── README.md
├── requirements.txt
├── bot.py                          # TowerBench Bot adapter (bot:make)
├── mastermind/
│   ├── __init__.py
│   ├── features.py                 # Observation schema constants & dtypes
│   ├── tables.py                   # Bundled static vocab & combat stat loader
│   ├── encoder.py                  # Pure-NumPy per-seat observation encoder
│   ├── model.py                    # Pure-PyTorch MastermindActor (19.36M params)
│   ├── history.py                  # Streaming dual-stream KV-ring inference state
│   └── data/
│       └── tables.json.gz          # Static vocab, card/entity stats, buff ranks
└── weights/
    └── mastermind_v1.pt            # Actor-only FP32 weights (weights_only=True)
```

## License & Third-Party Notices

- **Original code and trained model weights** in this repository are licensed under the **GNU Affero General Public License v3.0 only (`AGPL-3.0-only`)**. See [`LICENSE`](LICENSE) for the full text.
- **Static reference tables** (`mastermind/data/tables.json.gz`) contain numeric Clash Royale card/entity attributes and vocabulary names aligned with `crforge` `17.456.261213` for observation encoding; third-party game names and data remain the property of their respective owners and are outside the AGPL grant.
- **Disclaimer:** This is an independent fan-made research project. It is not affiliated with, endorsed, sponsored, or specifically approved by Supercell, and Supercell is not responsible for it. For more information see [Supercell's Fan Content Policy](https://supercell.com/en/fan-content-policy/).
