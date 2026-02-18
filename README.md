# Curriculum SpecAugment + Self-Conditioned Conformer-CTC for Robust ASR on LibriSpeech

Rigorous Conformer CTC ASR with SpecAugment curriculum scheduling on LibriSpeech.

This repository implements a self-conditioned Conformer-CTC model with curriculum SpecAugment, exponential moving average (EMA) weight averaging, and rigorous evaluation on the LibriSpeech 960h benchmark.

## Architecture

- **Frontend**: 80-dimensional log-mel filterbank features (16 kHz, 25 ms window, 10 ms hop).
- **Encoder**: 12-layer Conformer with multi-head self-attention (8 heads), feed-forward dimension 2048, encoder dimension 512, and depthwise separable convolution (kernel size 31).
- **Self-Conditioning**: Auxiliary CTC posterior projected back into encoder hidden states for iterative refinement.
- **Augmentation**: Curriculum SpecAugment that linearly ramps time/frequency masking from epoch 1 to epoch 30.
- **Training**: AdamW optimizer with cosine learning rate schedule, linear warmup (4000 steps), gradient clipping, AMP, and EMA (decay 0.999).
- **Decoding**: Greedy or CTC prefix beam search (beam size 16), with optional LM shallow fusion.
- **Evaluation**: Corpus-level WER/CER, RTF, p95 latency, and paired bootstrap significance testing (1000 samples).

## Experiments

Six experiment configurations are defined in `configs/full.yaml`:

| Experiment | Description |
|---|---|
| `baseline_deepspeech2` | DeepSpeech2-style BiLSTM-CTC baseline |
| `conformer_vanilla` | Vanilla Conformer-CTC reference |
| `conformer_sc_curriculum` | Self-conditioned Conformer-CTC with curriculum SpecAugment (proposed) |
| `ablation_remove_self_conditioning` | Conformer-CTC without self-conditioning |
| `ablation_fixed_specaugment` | Fixed SpecAugment schedule instead of curriculum |
| `ablation_greedy_decoding` | Greedy decoding vs beam + LM shallow fusion |

## Getting Started

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended for training)
- ~200 GB disk space for LibriSpeech 960h

### Installation

```bash
make setup
```

This creates a virtual environment and installs all dependencies from `requirements.txt`.

### Training on LibriSpeech 960h

To run the full pipeline (data preparation, training, evaluation, and reporting) on LibriSpeech 960h:

```bash
make all CONFIG=configs/full.yaml
```

Or run each stage individually:

```bash
make data  CONFIG=configs/full.yaml   # Download and prepare LibriSpeech 960h
make train CONFIG=configs/full.yaml   # Train all experiment configurations
make eval  CONFIG=configs/full.yaml   # Evaluate on dev and test splits
make report CONFIG=configs/full.yaml  # Generate evaluation report
```

The data pipeline downloads from [OpenSLR](https://www.openslr.org/resources/12/) and verifies checksums before extracting.

## Configuration

All hyperparameters, experiment definitions, and dataset settings are specified in YAML configuration files under `configs/`.

- **`configs/full.yaml`**: Full LibriSpeech 960h configuration with all six experiments, 50 training epochs, and complete evaluation with significance testing.

Key configuration sections:

- `dataset`: Data source, splits, and download URLs
- `audio`: Feature extraction parameters (sample rate, FFT, mel bins)
- `training`: Optimizer, scheduler, batch size, EMA, and reproducibility settings
- `specaugment`: Curriculum and fixed SpecAugment masking parameters
- `experiments`: Per-experiment model architecture, self-conditioning, augmentation, and decoding settings
- `evaluation`: Bootstrap significance testing and metric computation

## Project Structure

```
configs/          # YAML experiment configurations
scripts/          # Entry-point scripts (prepare_data, train, evaluate, report)
src/asr/          # Core library
  config.py       # Configuration loading
  data.py         # Dataset preparation and loading
  decode.py       # CTC greedy and beam search decoding
  metrics.py      # WER, CER, RTF, bootstrap significance
  models.py       # DeepSpeech2, Conformer, self-conditioned Conformer
  reporting.py    # Report generation
  reproducibility.py  # Seeding and deterministic settings
  text.py         # Text normalization
  tokenizer.py    # SentencePiece tokenizer
  training.py     # Training loop with EMA and curriculum scheduling
Makefile          # Build and run targets
requirements.txt  # Python dependencies
```

## License

This project is provided for research purposes.
