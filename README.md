# CRATe: Chimeric RNAs of All Types

[![License: GPL v2](https://img.shields.io/badge/License-GPLv2-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

CRATe detects chimeric RNAs (chimRNAs / fusion transcripts) from RNA-seq. It nominates candidate junctions with STAR, then scores each junction with **chimGrinder** from the local sequence around the breakpoint. Weights are downloaded automatically on first use.

## Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0
- STAR **v2.7.11b** (for the full pipeline)
- Reference genome FASTA + STAR index + GTF (human analyses in the study used **GRCh37**)

## Install

```bash
git clone https://github.com/Clarence9411/CRATe.git
cd CRATe
pip install -r requirements.txt
pip install -e .
```

Or with conda:

```bash
conda env create -f environment.yml
conda activate crate
pip install -e .
```

## Quick example (score a junction)

A fine-tuned checkpoint is fetched from [Releases](https://github.com/Clarence9411/CRATe/releases) into `models/` if it is not already present.

```bash
python examples/basic_detection.py
```

```python
from models.chimgrinder import load_chimgrinder, encode_junction_window

model = load_chimgrinder()  # auto-download default weights if needed

# 100 nt window: 50 nt upstream + 50 nt downstream of the breakpoint
window = "A" * 50 + "T" * 50
proba = float(model.predict_proba(encode_junction_window(window)))
print(proba)
```

## Run the RNA-seq pipeline

### Single sample (paired-end)

```bash
python scripts/run_crate.py \
  -i sample_R1.fastq.gz sample_R2.fastq.gz \
  -r /path/to/STAR_index \
  -g /path/to/genome.fa \
  --gtf /path/to/annotation.gtf \
  -o results/sample1 \
  -t 8
```

### Single sample (single-end)

```bash
python scripts/run_crate.py \
  -i sample.fastq.gz \
  -r /path/to/STAR_index \
  -g /path/to/genome.fa \
  --gtf /path/to/annotation.gtf \
  -o results/sample1
```

### Batch mode

```bash
python scripts/batch_crate.py \
  -i /path/to/fastq_dir \
  -o /path/to/results \
  --species human_grch37
```

Edit the genome paths in `scripts/batch_crate.py` (`GENOME_REFS`) before using `--species`, or pass `--custom-refs --star ... --genome ... --gtf ...`.

### Useful flags

| Flag | Meaning |
|------|---------|
| `--model PATH` | Custom chimGrinder `.pt` (default: auto-resolved under `models/`) |
| `--no-ml` | Skip chimGrinder filtering |
| `--dutp` | Strand-specific (dUTP) libraries |
| `--fast` | Breakpoint detection only |
| `-t N` | Threads (default: 8) |

```bash
python scripts/run_crate.py --help
```

More examples: [`docs/pipeline_usage.md`](docs/pipeline_usage.md), [`QUICKSTART.md`](QUICKSTART.md).

## Project layout

```
CRATe/
├── models/          # chimGrinder + weight download helpers
├── scripts/         # run_crate.py, batch_crate.py, crate_core.py
├── examples/        # basic_detection.py
└── docs/            # installation, architecture, pipeline usage
```

## Weights

Default filter weights: `chimgrinder_finetuned_best.pt`  
Release page: https://github.com/Clarence9411/CRATe/releases/tag/v0.1.0  

```python
from models.download_weights import download_weight
download_weight("chimgrinder_finetuned_best.pt")
```

See [`models/WEIGHTS.md`](models/WEIGHTS.md).

## License

GNU GPL v2 — see [`LICENSE`](LICENSE).

## Data

Study sequencing data: Genome Sequence Archive **PRJCA071497** (https://ngdc.cncb.ac.cn/).
