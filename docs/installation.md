# Installation

## Requirements

- Python 3.9+
- PyTorch 2.x
- STAR v2.7.11b (full pipeline)
- Genome FASTA, STAR index, and GTF (study analyses used GRCh37)

## Install CRATe

```bash
git clone https://github.com/Clarence9411/CRATe.git
cd CRATe
pip install -r requirements.txt
pip install -e .
```

```bash
conda env create -f environment.yml
conda activate crate
pip install -e .
```

## Verify

```bash
python examples/basic_detection.py
```

```python
from models.chimgrinder import load_chimgrinder, encode_junction_window
model = load_chimgrinder()
print(float(model.predict_proba(encode_junction_window("A"*50 + "T"*50))))
```

## Pipeline

```bash
python scripts/run_crate.py \
  -i R1.fq.gz R2.fq.gz \
  -r /path/to/STAR_index \
  -g /path/to/genome.fa \
  --gtf /path/to/annotation.gtf \
  -o results/sample1
```

See [`pipeline_usage.md`](pipeline_usage.md) and the main [`README.md`](../README.md).

Issues: https://github.com/Clarence9411/CRATe/issues
