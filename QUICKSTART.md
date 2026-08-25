# Quick Start

## 1. Install

```bash
git clone https://github.com/Clarence9411/CRATe.git
cd CRATe
pip install -r requirements.txt
pip install -e .
```

## 2. Score one junction window

```bash
python examples/basic_detection.py
```

```python
from models.chimgrinder import load_chimgrinder, encode_junction_window

model = load_chimgrinder()
seq = "ATCGATCGAT" * 5 + "GCTAGCTAGC" * 5  # 100 nt
print(float(model.predict_proba(encode_junction_window(seq))))
```

## 3. Run on FASTQ

```bash
python scripts/run_crate.py \
  -i sample_R1.fq.gz sample_R2.fq.gz \
  -r /path/to/STAR_index \
  -g /path/to/genome.fa \
  --gtf /path/to/genes.gtf \
  -o results/sample1
```

```bash
python scripts/run_crate.py --help
```
