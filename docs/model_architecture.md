# chimGrinder architecture

chimGrinder scores chimeric junctions from a short nucleotide window. Code:
`models/rna_mlm_model.py` and `models/chimgrinder.py`.

## Network

| Item | Value |
|------|--------|
| Layers | 6 alternating Hyena / Attention (`H-A-H-A-H-A`) |
| Hidden size | 768 |
| Attention heads | 12 |
| Hyena kernels | 3, 7, 15 (parallel gated filters) |
| Pooling | mean over tokens |
| Head | two-layer MLP → 2-class logits |
| Parameters | ~103M (fine-tuned filter) |

## Input

- Fine-tuning / inference: **100 nt** (50 + 50 around the breakpoint)
- Junction marker: token **`H`** (id 5) inserted at the breakpoint → 101 tokens
- Vocab: A, T, C, G, N, H

```python
from models.chimgrinder import load_chimgrinder, encode_junction_window
model = load_chimgrinder()
score = model.predict_proba(encode_junction_window("A"*50 + "T"*50))
```

## Training summary

- Pretraining: masked language modeling (MLM)
- Fine-tuning: nnPU (class prior π = 0.01)
- Checkpoint used for inference: fine-tuned **best** (validation F1)

Weights: [`../models/WEIGHTS.md`](../models/WEIGHTS.md).
