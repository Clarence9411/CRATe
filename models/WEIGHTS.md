# Model weights

Default inference file: `models/chimgrinder_finetuned_best.pt`

Large `.pt` files are not stored in git. They are published on
[GitHub Releases v0.1.0](https://github.com/Clarence9411/CRATe/releases/tag/v0.1.0)
and downloaded automatically when you call `load_chimgrinder()`.

## Download

```python
from models.chimgrinder import load_chimgrinder
model = load_chimgrinder()  # fetches default weights if missing
```

```python
from models.download_weights import download_weight
download_weight("chimgrinder_finetuned_best.pt")
download_weight("chimgrinder_mlm_final_6layer.pt")  # optional MLM slice
```

```bash
python -c "from models.download_weights import download_weight; download_weight('chimgrinder_finetuned_best.pt')"
```

## Release assets

| File | Role |
|------|------|
| `chimgrinder_finetuned_best.pt` | Default chimGrinder filter |
| `chimgrinder_mlm_final_6layer.pt` | Optional MLM final (6-layer) |

## Upload new assets (maintainers)

```bash
gh release upload v0.1.0 models/chimgrinder_finetuned_best.pt --clobber
# or create a new tag:
# gh release create v0.1.1 models/*.pt --title "..." --notes "..."
```

Do not publish intermediate `checkpoint_epoch_*.pt` dumps.
