# Guardrail Damage Inspection Tool

This repository is a cleaned project showcase for a guardrail damage detection task.

It presents a compact but complete workflow:

- manual image screening and annotation
- single-class object detection training with MMYOLO and YOLOv8-s
- reusable image inference for project demonstration

## Project summary

The original project focused on guardrail damage detection in inspection images. The workflow covered image screening, Labelme annotation, COCO conversion, train/val/test split, MMYOLO training, result comparison, and final model selection.

Although the object class here is guardrail damage, the transferable value is the anomaly-recognition pipeline itself. The same workflow can be adapted to manufacturing inspection, equipment quality risk recognition, component damage detection, and similar visual inspection tasks.

## Dataset and training

- Class name: `guardrail_damage`
- Annotated images: `592`
- Bounding boxes: `713`
- Split: `474 / 59 / 59`
- Framework: `MMYOLO 0.6.0`
- Base model: `YOLOv8-s`
- Training environment: `PyTorch 2.0.1 + CUDA 11.8`

## Main results

- Best checkpoint epoch: `265`
- Best overall `mAP`: `0.2740`
- `mAP50`: `0.5500`
- `mAP75`: `0.2670`

The final 400th epoch was not chosen as the main model because its overall `mAP` and `mAP75` were lower than epoch 265, even though `mAP50` was slightly higher.

## Repository structure

- `assets/`: sample prediction image
- `configs/`: final training config
- `docs/`: project summary
- `scripts/`: inference script
- `weights/`: best checkpoint

## Quick start

This repository stores the demo script, config, image, and best checkpoint. It still depends on a local MMYOLO installation.

Set your local MMYOLO path first:

```powershell
$env:MMYOLO_ROOT="D:\\mmyolo_work\\mmyolo"
```

Then run:

```powershell
conda run -n mmyolo python scripts/predict.py `
  --input "assets\\School_AI_competition1042.jpeg" `
  --output-dir "runs" `
  --score-thr 0.15
```

You can also pass the path directly:

```powershell
conda run -n mmyolo python scripts/predict.py `
  --input "assets\\School_AI_competition1042.jpeg" `
  --output-dir "runs" `
  --mmyolo-root "D:\\mmyolo_work\\mmyolo"
```

## Notes

- This repository is intended for portfolio and project demonstration use.
- The included checkpoint is the best competition model selected after training comparison.
- If you publish this repository publicly, consider moving the weight file to a release or cloud drive later to keep cloning lightweight.
