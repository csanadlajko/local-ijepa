# Local I-JEPA

Instance-level classification on COCO. An I-JEPA backbone learns local representations from bounding-box masks. A fine-tuning head then places the 80 classes and 12 super-categories in Euclidean, hyperbolic, or spherical space.

Training has two stages. Pretraining builds the representation with a student, a teacher, and a predictor. Fine-tuning classifies each block from its CLS vector. The geometry is selected with `--geometry`: `euclidean`, `hyperbolic`, or `spheric`.

## Layout

- `local_jepa.py` — entry point
- `src/models/` — ViT backbone, predictor, and the three fine-tuning heads
- `src/train/train_local_jepa.py` — COCO pretraining and block classification
- `src/data_preprocess/coco/` — COCO loading
- `src/utils/` — masking, positional encoding, EMA, checkpoints
- `src/parser/parser.py` — arguments

```bash
python local_jepa.py --dataset coco --geometry euclidean
```

Pretrained checkpoints: [csanadl/local-ijepa-geometry](https://huggingface.co/csanadl/local-ijepa-geometry).

## Results

One run, 40 epochs. Evaluation uses a held-out 20% of the COCO training images. Top-1 is close in all three spaces. Spherical space is slightly ahead at top-1 (30.3%). Hyperbolic space leads from top-2 through top-5 (66.4% at top-5, against 63.3% Euclidean and 64.5% spherical).

![Top-k accuracy on the held-out COCO split](assets/topk_accuracy.png)
