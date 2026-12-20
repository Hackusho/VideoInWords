# VideoInWords

**Applied multimodal AI research | Image captioning, model fine-tuning, video understanding**

VideoInWords explores how image-captioning models can turn sampled video frames into natural-language descriptions. The notebook combines a BLIP fine-tuning experiment with a frame-by-frame inference pipeline for comparing a pretrained model with a fine-tuned model.

## Start here

- [Research and implementation notebook](VideoInWords.ipynb)
- [License](LICENSE)

## Run the lightweight verification

The deterministic manifest utility is a new, independently testable addition to the historical notebook. It validates JSONL annotations using the notebook's `image/key` and `IIW` fields, groups identical image keys, and produces a seeded train/validation key manifest. It does not load images or models, train, download data, or modify the original notebook. Near-duplicate images with different keys are not detected.

```sh
python -m unittest discover -s tests -v
python prepare_manifest.py examples/synthetic_annotations.jsonl demo_manifest.json --seed 42
```

Python standard library only. The included annotations are fictional. Seven tests passed locally on Python 3.13.5 on December 20, 2026. The demo uses five synthetic annotations and four distinct image keys; three train groups and one validation group with no shared keys. Existing output files are never overwritten. This validates the helper, not the model or the original notebook. To reproduce training, integrate the manifest into the notebook and obtain licensed data and weights separately.

## Architecture

```mermaid
flowchart LR
    A[ImageInWords annotations and images] --> B[Dataset preparation]
    B --> C[BLIP fine-tuning]
    D[Pretrained BLIP] --> E[Model selection]
    C --> E
    F[Input video] --> G[OpenCV frame sampling]
    G --> H[Frame captioning]
    E --> H
    H --> I[Caption cleanup and aggregation]
```

## Engineering highlights

- Hugging Face Datasets preprocessing and train/validation splitting.
- BLIP conditional generation using PyTorch and Transformers.
- Trainer-based fine-tuning on ImageInWords captions.
- OpenCV frame extraction, model selection, generation and caption aggregation.
- Comparison workflow for pretrained and fine-tuned BLIP checkpoints.

## Reproduction

This is a research notebook, not a packaged application. Open it in Jupyter or Google Colab; obtain the ImageInWords annotations and images under their applicable terms, update the dataset/video/checkpoint paths, and configure a compatible PyTorch/Transformers environment. Training uses mixed precision in the notebook and is intended for compatible GPU hardware. Run the training cells before selecting a fine-tuned checkpoint for inference.

The repository does not bundle the dataset, trained weights, or example videos. Dependency versions and paths still need normalization for a reproducible run.

## Evaluation and limitations

The notebook provides a baseline-versus-fine-tuned comparison workflow. No independently reproduced quantitative improvement is claimed here. Frame sampling is not a temporal video model; captions can miss motion, context and events between frames.

Next steps: pin dependencies, integrate the deterministic manifest into training, add captioning metrics and held-out comparisons, separate training/inference into modules, and provide a licensed demo asset.

**Status:** Research prototype; source inspected, end-to-end runtime not independently verified.
