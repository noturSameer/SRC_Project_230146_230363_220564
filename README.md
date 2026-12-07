# ASM — Skin Cancer Detection
Educational research prototype; not a medical diagnosis. Binary dermoscopic image classification, U-Net segmentation, MobileNetV2 Full and Grad-CAM. The notebook preserves recorded training outputs. The exported model files are included in models/. Datasets are not included. The notebook is an earlier run, not the provenance of the final weights.

## Run
1. The final export is already extracted into models/.
2. Use a compatible Python environment; `pip install -r requirements.txt`. TensorFlow version follows the notebook; other dependencies must be pinned after testing.
3. `python src/app.py` starts the local Gradio interface. Upload a public de-identified dermoscopic image.
4. `python benchmarks/run.py --images data/sample --runs 30 --workers 1 2 4 8` runs local inference load levels and a final single-worker recovery phase. Supply public test images in `data/sample`. This measures process RSS, not GPU memory, and local processing, not network latency. Stop if memory becomes unsafe. Record crashes separately and preserve logs. Increase load cautiously if no breaking point is observed; do not claim one without evidence.
5. `python -m unittest discover -s tests` runs preprocessing tests.

## Architecture
Gradio -> Analyzer -> RGB decoding -> hair removal (256 and 512) -> U-Net mask -> crop/fallback for visualization; full preprocessed frame -> MobileNetV2 Full -> two validation-selected thresholds -> Grad-CAM -> display. No database or consent-based retention is implemented in this MVP. Dataset expansion is deferred. The corrected inference route uses the full 256-pixel preprocessed frame, JPEG round-trip and TensorFlow resize to 224; Grad-CAM uses the same input.

## Evidence
`results/classification.csv` copies the final export CSV, not raw prediction telemetry. Benchmark scripts are prepared but not executed here. Save actual CSVs and environment details before submission. Keep failed runs. Use a real Git repository with authentic team commits and tag `final` only when ready.
