# vision-eval-tools

Utilities for vision model inference, dataset conversion, and evaluation/visualization.

## Structure
- `inference/`: batch API inference
- `eval/`: sample comparison and visualization
- `format/`: LabelMe ↔ COCO utilities
- `data/`: dataset merge and split helpers
- `labeling/`: label refinement helpers
- `pp_layout/`: layout evaluation scripts

## Install
```bash
pip install -r requirements.txt
```

## Usage

### Batch inference
```bash
python inference/process_images.py   --api-url http://localhost:8000/WebStruct   --input-dir data/images   --output-dir data/pred
```

### Compare predictions vs labels
```bash
python eval/sample_comparison.py   --train-dir data/labelme_gt   --pred-dir data/labelme_pred   --output-dir data/compare_out
```

### LabelMe to COCO
```bash
python format/labelme_to_coco.py
```

### Merge datasets
```bash
python data/merge_training_data.py
```

### Inner shrink labels (table layout)
```bash
python labeling/inner_shrink_labels.py   --imgs-dir data/images   --save-dir data/labels_out   --texts-save-dir data/text_det_cache   --skip-no-json
```

### pp_layout tools
```bash
python pp_layout/calc_acc_by_page.py   --url http://localhost:8000/Layout   --compare-class Text   --eval-json-dir data/dataset_a   --eval-json-dir data/dataset_b
```

## Notes
- `pp_layout/` scripts expect additional helper modules that are not included here (e.g., `tools_common.py`, `A1_get_pdf_text_span_bboxes.py`).
  If you have those utilities, place them under `pp_layout/tools_test/` and `pp_layout/` respectively.
- All internal endpoints/paths were replaced with placeholders. Configure via CLI or environment variables.
