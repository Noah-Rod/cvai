# API reference

Base URL: `http://localhost:8000`. Interactive docs: `/docs` and `/redoc`.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | API and active model status |
| GET | `/classes` | 36 class labels, suits and ranks |
| POST | `/predict` | One image to its highest-scoring card |
| POST | `/predict/annotated` | JPEG labeled with the top prediction |

`POST /predict` accepts multipart field `file`. The default template backend locates one card,
rectifies it, and compares it with all 36 reference crops. It returns a similarity score for the
best match:

```json
{
  "model": "template-matcher",
  "image_width": 360,
  "image_height": 568,
  "inference_ms": 42.1,
  "prediction": {
    "card": "rosen_6",
    "display_name": "Rosen 6",
    "similarity": 0.94
  }
}
```

Similarity is a ranking score, not a calibrated probability. A photo with no detectable card or
more than one card returns HTTP 422. Tight card crops and wider photos with one visible card are
supported. The explicit YOLO backend returns `confidence` instead.

| Setting | Default | Meaning |
|---|---|---|
| `JASS_MODEL_BACKEND` | `template` | `template` compares reference crops; `auto` prefers complete templates, then YOLO weights; `yolo` requires weights; `dummy` uses a test detector |
| `JASS_TEMPLATE_DIR` | `data/cards` | Directory containing `<label>.png` reference crops for all 36 cards |
| `JASS_MODEL_PATH` | `models/best.pt` | YOLO model path (used by `auto` fallback or `yolo`) |
| `JASS_DEVICE` | `cpu` | Inference device (`cpu`, `0`, or `mps`) |
| `JASS_IMG_SIZE` | `224` | Inference size, aligned with classifier training |
| `JASS_MAX_UPLOAD_MB` | `10` | Maximum uploaded image size |
