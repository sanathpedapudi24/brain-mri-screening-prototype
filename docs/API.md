# API

The local development API is served at `http://127.0.0.1:8000`.

## `GET /api/health`

Returns service and model availability:

```json
{"status":"ok","model_loaded":false}
```

## `POST /api/analyze`

Multipart form field `file`; accepts JPEG, PNG, or WebP up to 10 MiB.

Successful response:

```json
{
  "prediction": "tumor",
  "confidence": 0.82,
  "class_probabilities": {"no_tumor": 0.18, "tumor": 0.82},
  "heatmap_data_url": "data:image/png;base64,...",
  "summary": "The model flagged this image for review.",
  "disclaimer": "Research screening aid only; not a diagnosis."
}
```

Errors use JSON `detail`: `400` for unreadable/unsupported or excessively large-dimension images, `413` for oversized input, `503` when model weights or matching class labels are not configured, and `500` for inference failures. Confidence is a model score and may not be calibrated as a probability.
