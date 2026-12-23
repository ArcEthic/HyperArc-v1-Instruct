# Deployment

A finished run writes `hyperarc_v1_export/` (approved) or `hyperarc_v1_research_export/` (not approved).

```bash
cd runs/default/hyperarc_v1_research_export
python validate_export.py
HYPERARC_API_TOKEN="$(openssl rand -hex 32)" python serve.py --api --port 8000
```

Routes: `/health`, `/readyz`, `/metrics`, `/generate`, `/generate_json`, `/generate_batch`, `/generate_stream`, `/jobs`.
Inference needs a GPU. Each export includes a `Dockerfile`; check that the PyTorch build matches your driver.
Do not serve research bundles to users. Use TLS, rate limiting and secret storage in front of the API.
