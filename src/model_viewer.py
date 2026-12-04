"""Local copy of Google's <model-viewer> web component, shared by the Gradio apps (src/app.py, app/sdg_app.py)."""
from src.vendor import VENDOR_DIR, fetch

MV_URL = "https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js"  # versioned URL: content is fixed
MV_SHA256 = "774edda21e1be2a0934e460ca5943af1fe3f88da130a9f98bd6a9d611576cacf"
MV_PATH = VENDOR_DIR / "model-viewer.min.js"


def ensure_model_viewer(timeout: float = 30) -> None:
    """Download model-viewer once into data/_vendor/ (checked against MV_SHA256); later runs use the local copy."""
    fetch(MV_URL, MV_SHA256, MV_PATH, timeout)
