"""Vercel Python entrypoint (Flask) for IAM Handwritten Word Image Retrieval."""

import base64
import io
import os
from typing import Optional

from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image

from src.lite_engine import LiteRetrievalEngine


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.environ.get("GALLERY_DIR", os.path.join(BASE_DIR, "demo_assets"))

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
_ENGINE: Optional[LiteRetrievalEngine] = None


def get_engine() -> LiteRetrievalEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = LiteRetrievalEngine(ASSETS_DIR)
    return _ENGINE


def _attach_image_urls(matches):
    for m in matches:
        m["image_url"] = f"/assets/{m['image_rel_path']}"
    return matches


@app.get("/")
def home():
    engine = get_engine()
    phoc_dims = int(engine.gallery_phoc_norm.shape[1])
    return render_template(
        "index.html",
        gallery_count=len(engine.gallery_meta["items"]),
        gallery_mode=engine.gallery_meta.get("mode", "demo"),
        phoc_dims=phoc_dims,
    )


@app.get("/api/health")
def health():
    engine = get_engine()
    return jsonify(
        {
            "status": "ok",
            "gallery_count": len(engine.gallery_meta["items"]),
            "phoc_dims": int(engine.gallery_phoc_norm.shape[1]),
        }
    )


@app.get("/assets/<path:filename>")
def serve_asset(filename: str):
    return send_from_directory(ASSETS_DIR, filename)


@app.post("/api/search-text")
def api_search_text():
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    top_k = max(1, min(20, int(data.get("top_k", 5))))
    dedup = bool(data.get("deduplicate", True))
    if not query:
        return jsonify({"error": "Query text cannot be empty."}), 400
    try:
        matches = get_engine().search_by_text(query, top_k=top_k, deduplicate=dedup)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"query": query, "matches": _attach_image_urls(matches)})


@app.post("/api/search-image")
def api_search_image():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided under field 'image'."}), 400
    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    top_k = max(1, min(20, int(request.form.get("top_k", 5))))
    is_photo = request.form.get("is_photo", "true").lower() == "true"
    dedup = request.form.get("deduplicate", "true").lower() == "true"

    try:
        pil_img = Image.open(file.stream)
        resp = get_engine().search_by_image(
            pil_img, top_k=top_k, is_photo=is_photo, deduplicate=dedup
        )
    except Exception as exc:
        return jsonify({"error": f"Failed to process image: {exc}"}), 400

    buf = io.BytesIO()
    Image.fromarray(resp["preprocessed_gray_u8"]).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return jsonify(
        {
            "matches": _attach_image_urls(resp["matches"]),
            "preprocessed_data_url": f"data:image/png;base64,{b64}",
            "fg_density": resp["fg_density"],
            "aspect_ratio": resp["aspect_ratio"],
            "top_predicted_chars": resp["top_predicted_chars"],
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
