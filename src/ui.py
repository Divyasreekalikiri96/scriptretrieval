"""Stage 8: Beginner-friendly interactive UI (ipywidgets for Colab + optional Gradio)."""

import io
from typing import List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.retrieval import HandwrittenRetrievalSystem, ImageSearchResponse, RetrievalMatch


def render_matches_figure(
    matches: Sequence[RetrievalMatch],
    title: str,
    query_image: Optional[np.ndarray] = None,
    preprocessed_image: Optional[np.ndarray] = None,
) -> plt.Figure:
    """Render retrieved IAM handwritten word images with labels and cosine similarity scores."""
    n = len(matches)
    cols = max(1, min(5, n))
    rows = int(np.ceil(max(1, n) / cols))
    extra_row = 1 if (query_image is not None or preprocessed_image is not None) else 0

    fig = plt.figure(figsize=(3.2 * cols, 2.6 * (rows + extra_row)))

    if extra_row:
        if query_image is not None and preprocessed_image is not None:
            ax1 = plt.subplot(rows + 1, 2, 1)
            ax1.imshow(query_image, cmap="gray" if query_image.ndim == 2 else None)
            ax1.set_title("Uploaded Photo", fontsize=11, fontweight="bold")
            ax1.axis("off")

            ax2 = plt.subplot(rows + 1, 2, 2)
            ax2.imshow(preprocessed_image, cmap="gray", vmin=0, vmax=1)
            ax2.set_title("Normalized Input (48x160)", fontsize=11, fontweight="bold")
            ax2.axis("off")
        else:
            img_show = query_image if query_image is not None else preprocessed_image
            ax = plt.subplot(rows + 1, 1, 1)
            ax.imshow(img_show, cmap="gray" if img_show.ndim == 2 else None)
            ax.set_title("Query Input", fontsize=11, fontweight="bold")
            ax.axis("off")

    offset = cols * extra_row
    for i, m in enumerate(matches):
        ax = plt.subplot(rows + extra_row, cols, offset + i + 1)
        try:
            with Image.open(m.image_path) as img:
                ax.imshow(img.convert("L"), cmap="gray")
        except Exception:
            ax.text(0.5, 0.5, "Image\nUnavailable", ha="center", va="center")
        ax.set_title(
            f"#{m.rank}: {m.transcription}\nSim: {m.similarity:.3f}",
            fontsize=10,
        )
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


def matches_to_rows(matches: Sequence[RetrievalMatch]) -> List[List[Union[int, str]]]:
    """Convert RetrievalMatch list into beginner-friendly table rows."""
    return [
        [m.rank, m.transcription, m.word_id, f"{m.similarity:.4f}"]
        for m in matches
    ]


def launch_ipywidgets_ui(system: HandwrittenRetrievalSystem) -> None:
    """Launch an interactive two-tab Colab/Jupyter widget UI (Option 1: Text, Option 2: Image)."""
    import ipywidgets as widgets
    from IPython.display import clear_output, display

    # --- Option 1: Typed Text Search ---
    text_input = widgets.Text(
        value="hello",
        placeholder="Type an English word (e.g., hello, london, government)...",
        description="Word:",
        layout=widgets.Layout(width="360px"),
    )
    text_topk = widgets.Dropdown(
        options=[5, 10],
        value=5,
        description="Top K:",
        layout=widgets.Layout(width="160px"),
    )
    text_dedup = widgets.Checkbox(value=True, description="Unique words only")
    text_btn = widgets.Button(description="Search by Text", button_style="primary", icon="search")
    text_out = widgets.Output()

    def _on_text_search(_):
        with text_out:
            clear_output(wait=True)
            q = text_input.value.strip()
            if not q:
                print("Please enter a word to search.")
                return
            matches = system.search_by_text(
                q, top_k=int(text_topk.value), deduplicate_words=bool(text_dedup.value)
            )
            print(f"Method A (Typed Text) results for: '{q}'")
            for m in matches:
                print(f"  Rank {m.rank:2d} | {m.transcription:18s} | ID: {m.word_id:15s} | Sim: {m.similarity:.4f}")
            fig = render_matches_figure(matches, title=f"Typed Text Search: '{q}'")
            plt.show()
            plt.close(fig)

    text_btn.on_click(_on_text_search)
    tab1 = widgets.VBox(
        [
            widgets.HTML("<b>Option 1: Search using Typed Text (PHOC Cosine Retrieval)</b>"),
            widgets.HBox([text_input, text_topk, text_dedup, text_btn]),
            text_out,
        ]
    )

    # --- Option 2: Handwritten Image Upload Search ---
    file_upload = widgets.FileUpload(
        accept=".png,.jpg,.jpeg,.bmp,.webp",
        multiple=False,
        description="Upload Photo",
    )
    img_topk = widgets.Dropdown(
        options=[5, 10],
        value=5,
        description="Top K:",
        layout=widgets.Layout(width="160px"),
    )
    img_dedup = widgets.Checkbox(value=True, description="Unique words only")
    img_is_photo = widgets.Checkbox(value=True, description="Phone photo cleanup")
    img_btn = widgets.Button(description="Search by Image", button_style="success", icon="search")
    img_out = widgets.Output()

    def _extract_uploaded_bytes(upload_widget) -> Optional[bytes]:
        val = upload_widget.value
        if not val:
            return None
        if isinstance(val, dict):
            first = next(iter(val.values()))
            return first["content"]
        if isinstance(val, (tuple, list)):
            return val[0]["content"]
        return None

    def _on_image_search(_):
        with img_out:
            clear_output(wait=True)
            raw_bytes = _extract_uploaded_bytes(file_upload)
            if raw_bytes is None:
                print("Please upload a handwritten word image first.")
                return
            pil_img = Image.open(io.BytesIO(raw_bytes))
            resp: ImageSearchResponse = system.search_by_image(
                pil_img,
                top_k=int(img_topk.value),
                is_photo=bool(img_is_photo.value),
                deduplicate_words=bool(img_dedup.value),
            )
            print("Method B (Handwritten Image Search - zero transcription input used)")
            print("Top predicted level-1 characters:", ", ".join(resp.top_predicted_chars))
            for m in resp.matches:
                print(f"  Rank {m.rank:2d} | {m.transcription:18s} | ID: {m.word_id:15s} | Sim: {m.similarity:.4f}")
            fig = render_matches_figure(
                resp.matches,
                title="Handwritten Image Retrieval Results",
                query_image=np.array(pil_img.convert("RGB")),
                preprocessed_image=resp.preprocessed.gray_norm,
            )
            plt.show()
            plt.close(fig)

    img_btn.on_click(_on_image_search)
    tab2 = widgets.VBox(
        [
            widgets.HTML("<b>Option 2: Search using Uploaded Handwritten Photograph (Visual -> PHOC)</b>"),
            widgets.HBox([file_upload, img_topk, img_dedup, img_is_photo, img_btn]),
            img_out,
        ]
    )

    tabs = widgets.Tab(children=[tab1, tab2])
    tabs.set_title(0, "Option 1: Typed Text")
    tabs.set_title(1, "Option 2: Handwritten Image")
    display(tabs)


def launch_gradio_ui(system: HandwrittenRetrievalSystem, share: bool = False):
    """Optional Gradio web interface for Colab or local browser use."""
    import gradio as gr

    def _search_text(query: str, top_k: int, dedup: bool):
        matches = system.search_by_text(query, top_k=int(top_k), deduplicate_words=dedup)
        gallery = [(m.image_path, f"#{m.rank} {m.transcription} ({m.similarity:.3f})") for m in matches]
        return gallery, matches_to_rows(matches)

    def _search_image(image: np.ndarray, top_k: int, dedup: bool, is_photo: bool):
        if image is None:
            return None, "", [], []
        resp = system.search_by_image(
            image, top_k=int(top_k), is_photo=is_photo, deduplicate_words=dedup
        )
        norm_vis = (resp.preprocessed.gray_norm * 255).astype(np.uint8)
        gallery = [
            (m.image_path, f"#{m.rank} {m.transcription} ({m.similarity:.3f})")
            for m in resp.matches
        ]
        summary = "Top predicted characters: " + ", ".join(resp.top_predicted_chars)
        return norm_vis, summary, gallery, matches_to_rows(resp.matches)

    with gr.Blocks(title="IAM Handwritten Word Image Retrieval") as demo:
        gr.Markdown("# IAM Handwritten Word Image Retrieval (PHOC + Classical ML)")
        with gr.Tab("Option 1: Search by Typed Text"):
            txt = gr.Textbox(label="Enter Word", value="hello")
            with gr.Row():
                tk1 = gr.Radio([5, 10], value=5, label="Top K")
                dd1 = gr.Checkbox(value=True, label="Unique Words Only")
            b1 = gr.Button("Search Text", variant="primary")
            gal1 = gr.Gallery(label="Retrieved IAM Word Images", columns=5)
            tbl1 = gr.Dataframe(headers=["Rank", "Word", "Word ID", "Similarity"])
            b1.click(_search_text, inputs=[txt, tk1, dd1], outputs=[gal1, tbl1])

        with gr.Tab("Option 2: Search by Handwritten Image"):
            inp_img = gr.Image(label="Upload Handwritten Word Photo", type="numpy")
            with gr.Row():
                tk2 = gr.Radio([5, 10], value=5, label="Top K")
                dd2 = gr.Checkbox(value=True, label="Unique Words Only")
                ph2 = gr.Checkbox(value=True, label="Phone Photo Background Cleanup")
            b2 = gr.Button("Search Image", variant="primary")
            prep_out = gr.Image(label="Preprocessed Normalized Word (48x160)")
            char_info = gr.Textbox(label="Predicted Level-1 Character Activations")
            gal2 = gr.Gallery(label="Retrieved IAM Word Images", columns=5)
            tbl2 = gr.Dataframe(headers=["Rank", "Word", "Word ID", "Similarity"])
            b2.click(
                _search_image,
                inputs=[inp_img, tk2, dd2, ph2],
                outputs=[prep_out, char_info, gal2, tbl2],
            )

    demo.launch(share=share)
    return demo
