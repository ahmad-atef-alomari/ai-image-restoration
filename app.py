"""Portable implementation of the original two-button Gradio workflow."""
import gradio as gr
from restoration import Restorer, ROOT, save_results

engine = Restorer()

def run_mode(image, *, face):
    if image is None:
        raise gr.Error("Upload an image first.")
    try:
        outputs = engine.run(image, enhance_faces=face, super_resolution=not face)
        files = save_results(outputs, ROOT / "results")
        label = "face_enhanced" if face else "restored_x4"
        return outputs[label], str(files[label])
    except Exception as exc:
        raise gr.Error(f"Restoration failed: {exc}") from exc

def run_sr(image):
    return run_mode(image, face=False)

def run_face(image):
    return run_mode(image, face=True)

with gr.Blocks(title="Image Restoration Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Image Restoration Demo\nReal-ESRGAN ×4 and GFPGAN face enhancement.")
    with gr.Row():
        inp = gr.Image(type="pil", label="Upload Image", sources=["upload"])
        out_sr = gr.Image(type="pil", label="Super-Resolution ×4")
        out_face = gr.Image(type="pil", label="GFPGAN Face Enhancement ×2")
    with gr.Row():
        btn_sr = gr.Button("Run Super-Resolution", variant="primary")
        btn_face = gr.Button("Run Face Enhancement", variant="primary")
    with gr.Row():
        file_sr = gr.File(label="Download SR result")
        file_face = gr.File(label="Download face result")
    btn_sr.click(run_sr, inp, [out_sr, file_sr], concurrency_limit=1)
    btn_face.click(run_face, inp, [out_face, file_face], concurrency_limit=1)
    gr.Markdown("Local-only by default. Photos may acquire plausible but inaccurate detail; do not use as forensic evidence. Maximum input: 1.5 megapixels.")

if __name__ == "__main__":
    (ROOT / "results").mkdir(exist_ok=True)
    demo.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", share=False, allowed_paths=[str(ROOT / "results")])
