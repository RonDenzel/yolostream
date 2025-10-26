import gradio as gr
from PIL import Image
import numpy as np
import torch
from ultralytics import YOLO

# ---- Config ----
DEFAULT_WEIGHTS = "train27/weights/best.pt"  # put your trained weights here (e.g., "runs/detect/train/weights/best.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Cache models so we don't reload on every call
_models = {}

def get_model(weights_path: str, task: str):
    key = (weights_path, task)
    if key not in _models:
        model = YOLO(weights_path)
        # If you trained a segmentation model, set task='segment' below when calling predict
        _models[key] = model.to(DEVICE)
    return _models[key]

def infer(image: np.ndarray, weights_path: str, task: str, conf: float):
    if image is None:
        return None, "Please upload an image."

    model = get_model(weights_path or DEFAULT_WEIGHTS, task)
    # YOLOv8 automatically handles detect vs segment based on weights; we pass task hint via mode=
    # For segmentation-trained weights, use mode='segment'; for detection-trained, 'predict'
    mode = "segment" if task == "segment" else "predict"

    # Run inference
    results = model(image, conf=conf, verbose=False, mode=mode)

    # Visualize first result
    plotted = results[0].plot()  # returns BGR np.array
    plotted_rgb = plotted[:, :, ::-1]  # convert to RGB
    return Image.fromarray(plotted_rgb), results[0].tojson()

with gr.Blocks(css="footer{visibility:hidden}") as demo:
    gr.Markdown("## YOLO Inference Demo (Gradio)")
    with gr.Row():
        with gr.Column(scale=1):
            img = gr.Image(type="numpy", label="Upload image")
            weights = gr.Textbox(value=DEFAULT_WEIGHTS, label="Model weights path")
            task = gr.Radio(choices=["detect", "segment"], value="detect", label="Task")
            conf = gr.Slider(0.1, 0.9, value=0.25, step=0.05, label="Confidence")
            run = gr.Button("Run inference", variant="primary")
        with gr.Column(scale=2):
            out_img = gr.Image(type="pil", label="Result", interactive=False)
            out_json = gr.JSON(label="Raw predictions (JSON)")

    run.click(fn=infer, inputs=[img, weights, task, conf], outputs=[out_img, out_json])

if __name__ == "__main__":
    demo.launch()