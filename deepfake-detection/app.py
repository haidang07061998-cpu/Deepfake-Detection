import tensorflow as tf
from tensorflow import keras
import numpy as np
import gradio as gr
from PIL import Image
import os
import pandas as pd

IMG_SIZE = 224

import os as _os
_BASE = _os.path.dirname(_os.path.abspath(__file__))
CNN_MODEL_PATH = _os.path.join(_BASE, "models/cnn_baseline (1).keras")
EFF_MODEL_PATH = _os.path.join(_BASE, "models/efficientnet_b0 (1).keras")

CNN_KEY = "CNN_Baseline"
EFF_KEY = "EfficientNet_B0"

DEFAULT_THR = 0.5


def load_thresholds():
    thr_path = _os.path.join(_BASE, "outputs/results.csv")
    thr = {CNN_KEY: DEFAULT_THR, EFF_KEY: DEFAULT_THR}
    if os.path.exists(thr_path):
        try:
            df = pd.read_csv(thr_path)
            for _, row in df.iterrows():
                name = row.get("name", "")
                t = row.get("threshold", DEFAULT_THR)
                if "CNN" in name and not pd.isna(t):
                    thr[CNN_KEY] = float(t)
                elif "EfficientNet" in name and not pd.isna(t):
                    thr[EFF_KEY] = float(t)
        except Exception:
            pass
    return thr


def load_models():
    models = {}
    if os.path.exists(CNN_MODEL_PATH):
        print(f"Loading CNN from {CNN_MODEL_PATH}...")
        models[CNN_KEY] = keras.models.load_model(CNN_MODEL_PATH)
        print("  CNN loaded.")
    if os.path.exists(EFF_MODEL_PATH):
        print(f"Loading EfficientNet from {EFF_MODEL_PATH}...")
        models[EFF_KEY] = keras.models.load_model(EFF_MODEL_PATH)
        print("  EfficientNet loaded.")
    return models


def preprocess_image(image):
    if isinstance(image, np.ndarray):
        img = Image.fromarray(image)
    else:
        img = image
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32) / 255.0
    if img_array.ndim == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[-1] == 4:
        img_array = img_array[..., :3]
    return np.expand_dims(img_array, axis=0)


def predict(image, model_choice):
    if model_choice not in models:
        return "Error: Model not loaded", 0.0, 0.0

    model = models[model_choice]
    img_array = preprocess_image(image)
    proba = float(model.predict(img_array, verbose=0)[0, 0])
    thr = thresholds.get(model_choice, DEFAULT_THR)

    fake_prob = round(proba * 100, 2)
    real_prob = round((1 - proba) * 100, 2)
    label = "🔴 FAKE (Giả mạo)" if proba >= thr else "🟢 REAL (Thật)"

    return label, real_prob, fake_prob


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;600;700&display=swap');
.gradio-container { font-family: 'Be Vietnam Pro', 'Segoe UI', Arial, sans-serif !important; }
footer { display: none !important; }
.result-box { text-align: center; padding: 20px; border-radius: 12px; background: #f8f9fa; margin-top: 10px; }
.prob-row { display: flex; gap: 16px; margin-top: 16px; }
.prob-item { flex: 1; }
.upload-section { min-height: 400px; display: flex; flex-direction: column; }
"""

def build_app():
    with gr.Blocks(title="Phát hiện ảnh giả mạo AI (Deepfake Detection)") as demo:
        gr.Markdown(
            """
            # 🕵️ Phát hiện ảnh giả mạo AI (Deepfake Detection)
            **Tải lên ảnh** để kiểm tra thật/giả bằng mô hình học sâu.
            > ⚠️ **Lưu ý:** Mô hình chỉ phát hiện deepfake khuôn mặt, không phát hiện ảnh photoshop thông thường.
            """
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=400):
                image_input = gr.Image(label="Tải ảnh lên", height=380, type="numpy")
                model_choice = gr.Radio(
                    choices=[("CNN Baseline", CNN_KEY), ("EfficientNet-B0", EFF_KEY)],
                    value=CNN_KEY, label="Chọn mô hình",
                )
                submit_btn = gr.Button("🔍 Dự đoán", variant="primary", size="lg")

            with gr.Column(scale=1, min_width=320):
                result_text = gr.Markdown("##### ⏳ Chờ kết quả...")
                real_prob = gr.Number(label="Xác suất REAL (%)", value=50.0)
                fake_prob = gr.Number(label="Xác suất FAKE (%)", value=50.0)

        def predict_and_update(image, model_choice):
            if image is None:
                return "⚠️ Vui lòng tải ảnh lên!", 0.0, 0.0

            label, real_p, fake_p = predict(image, model_choice)
            return f"### 📊 Kết quả: {label}", real_p, fake_p

        submit_btn.click(
            fn=predict_and_update,
            inputs=[image_input, model_choice],
            outputs=[result_text, real_prob, fake_prob],
        )

    return demo


if __name__ == "__main__":
    print("=" * 50)
    print("PHAT HIEN DEEPFAKE - DEMO")
    print("=" * 50)
    print("Dang load mo hinh...")
    models = load_models()
    thresholds = load_thresholds()

    if len(models) == 0:
        print("LOI: Khong tim thay model nao!")
        exit(1)

    print(f"Da san sang! {len(models)} model da load.")
    print(f"Thresholds: CNN={thresholds[CNN_KEY]:.4f}, EffNet={thresholds[EFF_KEY]:.4f}")
    print("Mo http://127.0.0.1:7860 tren trinh duyet\n")

    demo = build_app()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        css=CSS,
    )
