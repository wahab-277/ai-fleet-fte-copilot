import os
import numpy as np
from PIL import Image

MODEL_PATH = "models/part_inspector_mobilenetv2.keras"
CLASSES = ["damaged_part", "good_condition", "worn_part"]


def _heuristic_predict(image_path: str) -> dict:
    """
    Lightweight fallback (zero heavy DL RAM): image RGB stats se quick inspection estimate.
    """
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32)

    red_dominance = float(np.mean(arr[:, :, 0] - (arr[:, :, 1] + arr[:, :, 2]) / 2))
    variance = float(np.std(arr))

    if red_dominance > 45:
        label, conf = "damaged_part", 0.78
    elif variance > 55:
        label, conf = "worn_part", 0.72
    else:
        label, conf = "good_condition", 0.76

    return {
        "label": label,
        "confidence": conf,
        "mode": "lightweight_cv_heuristic",
    }


def predict_part_condition(image_path: str, model_path: str = MODEL_PATH) -> dict:
    """
    Colab se trained MobileNetV2 model maujood ho to CNN inference chalata hai;
    warna safe fallback return karta hai.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    if os.path.exists(model_path):
        try:
            import tensorflow as tf

            model = tf.keras.models.load_model(model_path)
            img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
            arr = tf.keras.utils.img_to_array(img)
            arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
            batch = np.expand_dims(arr, axis=0)

            probs = model.predict(batch, verbose=0)[0]
            idx = int(np.argmax(probs))
            return {
                "label": CLASSES[idx] if idx < len(CLASSES) else f"class_{idx}",
                "confidence": round(float(probs[idx]), 3),
                "mode": "mobilenetv2_keras",
            }
        except Exception:
            pass

    return _heuristic_predict(image_path)


if __name__ == "__main__":
    test_path = "data/part_cost_chart.png"
    if os.path.exists(test_path):
        print("CV test on chart image:", predict_part_condition(test_path))
    else:
        print("Put a test image in data/ and run predict_part_condition().")