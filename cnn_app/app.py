from flask import Flask, render_template, request
import numpy as np
import cv2
import os
from PIL import Image
from tensorflow.keras.models import load_model

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

cnn_model = load_model("cnn_model.h5", compile=False)
print("✅ Model başarıyla yüklendi")

def preprocess_image(img):
    if img.shape[-1] == 4:
        img = img[:, :, :3]

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    img = cv2.GaussianBlur(img, (3,3), 0)
    img = img / 255.0

    return img

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    probability = None

    if request.method == "POST":
        file = request.files["image"]

        if file:
            file_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(file_path)

            img = Image.open(file_path).convert("RGB").resize((128,128))
            img = np.array(img)

            print("Before preprocess:", img.min(), img.max())

            img = preprocess_image(img)

            print("After preprocess:", img.min(), img.max())

            img = np.expand_dims(img, axis=0)

            prob = cnn_model.predict(img)[0][0]
            print("Raw probability:", prob)

            if prob >= 0.2:
                prediction = "Melanoma"
            else:
                prediction = "Benign"

            probability = round(float(prob) * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability
    )

if __name__ == "__main__":
    app.run(debug=True)

