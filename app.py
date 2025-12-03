from flask import Flask, render_template, request
from ultralytics import YOLO
import os
import cv2
import uuid
import torch

app = Flask(__name__)

# folder to store uploaded and output images
UPLOAD_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ✅ PATCH torch.load to disable weights_only=True default
#    This makes PyTorch load the full checkpoint (like old versions)
orig_torch_load = torch.load

def patched_torch_load(*args, **kwargs):
    # if caller didn't pass weights_only, force it to False
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return orig_torch_load(*args, **kwargs)

torch.load = patched_torch_load

# ✅ now safely load your YOLO model
model = YOLO("best.pt")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():
    # get uploaded file from form
    file = request.files["image"]

    # give it a unique name
    file_id = str(uuid.uuid4())
    img_path = os.path.join(UPLOAD_FOLDER, file_id + ".jpg")
    file.save(img_path)

    # run YOLO detection
    results = model(img_path)

    # save annotated result
    output_path = os.path.join(UPLOAD_FOLDER, file_id + "_out.jpg")
    annotated = results[0].plot()   # BGR numpy image
    cv2.imwrite(output_path, annotated)

    # show result image on page
    return render_template("index.html", result_image=output_path)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
