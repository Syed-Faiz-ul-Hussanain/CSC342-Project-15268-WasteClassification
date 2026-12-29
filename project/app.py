import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
#import os
#os.chdir(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="Waste Classification", page_icon="♻️")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/trained_model.keras")

m = json.load(open("results/metrics.json"))
st.title("♻️ Waste Classification")
st.caption("Syed Faiz ul Hussanain | 15268 | CSC-342")
st.write("Sorting waste by hand is slow and error-prone. This CNN labels a waste photo as Organic or Recyclable.")

with st.expander("Dataset and model"):
    st.write(f"Waste Classification Data (Kaggle, techsash): {m['images']} unique images, "
             f"split {m['train']}/{m['val']}/{m['test']}.")
    st.write(f"Custom CNN ({m['model']}): 4 convolution blocks (32-256 filters), "
             "global average pooling, dense 128, sigmoid output. Input 128x128 RGB.")

file = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png"])
if file:
    try:
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        st.error("This file is not a readable image.")
        st.stop()
    st.image(img, width=300)
    x = tf.image.resize(np.array(img), (128, 128))[None]
    p = float(load_model().predict(x, verbose=0)[0, 0])
    label, conf = ("Recyclable", p) if p > 0.5 else ("Organic", 1 - p)
    st.success(f"Prediction: {label} ({conf:.1%} model score)")

st.header("Test performance")
for col, k in zip(st.columns(4), ["accuracy", "precision", "recall", "f1"]):
    col.metric(k.title(), f"{m[k]:.1%}")
st.image("results/confusion_matrix.png")
st.image(["results/accuracy.png", "results/loss.png"])
