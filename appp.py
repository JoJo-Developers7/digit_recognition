import streamlit as st
import numpy as np
import joblib
import cv2
from PIL import Image

# ---------------------------
# LOAD MODEL
# ---------------------------
model = joblib.load("digit_model.pkl")

st.title("📘 Handwritten Digit Recognition App")
st.write("Upload an image of a digit (0-9) or draw your own!")

# ---------------------------
# IMAGE INPUT
# ---------------------------
uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

# Canvas for drawing
draw = st.checkbox("Draw a digit instead")

if draw:
    from streamlit_drawable_canvas import st_canvas

    canvas = st_canvas(
        fill_color="black",
        stroke_width=10,
        stroke_color="white",
        background_color="black",
        height=200,
        width=200,
        drawing_mode="freedraw",
        key="canvas",
    )

    if canvas.image_data is not None:
        img = canvas.image_data
else:
    if uploaded_file is not None:
        img = np.array(Image.open(uploaded_file))
    else:
        img = None

# ---------------------------
# PREDICT BUTTON
# ---------------------------
if st.button("Predict"):
    if img is None:
        st.warning("Please upload or draw an image!")
    else:
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Resize to 8x8 (digit dataset size)
        resized = cv2.resize(gray, (8, 8))

        # Normalize to match training data
        resized = resized / 255 * 16.0  

        # Flatten into 64 features
        flat = resized.flatten().reshape(1, -1)

        # Predict
        # Predict
        pred = model.predict(flat)[0]
        st.success(f"Predicted Digit: *{pred}*")

        # ↓↓↓ FIX: convert a display-safe version (0–255) ↓↓↓
        display_img = (resized / 16.0) * 255
        display_img = display_img.astype(np.uint8)

        st.image(display_img, caption="Processed Input (8 x 8)", width=150)


