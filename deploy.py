import streamlit as st 
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

st.markdown("<h1 style='text-align: center;'>🐎 Horse vs 👤 Human Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload an image and let AI decide!</p>", unsafe_allow_html=True)




# Load model
model = load_model('horse_or_human_predictor.h5')

# Preprocess image
def preprocess(img):
    if img.mode != "RGB":
        img = img.convert("RGB")  # converts RGBA or L to RGB
    img = img.resize((150, 150))  # or your input size
    img = image.img_to_array(img)
    img = img / 255.0
    return np.expand_dims(img, axis=0)



uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])


if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict"):
        with st.spinner("Analyzing..."):
            pred = model.predict(preprocess(img))[0][0]
            label = "🐎 Horse" if pred < 0.5 else "👤 Human"

            # Confidence calculation
            confidence = 1 - pred if pred < 0.5 else pred
            st.success(f"Prediction: **{label}** (Confidence: {confidence:.2f})")

            # Progress bar for confidence
        st.progress(float(confidence))



# Sidebar
st.sidebar.title("ℹ️ About This App")
st.sidebar.write("""
This app classifies whether an uploaded image is a **Horse** 🐎 or a **Human** 👤
using a Deep Learning CNN model trained in TensorFlow.

**How to use:**
1. Upload a JPG/PNG image.
2. Click 'Predict'.
3. Get instant results.
""")

st.sidebar.subheader("📊 Model Info")
st.sidebar.write("**Model Type:** CNN (Keras Sequential)")
st.sidebar.write("**Training Images:** Horses & Humans dataset (Kaggle / TensorFlow)")
st.sidebar.write("**Accuracy:** 98% on validation data")
st.sidebar.markdown("---")
st.sidebar.write("👨‍💻 Built by SK")


st.markdown("---")
st.markdown("💡 *Made with ❤️ using Streamlit & TensorFlow* | © 2025 SK")

