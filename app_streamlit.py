import streamlit as st
import tensorflow as tf
import cv2
from PIL import Image
import numpy as np

# --- 🎯 Page Configuration ---
st.set_page_config(
    page_title="Apexcify AI - Emotion Detector",
    page_icon="🤖",
    layout="wide"
)

# --- 🖌️ Global CSS (High Visibility Dark Theme) ---
st.markdown("""
<style>
    .stApp {
        background-color: #121212; /* Dark Background */
        color: #FFFFFF;
    }
    .result-card {
        background-color: #1e1e1e;
        padding: 30px;
        border-radius: 20px;
        border: 2px solid #27ae60;
        text-align: center;
        margin-top: 20px;
    }
    .emotion-text {
        font-size: 45px !important;
        font-weight: bold !important;
        text-transform: uppercase;
        margin-bottom: 0px;
    }
    .confidence-text {
        font-size: 20px;
        color: #bdc3c7;
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #1c1c1c;
    }
</style>
""", unsafe_allow_html=True)

# --- 🧠 Model Loading ---
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('emotion_classifier.h5')

model = load_my_model()
class_names = ['Happy', 'Sad', 'Neutral']

# --- 👤 Sidebar ---
with st.sidebar:
    st.title("👨‍💻 Developer")
    st.subheader("Naila Fateh Muhammad")
    st.write("6th Semester | RIU Sahiwal")
    st.write("---")
    st.success("Apexcify Internship Task 3")

# --- 🚀 Main UI ---
st.title("🤖 Professional Emotion AI")
st.write("Detection results will appear in high-contrast colors below.")

tab1, tab2 = st.tabs(["🖼️ Image Analysis", "🎥 Live Camera Tracking"])

# -- Tab 1: Image Upload --
with tab1:
    uploaded_file = st.file_uploader("Drop an image here...", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        img = Image.open(uploaded_file).convert('RGB')
        st.image(img, width=500, caption="Uploaded Image")
        
        # AI Processing
        img_resized = img.resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        preds = model.predict(img_array)
        score = tf.nn.softmax(preds[0]).numpy()
        idx = np.argmax(score)
        label = class_names[idx]
        conf = score[idx] * 100
        
        # Dynamic Color Logic
        color = "#2ecc71" if label == "Happy" else "#e74c3c" if label == "Sad" else "#3498db"
        
        st.markdown(f"""
            <div class="result-card" style="border-color: {color};">
                <p class="confidence-text">AI ANALYSIS RESULT</p>
                <h1 class="emotion-text" style="color: {color};">{label}</h1>
                <p class="confidence-text">Confidence: {conf:.2f}%</p>
            </div>
        """, unsafe_allow_html=True)

# -- Tab 2: Live Camera --
with tab2:
    run_cam = st.checkbox("Toggle Live Camera")
    FRAME_WINDOW = st.empty()
    RESULT_WINDOW = st.empty()
    
    if run_cam:
        cap = cv2.VideoCapture(0)
        while run_cam:
            ret, frame = cap.read()
            if not ret: break
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_c = Image.fromarray(frame_rgb).resize((224, 224))
            img_arr = tf.keras.preprocessing.image.img_to_array(img_c) / 255.0
            img_arr = np.expand_dims(img_arr, axis=0)
            
            p = model.predict(img_arr)
            s = tf.nn.softmax(p[0]).numpy()
            i = np.argmax(s)
            l = class_names[i]
            c_val = s[i] * 100
            
            # Update Video and Results
            FRAME_WINDOW.image(frame_rgb, width=700)
            
            res_color = "#2ecc71" if l == "Happy" else "#e74c3c" if l == "Sad" else "#3498db"
            RESULT_WINDOW.markdown(f"""
                <div style="background-color: #1e1e1e; padding: 20px; border-radius: 15px; border-left: 10px solid {res_color};">
                    <h2 style="color: {res_color}; margin: 0;">{l} ({c_val:.1f}%)</h2>
                </div>
            """, unsafe_allow_html=True)
            
        cap.release()