
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Mess Master AI",
    page_icon="🍱",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}
h1, h2, h3 {
    color: #22c55e !important;
}
.upload-box {
    background: #1e293b;
    padding: 20px;
    border-radius: 15px;
}
</style>
""", unsafe_allow_html=True)

st.title("🍱 Mess Master AI")
st.subheader("Smart Food Recognition for Your College Mess")
st.write("Upload a food image and let AI identify what's on your plate.")

# ---------------- MODEL PATHS ----------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "mess_food_classifier_resnet18.pth"
CLASS_PATH = BASE_DIR / "outputs" / "mess_classifier" / "food_classes.json"

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    with open(CLASS_PATH, "r") as f:
        classes = json.load(f)

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    return model, classes

# ---------------- IMAGE TRANSFORM ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------- MAIN APP ----------------

uploaded_file = st.file_uploader(
    "Upload your mess food image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Food Image",
            use_container_width=True
        )

    with col2:

        st.markdown("### 🔍 AI Food Recognition")

        if st.button("Identify Food", type="primary"):

            try:
                model, classes = load_model()

                input_tensor = transform(image).unsqueeze(0)

                with torch.no_grad():
                    outputs = model(input_tensor)
                    probabilities = torch.softmax(outputs, dim=1)

                confidence, predicted = torch.max(probabilities, dim=1)

                food_name = classes[predicted.item()]
                confidence_score = confidence.item() * 100

                st.success(f"Predicted Food: {food_name}")

                st.metric(
                    "AI Confidence",
                    f"{confidence_score:.2f}%"
                )

                st.markdown("### 📊 Top 3 Predictions")

                top_probs, top_indices = torch.topk(
                    probabilities[0],
                    min(3, len(classes))
                )

                for prob, index in zip(top_probs, top_indices):

                    label = classes[index.item()]
                    score = prob.item() * 100

                    st.write(f"**{label}** — {score:.2f}%")
                    st.progress(float(prob.item()))

                st.caption(
                    "Predictions are AI estimates and may be incorrect."
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")

else:
    st.info("👆 Upload a food image to begin.")

st.markdown("---")
st.markdown(
    "Developed as **Mess Master AI** | Powered by ResNet18 & PyTorch"
)
