import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

st.set_page_config(page_title="Panneaux routiers", page_icon="🚦", layout="centered")

LIBELLES = {
    "cedez_passage": "Cédez le passage",
    "danger_general": "Danger général",
    "limite_100": "Limitation à 100 km/h",
    "limite_30": "Limitation à 30 km/h",
    "limite_50": "Limitation à 50 km/h",
    "limite_70": "Limitation à 70 km/h",
    "passage_enfants": "Passage d’enfants",
    "rond_point": "Rond-point",
    "route_prioritaire": "Route prioritaire",
    "sens_interdit": "Sens interdit",
    "stop": "Stop",
    "travaux": "Travaux",
}


@st.cache_resource
def charger():
    model = tf.keras.models.load_model("model_mobilenetv2_signs.keras")
    with open("class_names.txt") as f:
        class_names = f.read().splitlines()
    return model, class_names


def predire(image):
    x = np.array(image.resize((224, 224)), dtype=np.float32)
    x = preprocess_input(x[None])
    return model.predict(x, verbose=0)[0]


model, class_names = charger()

st.title("🚦 Reconnaissance de panneaux routiers")
st.caption("MobileNetV2 (transfer learning) · 12 classes")

onglet_test, onglet_perf = st.tabs(["Prédiction", "Performances"])

with onglet_test:
    seuil = st.slider("Seuil de confiance (%)", 0, 100, 60)
    source = st.radio("Source", ["Importer une image", "Caméra"], horizontal=True)
    if source == "Caméra":
        fichier = st.camera_input("Prenez le panneau de près")
    else:
        fichier = st.file_uploader("Image du panneau", type=["jpg", "jpeg", "png", "webp"])

    if fichier:
        try:
            image = ImageOps.exif_transpose(Image.open(fichier)).convert("RGB")
        except OSError:
            st.error("Image illisible.")
            st.stop()
        st.image(image, width=300)
        probas = predire(image)
        top = np.argsort(probas)[::-1][:3]
        nom = LIBELLES.get(class_names[top[0]], class_names[top[0]])
        confiance = float(probas[top[0]]) * 100
        if confiance >= seuil:
            st.success(f"**{nom}** ({confiance:.1f} %)")
        else:
            st.warning(f"Pas sûr : peut-être **{nom}** ({confiance:.1f} %)")
        for i in top:
            p = float(probas[i])
            st.progress(min(p, 1.0), text=f"{LIBELLES.get(class_names[i], class_names[i])} : {p:.1%}")
    st.info("Cadrez uniquement le panneau : le modèle classe toujours l’image dans l’une des 12 classes.")

with onglet_perf:
    st.metric("Accuracy (2930 / 3528 images de la matrice)", "83,0 %")
    st.subheader("Rappel par classe")
    rappel = [99.5, 97.1, 92.7, 77.5, 79.3, 60.6, 72.2, 58.3, 97.6, 89.2, 91.7, 62.7]
    st.bar_chart(pd.DataFrame({"Rappel (%)": rappel}, index=class_names), horizontal=True)
    st.image("matrice_confusion.png", caption="Matrice de confusion")
    st.image("courbe_apprentissage.png", caption="Courbe d’apprentissage")
