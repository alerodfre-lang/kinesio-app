import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

# Configuración básica
st.set_page_config(page_title="Scanner Kinesiológico", layout="centered")
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

st.title("🦴 KinesioScan AI")
st.write("Sube una foto de frente para analizar tu postura.")

# Captura de imagen
foto = st.camera_input("Hazte una foto")

if foto:
    img = Image.open(foto)
    img_np = np.array(img)
    
    # Procesar con IA
    results = pose.process(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB))

    if results.pose_landmarks:
        # Dibujar líneas
        annotated_img = img_np.copy()
        mp_drawing.draw_landmarks(annotated_img, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        st.image(annotated_img, caption="Esqueleto detectado")

        # Lógica de hombros
        puntos = results.pose_landmarks.landmark
        izq = puntos[mp_pose.PoseLandmark.LEFT_SHOULDER].y
        der = puntos[mp_pose.PoseLandmark.RIGHT_SHOULDER].y
        
        st.subheader("📋 Informe de Análisis")
        diferencia = izq - der
        
        if abs(diferencia) > 0.02:
            lado = "izquierdo" if diferencia > 0 else "derecho"
            st.error(f"⚠️ Se detecta elevación en el hombro {lado}.")
            st.write("**Explicación:** Esto suele deberse a una compensación por tensión muscular o una ligera escoliosis funcional.")
            st.info("**Ejercicio correctivo:** Estiramiento de trapecio superior (3 series de 30s) y retracciones escapulares.")
        else:
            st.success("✅ Simetría de hombros correcta.")
    else:
        st.warning("No se detecta el cuerpo. Intenta alejarte un poco más.")
