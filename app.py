# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configuración de página de Streamlit
st.set_page_config(
    page_title="SafeIndustry - Predictor de Fallas",
    page_icon="⚙️",
    layout="centered"
)

st.title("⚙️ SafeIndustry - Sistema Predictivo de Fallas")
st.markdown("""
Esta interfaz permite ingresar las condiciones ambientales y operacionales de los equipos industriales 
para predecir la probabilidad de falla dentro de los próximos 7 días mediante el modelo XGBoost.
""")

st.subheader("Parámetros del Equipamiento")

# Carga del modelo entrenado
@st.cache_resource
def load_model():
    return joblib.load('modelo_safeindustry.joblib')

try:
    model = load_model()
    
    # Formulario de entrada de datos con rangos validados del dataset original
    col1, col2 = st.columns(2)
    
    with col1:
        temperatura_c = st.number_input("Temperatura (°C)", min_value=20.0, max_value=120.0, value=71.3, step=0.5)
        vibracion_mm_s = st.number_input("Vibración (mm/s)", min_value=0.0, max_value=10.0, value=3.18, step=0.1)
        horas_operacion = st.number_input("Horas de Operación Acumuladas", min_value=0, max_value=12000, value=4632, step=100)

    with col2:
        dias_desde_mantencion = st.number_input("Días desde Última Mantención", min_value=0, max_value=365, value=87, step=1)
        presion_bar = st.number_input("Presión Operacional (bar)", min_value=0.0, max_value=15.0, value=6.44, step=0.1)

    st.markdown("---")
    
    # Botón de predicción
    if st.button("Ejecutar Predicción de Falla"):
        # Mantenimiento estricto del formato y nombres de columnas del entrenamiento
        input_data = pd.DataFrame([[
            temperatura_c, 
            vibracion_mm_s, 
            horas_operacion, 
            dias_desde_mantencion, 
            presion_bar
        ]], columns=['temperatura_c', 'vibracion_mm_s', 'horas_operacion', 'dias_desde_mantencion', 'presion_bar'])
        
        # Realizar predicción y cálculo de probabilidad
        prediccion = model.predict(input_data)[0]
        probabilidad = model.predict_proba(input_data)[0][1] * 100
        
        st.subheader("Resultado del Diagnóstico Predictivo")
        
        if prediccion == 1:
            st.error(f"🚨 **RIESGO ALTO DE FALLA DETECTADO**")
            st.metric(label="Probabilidad de Falla en 7 días", value=f"{probabilidad:.1f}%")
            st.warning("Recomendación: Programar orden de mantenimiento correctivo/preventivo urgente.")
        else:
            st.success(f"✅ **EQUIPAMIENTO OPERANDO EN RANGOS SEGUROS**")
            st.metric(label="Probabilidad de Falla en 7 días", value=f"{probabilidad:.1f}%")
            st.info("Recomendación: Mantener plan de monitoreo rutinario.")

except FileNotFoundError:
    st.error("No se encontró el archivo del modelo ('modelo_safeindustry.joblib'). Asegúrese de generar y guardar el modelo en el mismo directorio.")