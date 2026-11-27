import os
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import cv2

# Configuración general de la página
st.set_page_config(
    page_title="Sistema Inteligente de Inspección de PCB y Componentes",
    page_icon="🔌",
    layout="wide"
)

st.title("🔌 Sistema Inteligente de Detección e Inventario Electrónico")
st.markdown(
    "Inspecciona **tarjetas PCB ensambladas (20 categorías industriales)** o **componentes electrónicos discretos de laboratorio (61 categorías)** "
    "en una o varias fotografías mediante **YOLOv8s**."
)

# Catálogos oficiales por dominio
CLASSES_BOARDS_20 = [
    "Button", "Capacitor", "Clock", "Connector", "Diode", "EM",
    "Electrolytic Capacitor", "Ferrite Bead", "IC", "Inductor",
    "Jumper", "Led", "Oscillator", "Pads", "Pins", "Processor",
    "Resistor", "Switch", "Test Point", "Transistor"
]

CLASSES_DISCRETE_61 = [
    "1-5-Volt-Battery", "3-3-Volt-Battery", "7-Segment-Display", "9-Volt-Battery",
    "Arduino-Mega", "Arduino-Nano", "Arduino-Uno", "BJT-Transistor",
    "Bluetooth-Module", "Breadboard", "Bridge-Rectifier", "Buck-Converter",
    "Buzzer", "Capacitor-10mf", "Capacitor-470mf", "DC-Motor",
    "Diode", "ESP32", "ESP32-CAM", "FT-232-USB-Serial-Module",
    "Film-Capacitor", "Fuse", "Fuse-Base", "GSM-Module",
    "Gas-Sensor", "Heat-Sink", "High-Voltage-Ceramic-Capacitor", "Humidity-Sensor",
    "IC-Base-14-Pin", "IC-Base-28-Pin", "IC-Chip", "IGBT",
    "IR-Sensor", "Inductor", "Keypad", "LCD-Display",
    "LDR-Sensor", "LED-Light", "Low-Voltage-Ceramic-Capacitor", "MLC-Capacitor",
    "MOSFET", "Motion-Sensor", "Motor-Driver", "NTC-Thermistor",
    "OLED-Display", "Pin-Header", "Push-Switch", "RFID-Scanner",
    "Raindrops-Module", "Relay-Module", "Resistor", "Rocker-Switch",
    "Servo-Motor", "Soil-Moisture-Sensor", "Sonar-Sensor", "TCRT5000",
    "Tact-Switch", "Taper-Potentiometer", "Trimmer-Potentiometer", "Water-Sensor",
    "Zener-Diode"
]

# Detectar modelos disponibles en el repositorio
MODEL_OPTIONS = {}
if os.path.exists("yolov8s_pcb_boards_20clases.pt"):
    MODEL_OPTIONS["Placas PCB Ensambladas (20 Clases - Industrial)"] = "yolov8s_pcb_boards_20clases.pt"
if os.path.exists("yolov8s_pcb_61clases.pt"):
    MODEL_OPTIONS["Componentes Sueltos / Laboratorio (61 Clases)"] = "yolov8s_pcb_61clases.pt"
if os.path.exists("yolov8s_pcb_best.pt"):
    MODEL_OPTIONS["Componentes Básicos (6 Familias Fundamentales)"] = "yolov8s_pcb_best.pt"

if not MODEL_OPTIONS:
    st.error("❌ No se encontró ningún archivo `.pt` en el directorio de la aplicación.")
    st.stop()

# Barra lateral: selección de modelo y parámetros
st.sidebar.header("🧠 Selección de Dominio / Modelo")
selected_label = st.sidebar.selectbox(
    "Modo de inspección:",
    options=list(MODEL_OPTIONS.keys()),
    index=0
)
selected_weights = MODEL_OPTIONS[selected_label]

@st.cache_resource
def load_model(weights_path):
    return YOLO(weights_path)

model = load_model(selected_weights)

st.sidebar.header("⚙️ Parámetros de Inferencia")
conf_threshold = st.sidebar.slider(
    "Umbral de Confianza (Confidence)",
    min_value=0.10,
    max_value=0.95,
    value=0.35,
    step=0.05,
    help="Descarta detecciones cuya probabilidad sea inferior a este límite."
)
iou_threshold = st.sidebar.slider(
    "Umbral NMS (IoU)",
    min_value=0.10,
    max_value=0.90,
    value=0.45,
    step=0.05,
    help="Elimina recuadros duplicados sobre un mismo componente físico."
)

st.sidebar.markdown("---")
st.sidebar.metric("Categorías activas", len(model.names))

active_catalog = CLASSES_BOARDS_20 if "boards" in selected_weights else CLASSES_DISCRETE_61
with st.sidebar.expander(f"📋 Ver catálogo de {len(active_catalog)} clases"):
    st.markdown("\n".join([f"- `{name}`" for name in active_catalog]))

# Carga de múltiples imágenes por el usuario
uploaded_files = st.file_uploader(
    "📤 Selecciona o arrastra una o varias fotografías (JPG, PNG, JPEG)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:
    all_batch_records = []
    processed_items = []

    with st.spinner(f"Analizando {len(uploaded_files)} imagen(es)..."):
        for file in uploaded_files:
            image = Image.open(file).convert("RGB")
            results = model.predict(
                source=image,
                imgsz=800,
                conf=conf_threshold,
                iou=iou_threshold,
                max_det=1200,
                verbose=False
            )[0]

            annotated_bgr = results.plot(line_width=2, font_size=0.45)
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            img_records = []
            for idx, box in enumerate(results.boxes, start=1):
                cls_id = int(box.cls[0].item())
                cls_name = model.names[cls_id]
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                rec = {
                    "Archivo": file.name,
                    "#": idx,
                    "Componente": cls_name,
                    "Confianza (%)": round(conf * 100, 2),
                    "Ancho (px)": x2 - x1,
                    "Alto (px)": y2 - y1,
                    "Coordenadas [x1, y1, x2, y2]": f"[{x1}, {y1}, {x2}, {y2}]"
                }
                img_records.append(rec)
                all_batch_records.append(rec)

            processed_items.append({
                "name": file.name,
                "orig": image,
                "annot": annotated_rgb,
                "records": img_records
            })

    # 1. RESUMEN CONSOLIDADO DEL LOTE
    st.markdown("---")
    st.subheader(f"📊 Inventario Consolidado ({len(uploaded_files)} imagen/es procesadas)")

    if len(all_batch_records) == 0:
        st.warning(
            "No se detectaron componentes con el umbral actual. "
            "Prueba reducir el **Umbral de Confianza** en la barra lateral."
        )
    else:
        df_total = pd.DataFrame(all_batch_records)
        summary_total = df_total["Componente"].value_counts().reset_index()
        summary_total.columns = ["Componente", "Cantidad Total"]

        c1, c2 = st.columns([1.2, 1.8])
        with c1:
            m1, m2, m3 = st.columns(3)
            m1.metric("Imágenes", len(uploaded_files))
            m2.metric("Total Piezas", len(df_total))
            m3.metric("Tipos Únicos", len(summary_total))

            st.dataframe(summary_total, use_container_width=True, hide_index=True)

            csv_data = summary_total.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Descargar Inventario Consolidado (CSV)",
                data=csv_data,
                file_name="inventario_pcb_consolidado.csv",
                mime="text/csv",
                use_container_width=True
            )

        with c2:
            st.markdown("**Distribución de Componentes Detectados:**")
            st.bar_chart(summary_total.set_index("Componente")["Cantidad Total"])

    # 2. DESGLOSE VISUAL POR FOTOGRAFÍA
    st.markdown("---")
    st.subheader("🖼️ Resultados Detallados por Fotografía")

    for item in processed_items:
        with st.expander(f"📄 {item['name']} — {len(item['records'])} componente(s) detectado(s)", expanded=True):
            col_img1, col_img2 = st.columns(2)
            with col_img1:
                st.caption("Imagen Original")
                st.image(item["orig"], use_container_width=True)
            with col_img2:
                st.caption("Detección YOLOv8s")
                st.image(item["annot"], use_container_width=True)

            if item["records"]:
                df_item = pd.DataFrame(item["records"]).drop(columns=["Archivo"])
                st.dataframe(df_item, use_container_width=True, hide_index=True)
            else:
                st.info("Sin detecciones por encima del umbral configurado en esta fotografía.")
else:
    st.info("👆 Sube una o varias imágenes de placas PCB o componentes electrónicos para iniciar.")
