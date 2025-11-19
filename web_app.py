"""
ARCHIVO: web_app.py
Aplicación Web del Sistema de Control de Acceso Facial
Usando Streamlit
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import sys
import os
from datetime import datetime
import pandas as pd

# Agregar src al path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from dotenv import load_dotenv
load_dotenv()

from system_core import FaceAccessControlSystem
from deepface import DeepFace

# Configuración de la página
st.set_page_config(
    page_title="Control de Acceso Facial",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .stat-box {
        padding: 1rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        border-left: 5px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .success-box {
        padding: 1rem;
        border-radius: 10px;
        background-color: #d4edda;
        border-left: 5px solid #28a745;
    }
    .error-box {
        padding: 1rem;
        border-radius: 10px;
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
    }
    </style>
""", unsafe_allow_html=True)

# Inicializar sistema en session_state
@st.cache_resource
def init_system():
    """Inicializa el sistema una sola vez"""
    return FaceAccessControlSystem()

def detect_and_recognize_multiple_faces(image, system):
    """
    Detecta MÚLTIPLES rostros en una imagen y los reconoce individualmente
    Returns:
        list de dicts con info de cada rostro detectado
    """
    # Convertir imagen a formato OpenCV si viene de PIL
    if isinstance(image, Image.Image):
        image = np.array(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Detectar rostros con Haar Cascade
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = system.face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=5,
        minSize=(50, 50)
    )
    
    results = []
    
    # Procesar cada rostro detectado individualmente
    for i, (x, y, w, h) in enumerate(faces):
        # Extraer ROI del rostro
        face_roi = image[y:y+h, x:x+w]
        
        # Guardar temporalmente para DeepFace
        temp_path = f'temp_face_{i}.jpg'
        cv2.imwrite(temp_path, face_roi)
        
        try:
            # Reconocer este rostro específico
            result = system.recognize_face(temp_path)
            
            # Agregar coordenadas del rostro
            result['bbox'] = (x, y, w, h)
            result['face_number'] = i + 1
            
            results.append(result)
        
        except Exception as e:
            results.append({
                'user_id': None,
                'name': 'Error',
                'verified': False,
                'distance': 1.0,
                'bbox': (x, y, w, h),
                'face_number': i + 1,
                'error': str(e)
            })
        
        finally:
            # Limpiar archivo temporal
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    return results

def draw_results_on_image(image, results):
    """
    Dibuja cuadros y etiquetas para cada rostro detectado
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    image_with_boxes = image.copy()
    
    for result in results:
        x, y, w, h = result['bbox']
        
        # Color según si fue reconocido o no
        if result['verified']:
            color = (0, 255, 0)  # Verde - Reconocido
            label = f"{result['name']}"
            confidence = 1 - result['distance']
            label += f" ({confidence:.0%})"
        else:
            color = (0, 0, 255)  # Rojo - Desconocido
            label = "Desconocido"
        
        # Dibujar rectángulo
        cv2.rectangle(image_with_boxes, (x, y), (x+w, y+h), color, 3)
        
        # Dibujar etiqueta con fondo
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(
            image_with_boxes, 
            (x, y - label_size[1] - 10), 
            (x + label_size[0], y), 
            color, 
            -1
        )
        cv2.putText(
            image_with_boxes, 
            label, 
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.8, 
            (255, 255, 255), 
            2
        )
    
    # Convertir de vuelta a RGB para mostrar en Streamlit
    return cv2.cvtColor(image_with_boxes, cv2.COLOR_BGR2RGB)

# ==================== PÁGINA PRINCIPAL ====================

def main():
    # Header
    st.markdown('<div class="main-header">🔐 Sistema de Control de Acceso Facial</div>', 
                unsafe_allow_html=True)
    
    # Inicializar sistema
    try:
        system = init_system()
    except Exception as e:
        st.error(f"❌ Error al inicializar el sistema: {e}")
        st.stop()
    
    # Sidebar - Menú principal
    st.sidebar.title("📋 Menú Principal")
    page = st.sidebar.radio(
        "Selecciona una opción:",
        [
            "🏠 Dashboard",
            "👤 Registrar Usuario",
            "🎥 Reconocimiento en Tiempo Real",
            "📊 Estadísticas",
            "👥 Usuarios Registrados",
            "🤖 Asistente IA"
        ]
    )
    
    # ==================== DASHBOARD ====================
    if page == "🏠 Dashboard":
        st.header("📊 Panel de Control")
        
        stats = system.get_access_statistics()
        
        # Métricas principales
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="👥 Usuarios Registrados",
                value=stats['total_users']
            )
        
        with col2:
            st.metric(
                label="📝 Intentos Totales",
                value=stats['total_attempts']
            )
        
        with col3:
            st.metric(
                label="✅ Accesos Concedidos",
                value=stats['granted']
            )
        
        with col4:
            st.metric(
                label="❌ Accesos Denegados",
                value=stats['denied']
            )
        
        # Tasa de éxito
        if stats['total_attempts'] > 0:
            success_rate = (stats['granted'] / stats['total_attempts']) * 100
            st.progress(success_rate / 100)
            st.info(f"📈 Tasa de éxito: **{success_rate:.1f}%**")
        
        # Últimos accesos
        if stats['recent_logs']:
            st.subheader("📋 Últimos Accesos")
            
            df_logs = pd.DataFrame(
                stats['recent_logs'],
                columns=['Usuario', 'Acceso Concedido', 'Confianza', 'Timestamp']
            )
            df_logs['Estado'] = df_logs['Acceso Concedido'].apply(
                lambda x: '✅ Concedido' if x else '❌ Denegado'
            )
            df_logs['Confianza'] = df_logs['Confianza'].apply(lambda x: f"{x:.2%}")
            
            st.dataframe(
                df_logs[['Timestamp', 'Usuario', 'Estado', 'Confianza']],
                use_container_width=True
            )
    
    # ==================== REGISTRAR USUARIO ====================
    elif page == "👤 Registrar Usuario":
        st.header("👤 Registrar Nuevo Usuario")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📝 Información del Usuario")
            
            name = st.text_input("Nombre completo *", placeholder="Ej: Juan Pérez")
            email = st.text_input("Email (opcional)", placeholder="juan@example.com")
            
            st.subheader("📷 Foto del Usuario")
            
            photo_option = st.radio(
                "Selecciona método:",
                ["📁 Subir archivo", "📷 Usar cámara web"]
            )
            
            photo_file = None
            captured_image = None
            
            if photo_option == "📁 Subir archivo":
                photo_file = st.file_uploader(
                    "Selecciona una imagen",
                    type=['jpg', 'jpeg', 'png'],
                    help="Formatos: JPG, JPEG, PNG"
                )
                
                if photo_file:
                    image = Image.open(photo_file)
                    st.image(image, caption="Imagen cargada", width=300)
            
            else:  # Cámara web
                st.info("👇 Presiona el botón para capturar foto desde tu cámara")
                
                camera_photo = st.camera_input("Captura tu foto")
                
                if camera_photo:
                    captured_image = Image.open(camera_photo)
                    st.success("✅ Foto capturada correctamente")
        
        with col2:
            st.subheader("ℹ️ Instrucciones")
            st.markdown("""
            **Para una mejor captura:**
            
            1. 😊 Mira directamente a la cámara
            2. 💡 Asegura buena iluminación
            3. 🚫 Evita sombras en el rostro
            4. 👓 Evita accesorios que cubran el rostro
            5. 📏 Mantén distancia apropiada
            
            ⚠️ **Nota:** El sistema detectará automáticamente si hay un rostro válido en la imagen.
            """)
        
        # Botón de registro
        st.divider()
        
        if st.button("✅ Registrar Usuario", type="primary", use_container_width=True):
            if not name:
                st.error("❌ El nombre es obligatorio")
            elif not photo_file and not camera_photo:
                st.error("❌ Debes proporcionar una foto")
            else:
                with st.spinner("🔄 Procesando registro..."):
                    try:
                        # Preparar imagen
                        if photo_file:
                            image = Image.open(photo_file)
                        else:
                            image = captured_image
                        
                        # Guardar imagen temporalmente
                        temp_path = f"temp_register_{name.replace(' ', '_')}.jpg"
                        image.save(temp_path)
                        
                        # Registrar usuario
                        success = system.register_user(name, email, photo_source=temp_path)
                        
                        if success:
                            st.success(f"✅ Usuario **{name}** registrado exitosamente!")
                            st.balloons()
                        else:
                            st.error("❌ No se pudo registrar el usuario. Verifica que no esté duplicado.")
                    
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
    
    # ==================== RECONOCIMIENTO EN TIEMPO REAL ====================
    elif page == "🎥 Reconocimiento en Tiempo Real":
        st.header("🎥 Reconocimiento Facial en Tiempo Real")
        
        st.info("""
        **Instrucciones:**
        1. Presiona el botón de la cámara abajo
        2. El sistema detectará y reconocerá MÚLTIPLES rostros simultáneamente
        3. Cada rostro será analizado individualmente
        4. Verde = Usuario registrado | Rojo = Desconocido
        """)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📷 Captura en Vivo")
            
            camera_input = st.camera_input("Captura imagen para análisis")
            
            if camera_input:
                image = Image.open(camera_input)
                
                with st.spinner("🔍 Analizando rostros..."):
                    # Detectar y reconocer MÚLTIPLES rostros
                    results = detect_and_recognize_multiple_faces(image, system)
                    
                    if not results:
                        st.warning("⚠️ No se detectaron rostros en la imagen")
                    else:
                        # Dibujar resultados
                        image_with_results = draw_results_on_image(image, results)
                        st.image(image_with_results, caption="Resultados del análisis", use_column_width=True)
                        
                        # Registrar accesos
                        for result in results:
                            if result['verified']:
                                confidence = 1 - result['distance']
                                system.log_access(
                                    result['user_id'], 
                                    result['name'], 
                                    True, 
                                    confidence
                                )
        
        with col2:
            st.subheader("📊 Resultados del Análisis")
            
            if camera_input and results:
                st.metric("👥 Rostros Detectados", len(results))
                
                st.divider()
                
                for i, result in enumerate(results, 1):
                    with st.expander(f"Rostro #{i}", expanded=True):
                        if result['verified']:
                            st.success(f"✅ **{result['name']}**")
                            confidence = 1 - result['distance']
                            st.progress(confidence)
                            st.caption(f"Confianza: {confidence:.1%}")
                        else:
                            st.error("❌ **Desconocido**")
                            st.caption("Usuario no registrado en el sistema")
    
    # ==================== ESTADÍSTICAS ====================
    elif page == "📊 Estadísticas":
        st.header("📊 Estadísticas del Sistema")
        
        stats = system.get_access_statistics()
        
        # Resumen general
        st.subheader("📈 Resumen General")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<div class="stat-box">', unsafe_allow_html=True)
            st.metric("👥 Total Usuarios", stats['total_users'])
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="stat-box">', unsafe_allow_html=True)
            st.metric("✅ Accesos Concedidos", stats['granted'])
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="stat-box">', unsafe_allow_html=True)
            st.metric("📝 Total Intentos", stats['total_attempts'])
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="stat-box">', unsafe_allow_html=True)
            st.metric("❌ Accesos Denegados", stats['denied'])
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Gráficos
        if stats['total_attempts'] > 0:
            st.divider()
            st.subheader("📊 Visualizaciones")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Gráfico de torta
                import plotly.graph_objects as go
                
                fig = go.Figure(data=[go.Pie(
                    labels=['Concedidos', 'Denegados'],
                    values=[stats['granted'], stats['denied']],
                    marker_colors=['#28a745', '#dc3545']
                )])
                fig.update_layout(title="Distribución de Accesos")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                success_rate = (stats['granted'] / stats['total_attempts']) * 100
                
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=success_rate,
                    title={'text': "Tasa de Éxito (%)"},
                    gauge={
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "#1f77b4"},
                        'steps': [
                            {'range': [0, 50], 'color': "#f8d7da"},
                            {'range': [50, 75], 'color': "#fff3cd"},
                            {'range': [75, 100], 'color': "#d4edda"}
                        ]
                    }
                ))
                st.plotly_chart(fig, use_container_width=True)
        
        # Tabla de logs
        if stats['recent_logs']:
            st.divider()
            st.subheader("📋 Historial de Accesos")
            
            df = pd.DataFrame(
                stats['recent_logs'],
                columns=['Usuario', 'Acceso', 'Confianza', 'Timestamp']
            )
            df['Estado'] = df['Acceso'].apply(lambda x: '✅' if x else '❌')
            df['Confianza'] = df['Confianza'].apply(lambda x: f"{x:.1%}")
            
            st.dataframe(
                df[['Timestamp', 'Usuario', 'Estado', 'Confianza']],
                use_container_width=True,
                height=400
            )
    
    # ==================== USUARIOS REGISTRADOS ====================
    elif page == "👥 Usuarios Registrados":
        st.header("👥 Usuarios Registrados")
        
        users = system.get_all_users()
        
        if not users:
            st.warning("⚠️ No hay usuarios registrados todavía")
            st.info("👉 Ve a **Registrar Usuario** para agregar usuarios al sistema")
        else:
            st.success(f"✅ Total de usuarios: **{len(users)}**")
            
            # Crear DataFrame
            df = pd.DataFrame(
                users,
                columns=['ID', 'Nombre', 'Email', 'Fecha de Registro']
            )
            df['Email'] = df['Email'].fillna('N/A')
            
            # Mostrar tabla
            st.dataframe(
                df,
                use_container_width=True,
                height=500
            )
            
            # Descargar CSV
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Descargar lista (CSV)",
                data=csv,
                file_name=f"usuarios_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
    
    # ==================== ASISTENTE IA ====================
    elif page == "🤖 Asistente IA":
        st.header("🤖 Asistente Inteligente")
        
        st.info("""
        **Pregúntame sobre el sistema:**
        - ¿Cuántos usuarios hay?
        - ¿Quién tuvo acceso hoy?
        - Muéstrame estadísticas
        - ¿Cómo funciona el reconocimiento?
        """)
        
        # Chat interface
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        # Mostrar historial
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Input del usuario
        if prompt := st.chat_input("Escribe tu pregunta..."):
            # Agregar mensaje del usuario
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Obtener respuesta de la IA
            with st.chat_message("assistant"):
                with st.spinner("🤔 Pensando..."):
                    response = system.ask_ai(prompt)
                    st.markdown(response)
            
            # Agregar respuesta al historial
            st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Footer
    st.sidebar.divider()
    st.sidebar.caption("🔐 Sistema de Control de Acceso Facial")
    st.sidebar.caption("Desarrollado con ❤️ para proyecto de IA")

if __name__ == "__main__":
    main()