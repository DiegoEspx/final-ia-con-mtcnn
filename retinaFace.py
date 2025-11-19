import os
import cv2
import json
import numpy as np
from datetime import datetime
from retinaface import RetinaFace
from deepface import DeepFace


class RetinaFaceAccessControl:
    """
    Sistema de control de acceso usando RetinaFace para detección
    y DeepFace para reconocimiento facial.
    """

    def __init__(self):
        # Carpetas
        self.data_dir = "data"
        self.users_dir = os.path.join(self.data_dir, "users")
        self.photos_dir = os.path.join(self.data_dir, "photos")

        os.makedirs(self.users_dir, exist_ok=True)
        os.makedirs(self.photos_dir, exist_ok=True)

        print("✔ Sistema RetinaFace inicializado")

    # ==================================================
    #   CAPTURAR FOTO
    # ==================================================
    def capture_photo(self, name):
        """Captura foto desde la cámara"""
        cap = cv2.VideoCapture(0) 
        
        print("\nPresiona SPACE para capturar | ESC para cancelar")
        
        captured_image = None
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error con la cámara")
                break

            # Detectar rostro con RetinaFace
            faces = RetinaFace.detect_faces(frame)
            
            # Dibujar recuadro si hay rostro
            if isinstance(faces, dict):
                for key in faces:
                    facial_area = faces[key]['facial_area']
                    cv2.rectangle(frame, 
                                (facial_area[0], facial_area[1]),
                                (facial_area[2], facial_area[3]),
                                (0, 255, 0), 2)
                    cv2.putText(frame, "Rostro detectado", 
                              (facial_area[0], facial_area[1]-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            cv2.imshow("Registro - RetinaFace", frame)
            key = cv2.waitKey(1)

            if key == 27:  # ESC
                print("⛔ Cancelado")
                break
            
            if key == 32:  # SPACE
                captured_image = frame
                break

        cap.release()
        cv2.destroyAllWindows()

        if captured_image is None:
            return None, None

        # Guardar imagen
        filename = f"{name}.jpg"
        filepath = os.path.join(self.photos_dir, filename)
        cv2.imwrite(filepath, captured_image)

        return filename, filepath

    # ==================================================
    #   CREAR EMBEDDING CON DEEPFACE
    # ==================================================
    def create_embedding(self, img_path):
        """Genera embedding usando DeepFace"""
        try:
            # DeepFace puede usar varios modelos: VGG-Face, Facenet, ArcFace, etc.
            embedding_objs = DeepFace.represent(
                img_path=img_path,
                model_name="Facenet",  # Puedes cambiar a "ArcFace", "VGG-Face", etc.
                detector_backend="retinaface"
            )
            
            embedding = embedding_objs[0]["embedding"]
            return np.array(embedding)
            
        except Exception as e:
            print(f"❌ Error generando embedding: {e}")
            return None

    # ==================================================
    #   REGISTRAR USUARIO
    # ==================================================
    def register_user(self):
        """Registra un nuevo usuario"""
        print("\n=== REGISTRO DE USUARIO ===")
        name = input("Nombre: ").strip()
        
        if not name:
            print("❌ Nombre inválido")
            return

        # Capturar foto
        filename, filepath = self.capture_photo(name)
        
        if filepath is None:
            print("❌ No se capturó foto")
            return

        # Crear embedding
        embedding = self.create_embedding(filepath)
        
        if embedding is None:
            print("❌ No se detectó rostro en la imagen")
            return

        # Guardar usuario
        user_data = {
            "name": name,
            "filename": filename,
            "embedding": embedding.tolist(),
            "created_at": str(datetime.now())
        }

        json_path = os.path.join(self.users_dir, f"{name}.json")
        
        with open(json_path, "w") as f:
            json.dump(user_data, f, indent=4)

        print(f"\n✔ Usuario '{name}' registrado con RetinaFace + DeepFace\n")

    # ==================================================
    #   CARGAR USUARIOS
    # ==================================================
    def load_all_users(self):
        """Carga todos los usuarios registrados"""
        users = []
        for file in os.listdir(self.users_dir):
            if file.endswith(".json"):
                with open(os.path.join(self.users_dir, file)) as f:
                    users.append(json.load(f))
        return users

    # ==================================================
    #   SIMILITUD COSENO
    # ==================================================
    def cosine_similarity(self, a, b):
        """Calcula similitud entre dos embeddings"""
        a, b = np.array(a), np.array(b)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    # ==================================================
    #   CONTROL DE ACCESO EN TIEMPO REAL
    # ==================================================
    def real_time_access(self):
        """Sistema de control de acceso en tiempo real"""
        print("\n=== CONTROL DE ACCESO - RETINAFACE ===")
        
        users = self.load_all_users()
        if not users:
            print("⚠ No hay usuarios registrados")
            return

        THRESHOLD = 0.40  # RetinaFace + Facenet suele usar umbrales más bajos
        
        cap = cv2.VideoCapture(0)
        frame_skip = 3  # Procesar cada 3 frames para mejor rendimiento
        frame_count = 0

        print("Sistema activo | ESC para salir\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            
            # Procesar solo cada N frames
            if frame_count % frame_skip != 0:
                cv2.imshow("Control de Acceso - RetinaFace", frame)
                if cv2.waitKey(1) == 27:
                    break
                continue

            # Detectar rostros con RetinaFace
            faces = RetinaFace.detect_faces(frame)

            if isinstance(faces, dict):
                for key in faces:
                    facial_area = faces[key]['facial_area']
                    
                    # Extraer región del rostro
                    x1, y1, x2, y2 = facial_area
                    face_img = frame[y1:y2, x1:x2]
                    
                    # Guardar temporalmente para crear embedding
                    temp_path = "temp_face.jpg"
                    cv2.imwrite(temp_path, face_img)
                    
                    # Crear embedding
                    embedding = self.create_embedding(temp_path)
                    
                    if embedding is not None:
                        best_name = "Desconocido"
                        best_score = 0

                        # Comparar con usuarios registrados
                        for user in users:
                            score = self.cosine_similarity(embedding, user["embedding"])
                            if score > best_score:
                                best_score = score
                                best_name = user["name"]

                        # Determinar acceso
                        if best_score >= THRESHOLD:
                            status = f"✓ {best_name}"
                            color = (0, 255, 0)
                        else:
                            status = "✗ NO AUTORIZADO"
                            color = (0, 0, 255)

                        # Dibujar en pantalla
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, status, (x1, y1-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        cv2.putText(frame, f"{best_score:.2f}", (x1, y2+20),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                    
                    # Limpiar archivo temporal
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

            cv2.imshow("Control de Acceso - RetinaFace", frame)
            
            if cv2.waitKey(1) == 27:
                break

        cap.release()
        cv2.destroyAllWindows()

    # ==================================================
    #   LISTAR USUARIOS
    # ==================================================
    def list_users(self):
        """Muestra usuarios registrados"""
        users = self.load_all_users()
        
        print("\n=== USUARIOS REGISTRADOS ===")
        if not users:
            print("⚠ No hay usuarios")
            return
        
        for u in users:
            print(f"• {u['name']} - {u['created_at']}")
        print()


# ==================================================
#   MENÚ PRINCIPAL
# ==================================================
def main():
    system = RetinaFaceAccessControl()

    print("\n" + "="*60)
    print(" SISTEMA DE CONTROL DE ACCESO - RETINAFACE + DEEPFACE")
    print("="*60)

    while True:
        print("\n1. Registrar usuario")
        print("2. Control de acceso en tiempo real")
        print("3. Ver usuarios registrados")
        print("4. Salir\n")

        choice = input("> Opción (1-4): ").strip()

        if choice == "1":
            system.register_user()
        elif choice == "2":
            system.real_time_access()
        elif choice == "3":
            system.list_users()
        elif choice == "4":
            print("\n👋 ¡Hasta pronto!")
            break
        else:
            print("❌ Opción inválida")


if __name__ == "__main__":
    main()