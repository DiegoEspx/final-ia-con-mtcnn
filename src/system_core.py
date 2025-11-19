import os
import cv2
import json
import numpy as np
from uuid import uuid4
from datetime import datetime
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1


# ==================================================
#   SISTEMA DE CONTROL DE ACCESO FACIAL
# ==================================================

class FaceAccessControlSystem:

    def __init__(self):
        # Carpetas necesarias
        self.data_dir = "data"
        self.users_dir = os.path.join(self.data_dir, "users")
        self.photos_dir = os.path.join(self.data_dir, "photos")

        os.makedirs(self.users_dir, exist_ok=True)
        os.makedirs(self.photos_dir, exist_ok=True)

        # Modelos --------------------------------------------------
        self.mtcnn = MTCNN(image_size=160, margin=20, keep_all=False, device="cpu")
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval()

        print("✔ Modelos cargados correctamente en CPU.")

    # ==================================================
    #   CAPTURAR FOTO DESDE LA CÁMARA
    # ==================================================
    def capture_photo(self, name=None):
        if name is None:
            name = str(uuid4())
        DRODCAM = "http://10.162.65.130:4747/video"
        cap = cv2.VideoCapture(DRODCAM)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("\nPresiona SPACE para tomar la foto.")
        print("Presiona ESC para cancelar.\n")

        captured_image = None

        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error leyendo la cámara.")
                break

            cv2.imshow("Captura de registro", frame)
            key = cv2.waitKey(1)

            if key == 27:  # ESC
                print("⛔ Registro cancelado")
                break

            if key == 32:  # SPACE
                captured_image = frame
                break

        cap.release()
        cv2.destroyAllWindows()

        if captured_image is None:
            return None, None

        # Guardar foto
        filename = f"{name}.jpg"
        filepath = os.path.join(self.photos_dir, filename)
        cv2.imwrite(filepath, captured_image)

        return filename, captured_image

    # ==================================================
    #   CREAR EMBEDDING FACIAL
    # ==================================================
    def create_embedding(self, frame):
        try:
            # Detección de rostro
            face = self.mtcnn(frame)
            if face is None:
                print("❌ No se detectó rostro.")
                return None

            embedding = self.resnet(face.unsqueeze(0)).detach().numpy()
            return embedding.flatten()

        except Exception as e:
            print("❌ Error generando embedding:", e)
            return None

    # ==================================================
    #   REGISTRAR NUEVO USUARIO
    # ==================================================
    def register_user(self):
        print("\n=== REGISTRO DE USUARIO ===")
        name = input("Nombre del usuario: ")

        # Capturar foto
        filename, frame = self.capture_photo(name)

        if frame is None:
            print("❌ No se pudo capturar foto. Registro cancelado.")
            return

        # Crear embedding
        embedding = self.create_embedding(frame)

        if embedding is None:
            print("❌ No se pudo generar embedding.")
            return

        # Guardar en JSON
        user_data = {
            "name": name,
            "filename": filename,
            "embedding": embedding.tolist(),
            "created_at": str(datetime.now())
        }

        json_path = os.path.join(self.users_dir, f"{name}.json")

        with open(json_path, "w") as f:
            json.dump(user_data, f, indent=4)

        print(f"\n✔ Usuario '{name}' registrado correctamente.\n")

    # ==================================================
    #   CARGAR TODOS LOS USUARIOS
    # ==================================================
    def load_all_users(self):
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
        a, b = np.array(a), np.array(b)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    # ==================================================
    #   CONTROL DE ACCESO EN TIEMPO REAL
    # ==================================================
    def real_time_access(self):
        print("\n=== CONTROL DE ACCESO ===")
        users = self.load_all_users()
        if not users:
            print("⚠ No hay usuarios registrados.")
            return

        THRESHOLD = 0.60  

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Detectar rostro
            face = self.mtcnn(frame)

            if face is not None:
                embedding = self.resnet(face.unsqueeze(0)).detach().numpy().flatten()

                best_name = "Desconocido"
                best_score = 0

                # Buscar coincidencia
                for user in users:
                    score = self.cosine_similarity(embedding, user["embedding"])
                    if score > best_score:
                        best_score = score
                        best_name = user["name"]

                # -------------------------------------------------------
                #   LÓGICA DE AUTORIZACIÓN
                # -------------------------------------------------------
                if best_score >= THRESHOLD:
                    status_text = f"AUTORIZADO: {best_name}"
                    color = (0, 255, 0)  # Verde
                else:
                    status_text = "NO AUTORIZADO"
                    color = (0, 0, 255)  # Rojo

                # -------------------------------------------------------
                #   MOSTRAR EN PANTALLA
                # -------------------------------------------------------
                cv2.putText(frame, status_text, (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)

                cv2.putText(frame, f"score: {best_score:.2f}",
                            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            cv2.imshow("Control de acceso", frame)

            key = cv2.waitKey(1)
            if key == 27:  # ESC
                break

        cap.release()
        cv2.destroyAllWindows()


    # ==================================================
    #   MOSTRAR USUARIOS REGISTRADOS
    # ==================================================
    def list_users(self):
        users = self.load_all_users()

        print("\n=== USUARIOS REGISTRADOS ===")
        if not users:
            print("⚠ No hay usuarios registrados.")
            return

        for u in users:
            print(f"- {u['name']}  ({u['filename']})")
        print()

    # ==================================================
    #   ESTADÍSTICAS DEL SISTEMA
    # ==================================================
    def stats(self):
        users = self.load_all_users()
        print("\n=== ESTADÍSTICAS ===")
        print(f"Usuarios registrados: {len(users)}")
        print(f"Embeddings almacenados: {len(users)}")
        print()
