import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from system_core import FaceAccessControlSystem


def main():
    system = FaceAccessControlSystem()

    print("\n" + "="*60)
    print(" SISTEMA DE CONTROL DE ACCESO FACIAL - FACENET + MTCNN")
    print("="*60)

    while True:
        print("\n1. Registrar nuevo usuario")
        print("2. Iniciar control de acceso en tiempo real")
        print("3. Ver estadísticas del sistema")
        print("4. Ver usuarios registrados")
        print("5. Salir\n")

        choice = input("> Selecciona una opción (1-5): ").strip()

        # -------------------------------------------------------
        # 1. REGISTRAR USUARIO
        # -------------------------------------------------------
        if choice == "1":
            system.register_user()

        # -------------------------------------------------------
        # 2. CONTROL DE ACCESO
        # -------------------------------------------------------
        elif choice == "2":
            system.real_time_access()

        # -------------------------------------------------------
        # 3. ESTADÍSTICAS
        # -------------------------------------------------------
        elif choice == "3":
            system.stats()

        # -------------------------------------------------------
        # 4. LISTAR USUARIOS
        # -------------------------------------------------------
        elif choice == "4":
            system.list_users()

        # -------------------------------------------------------
        # 5. SALIR
        # -------------------------------------------------------
        elif choice == "5":
            print("\nSaliendo del sistema...")
            break

        else:
            print("Opción inválida. Selecciona 1–5.")


if __name__ == "__main__":
    main()
