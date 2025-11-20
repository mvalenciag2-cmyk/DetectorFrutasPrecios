import cv2
import json
from roboflow import Roboflow
from datetime import datetime

# --- CONFIGURACIÓN ---
ROBOFLOW_API_KEY = "yDpqziar9kiqdBegCjVC"

# Configura tu modelo de Roboflow
rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace("detectorfrutasp") \
            .project("fruit-cvwlh-engmw")
model = project.version(2).model

# 5. Mapeo de precios
precios = {
    "Apple": 0.80,
    "Mango": 1.60,
    "Orange": 0.7,
    "Pear": 2.00,
    "Watermelon": 18.00,
}
# --- FIN CONFIGURACIÓN ---


def procesar_detecciones(detections_json):
    """
    Recorre las detecciones de Roboflow y las enriquece con precios.
    """
    resultados_limpios = []
    
    for pred in detections_json['predictions']:
        fruta = pred['class']
        confianza = pred['confidence']
        precio = precios.get(fruta, "Precio no definido")
        
        resultado = {
            "fruta": fruta,
            "confianza": confianza,
            "precio_estimado": precio,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        resultados_limpios.append(resultado)
        
    return resultados_limpios

def main():
    print("\n--- INICIANDO PRODUCTOR ---")
    print(" [s] = Detectar fruta y enviar JSON")
    print(" [q] = Salir")
    print("---------------------------")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara.")
        return

    while True:
        # 1. Leemos el fotograma para la vista previa
        ret, frame = cap.read()
        if not ret:
            break
        
        # 2. Mostramos el video EN VIVO (sin predicción)
        # Añadimos texto de ayuda al video
        cv2.putText(frame, "Apunta y presiona 's' para detectar", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Vista Previa - Productor", frame)

        # 3. Esperamos la pulsación de una tecla
        key = cv2.waitKey(1) & 0xFF

        # 4. Si es 'q', salimos del bucle
        if key == ord('q'):
            print("Cerrando productor...")
            break

        # 5. Si es 's', ¡hacemos la detección!
        if key == ord('s'):
            print("\n[CAPTURADO] Fotograma tomado. Enviando a Roboflow...")
            
            # Guardamos ese fotograma específico
            cv2.imwrite("capture.jpg", frame)
            
            # (Opcional) Mostramos un texto de "Procesando"
            overlay = frame.copy()
            cv2.putText(overlay, "Procesando...", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Vista Previa - Productor", overlay)
            cv2.waitKey(1) # Damos tiempo a que se dibuje

            # 6. Enviamos ESE fotograma a Roboflow
            try:
                detections_json = model.predict("capture.jpg", confidence=40, overlap=30).json()
                
                print(f"RAW_RESPONSE: {detections_json}") # Para debugging
                
                resultados = procesar_detecciones(detections_json)

                # 7. Imprimimos el JSON ÚNICO
                if resultados:
                    print("--- DETECCIONES FILTRADAS (UNICO JSON) ---")
                    print(json.dumps(resultados, indent=2))
                    print("-------------------------------------------\n")
                else:
                    print("[RESULTADO] No se detectó ninguna fruta en esta captura.\n")
                
                # (Opcional) Dibujamos las cajas en el fotograma que capturamos
                for pred in detections_json['predictions']:
                    x = int(pred['x'] - pred['width'] / 2)
                    y = int(pred['y'] - pred['height'] / 2)
                    w = int(pred['width'])
                    h = int(pred['height'])
                    label = f"{pred['class']} ({pred['confidence']:.2f})"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Actualizamos la ventana para que muestre los boxes (se borrará en el sig. fotograma)
                cv2.imshow("Vista Previa - Productor", frame)
                cv2.waitKey(1) 

            except Exception as e:
                print(f"Error al predecir: {e}")

    # Limpieza final
    cap.release()
    cv2.destroyAllWindows()
    print("Productor detenido.")

if __name__ == "__main__":
    main()