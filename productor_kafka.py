import cv2
import json
from roboflow import Roboflow
from kafka import KafkaProducer
from datetime import datetime

# --- CONFIGURACIÓN ---
ROBOFLOW_API_KEY = "yDpqziar9kiqdBegCjVC"
KAFKA_BROKER = "134.199.192.234:9093" 
KAFKA_TOPIC = "frutas-detecciones"

# Configura tu modelo de Roboflow
rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace("detectorfrutasp").project("fruit-cvwlh-engmw")
model = project.version(2).model

# Mapeo de precios
precios = {
    "Apple": 1.50,
    "Mango": 1.80,
    "Orange": 1.20,
    "Pear": 3.00,
    "Watermelon": 18.00,
}

# Inicializar productor de Kafka
try:
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BROKER,
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    print(f"Conectado a Kafka en {KAFKA_BROKER}")
except Exception as e:
    print(f"Error al conectar con Kafka: {e}")
    exit(1)

# --- FIN CONFIGURACIÓN ---


def procesar_detecciones(detections_json):
    """
    Recorre las detecciones de Roboflow y las enriquece con precios.
    """
    resultados_limpios = []
    
    for pred in detections_json['predictions']:
        fruta = pred['class']
        confianza = pred['confidence']
        precio = precios.get(fruta, 0.0)
        
        resultado = {
            "fruta": fruta,
            "confianza": confianza,
            "precio_estimado": precio,
            "timestamp": datetime.now().isoformat()
        }
        resultados_limpios.append(resultado)
        
    return resultados_limpios


def enviar_a_kafka(datos):
    """
    Envía los datos a Kafka
    """
    try:
        future = producer.send(KAFKA_TOPIC, value=datos)
        result = future.get(timeout=10)
        print(f"Mensaje enviado a Kafka - Topic: {result.topic}, Partition: {result.partition}")
        return True
    except Exception as e:
        print(f"Error al enviar a Kafka: {e}")
        return False


def main():
    print("\n--- INICIANDO PRODUCTOR CON KAFKA ---")
    print(f"📡 Kafka Broker: {KAFKA_BROKER}")
    print(f"📨 Topic: {KAFKA_TOPIC}")
    print(" [s] = Detectar fruta y enviar a Kafka")
    print(" [q] = Salir")
    print("---------------------------------------")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Mostramos el video EN VIVO
        cv2.putText(frame, "Apunta y presiona 's' para detectar", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Vista Previa - Productor Kafka", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Cerrando productor...")
            break

        if key == ord('s'):
            print("\n[CAPTURADO] Fotograma tomado. Enviando a Roboflow...")
            
            cv2.imwrite("capture.jpg", frame)
            
            overlay = frame.copy()
            cv2.putText(overlay, "Procesando...", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Vista Previa - Productor Kafka", overlay)
            cv2.waitKey(1)

            try:
                # Detección con Roboflow
                detections_json = model.predict("capture.jpg", confidence=40, overlap=30).json()
                
                resultados = procesar_detecciones(detections_json)

                if resultados:
                    print("--- DETECCIONES ENCONTRADAS ---")
                    print(json.dumps(resultados, indent=2))
                    
                    # ENVIAR A KAFKA
                    mensaje = {
                        "detecciones": resultados,
                        "total_frutas": len(resultados),
                        "total_precio": sum([r['precio_estimado'] for r in resultados]),
                        "timestamp": datetime.now().isoformat()
                    }
                    
                    if enviar_a_kafka(mensaje):
                        print("Datos enviados correctamente a Kafka\n")
                    else:
                        print("Fallo al enviar a Kafka\n")
                else:
                    print("[RESULTADO] No se detectó ninguna fruta en esta captura.\n")
                
                # Dibujamos las cajas
                for pred in detections_json['predictions']:
                    x = int(pred['x'] - pred['width'] / 2)
                    y = int(pred['y'] - pred['height'] / 2)
                    w = int(pred['width'])
                    h = int(pred['height'])
                    label = f"{pred['class']} (${precios.get(pred['class'], 0)})"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x, y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                cv2.imshow("Vista Previa - Productor Kafka", frame)
                cv2.waitKey(1) 

            except Exception as e:
                print(f"Error al predecir: {e}")

    # Limpieza final
    cap.release()
    cv2.destroyAllWindows()
    producer.close()
    print("Productor detenido.")


if __name__ == "__main__":
    main()
