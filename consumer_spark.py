from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, sum as spark_sum, count, avg, max as spark_max
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType, ArrayType

print("\n" + "="*70)
print("🚀 CONSUMIDOR SPARK - Droplet spark-01")
print("="*70)

# Crear SparkSession
spark = SparkSession.builder \
    .appName("DetectorFrutasConsumer") \
    .master("local[*]") \
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0") \
    .config("spark.sql.streaming.checkpointLocation", "./checkpoint") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("✅ Spark Session iniciada")

# Schema del JSON
schema_deteccion = StructType([
    StructField("fruta", StringType(), True),
    StructField("confianza", DoubleType(), True),
    StructField("precio_estimado", DoubleType(), True),
    StructField("timestamp", StringType(), True)
])

schema_mensaje = StructType([
    StructField("detecciones", ArrayType(schema_deteccion), True),
    StructField("total_frutas", IntegerType(), True),
    StructField("total_precio", DoubleType(), True),
    StructField("timestamp", StringType(), True),
    StructField("captura_id", IntegerType(), True)
])

# CONFIGURACIÓN PARA TUS DROPLETS
# kafka-02 IP privada: 10.128.0.6
# Puerto: 9093
KAFKA_BROKER = "10.128.0.6:9093"
KAFKA_TOPIC = "frutas-detecciones"

print(f"📡 Kafka Broker (VPC privado): {KAFKA_BROKER}")
print(f"📨 Topic: {KAFKA_TOPIC}")

# Leer stream de Kafka
df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", KAFKA_BROKER) \
    .option("subscribe", KAFKA_TOPIC) \
    .option("startingOffsets", "latest") \
    .load()

print("✅ Conectado a Kafka. Esperando mensajes...\n")

# Parsear JSON
df_parsed = df.selectExpr("CAST(value AS STRING) as json") \
    .select(from_json(col("json"), schema_mensaje).alias("data")) \
    .select("data.*")

# Explotar array de detecciones
df_detecciones = df_parsed.selectExpr("explode(detecciones) as deteccion", "timestamp", "captura_id") \
    .select("deteccion.*", "timestamp", "captura_id")

# Query 1: Detecciones en tiempo real
print("📊 Query 1: Detecciones individuales")
query1 = df_detecciones.writeStream \
    .outputMode("append") \
    .format("console") \
    .option("truncate", False) \
    .start()

# Query 2: Estadísticas por fruta
print("📊 Query 2: Estadísticas agregadas (cada 30 seg)")
estadisticas = df_detecciones.groupBy("fruta") \
    .agg(
        count("*").alias("cantidad"),
        spark_sum("precio_estimado").alias("total_precio"),
        avg("confianza").alias("confianza_promedio"),
        spark_max("confianza").alias("max_confianza")
    )

query2 = estadisticas.writeStream \
    .outputMode("complete") \
    .format("console") \
    .option("truncate", False) \
    .trigger(processingTime="30 seconds") \
    .start()

print("\n" + "="*70)
print("🎉 CONSUMIDOR EJECUTÁNDOSE")
print("="*70)
print("⏹  Ctrl+C para detener")
print("="*70 + "\n")

try:
    query1.awaitTermination()
except KeyboardInterrupt:
    print("\n\n🛑 Deteniendo consumidor...")
    query1.stop()
    query2.stop()
    spark.stop()
    print("✅ Consumidor detenido.\n")