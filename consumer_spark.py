from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, sum as spark_sum, count
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType, ArrayType

# Crear SparkSession
spark = SparkSession.builder \
    .appName("DetectorFrutasConsumer") \
    .master("local[*]") \
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("Spark Session iniciada")

# Schema de entrada (debe coincidir con el JSON que envías)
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
    StructField("timestamp", StringType(), True)
])

# Leer stream de Kafka
df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9093") \
    .option("subscribe", "frutas-detecciones") \
    .option("startingOffsets", "latest") \
    .load()

print("Conectado a Kafka. Esperando mensajes...")

# Parsear el JSON
df_parsed = df.selectExpr("CAST(value AS STRING) as json") \
    .select(from_json(col("json"), schema_mensaje).alias("data")) \
    .select("data.*")

# Explotar el array de detecciones
df_detecciones = df_parsed.selectExpr("explode(detecciones) as deteccion", "timestamp") \
    .select("deteccion.*", "timestamp")

# Procesamiento 1: Mostrar cada detección
query1 = df_detecciones.writeStream \
    .outputMode("append") \
    .format("console") \
    .option("truncate", False) \
    .start()

# Procesamiento 2: Estadísticas por tipo de fruta (ventana de 1 minuto)
estadisticas = df_detecciones.groupBy("fruta") \
    .agg(
        count("*").alias("cantidad"),
        spark_sum("precio_estimado").alias("total_precio")
    )

query2 = estadisticas.writeStream \
    .outputMode("complete") \
    .format("console") \
    .option("truncate", False) \
    .trigger(processingTime="30 seconds") \
    .start()

print("\n" + "="*70)
print("CONSUMIDOR SPARK EJECUTÁNDOSE")
print("="*70)
print("Mostrando:")
print("   1. Cada detección en tiempo real")
print("   2. Estadísticas agregadas cada 30 segundos")
print("\nPresiona Ctrl+C para detener")
print("="*70 + "\n")

# Esperar a que terminen las queries
query1.awaitTermination()
query2.awaitTermination()
