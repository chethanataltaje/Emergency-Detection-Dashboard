from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import StructType, StringType
from model import predict
import pandas as pd
import csv

spark = SparkSession.builder.appName("EmergencyDetection").getOrCreate()

schema = StructType().add("text", StringType())

df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "emergency_topic") \
    .load()

json_df = df.selectExpr("CAST(value AS STRING)")
parsed_df = json_df.select(from_json(col("value"), schema).alias("data")).select("data.*")

def process_batch(batch_df, epoch_id):
    rows = batch_df.collect()
    results = []

    for row in rows:
        res = predict(row['text'])
        results.append(res | {"text": row['text']})

    if results:
        pd.DataFrame(results).to_csv(
            "output.csv",
            mode='a',
            header=False,
            index=False,
            quoting=csv.QUOTE_ALL
        )

query = parsed_df.writeStream.foreachBatch(process_batch).start()
query.awaitTermination()