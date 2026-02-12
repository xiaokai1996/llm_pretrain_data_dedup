from pyspark.sql import SparkSession
import os

print(f"JAVA_HOME environment variable: {os.environ.get('JAVA_HOME')}")

try:
    spark = SparkSession.builder \
        .appName("TextDeduplication") \
        .getOrCreate()
    print("SparkSession created successfully!")
    spark.stop()
except Exception as e:
    print(f"Error creating SparkSession: {e}")
