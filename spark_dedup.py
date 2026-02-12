from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import Tokenizer, NGram, MinHashLSH, CountVectorizer
from pyspark.ml import Pipeline
from pyspark.sql.window import Window
from pyspark.sql.types import StringType, ArrayType
import argparse

class ExactDedup:
    def __init__(self, spark, ngram_size=50):
        self.spark = spark
        self.ngram_size = ngram_size

    def process(self, df, text_col="text", id_col="id"):
        """
        Stage 1: Exact Substring Deduplication using N-Grams
        """
        print("Starting Exact Deduplication (N-Gram based)...")
        
        # 1. Tokenize
        tokenizer = Tokenizer(inputCol=text_col, outputCol="tokens")
        tokenized_df = tokenizer.transform(df)

        # 2. Generate N-Grams
        ngram = NGram(n=self.ngram_size, inputCol="tokens", outputCol="ngrams")
        ngram_df = ngram.transform(tokenized_df)

        # 3. Explode N-Grams to find duplicates
        # We hash the n-grams to save shuffle size (using MD5)
        exploded_df = ngram_df.select(
            id_col, 
            F.explode("ngrams").alias("ngram_str")
        ).withColumn("ngram_hash", F.md5("ngram_str"))

        # 4. Count N-Gram occurrences globally
        dup_counts = exploded_df.groupBy("ngram_hash").count().filter("count > 1")

        # 5. Identify documents containing duplicate N-Grams
        # If a document contains ANY duplicate 50-gram, we might want to flag it or remove the duplicate part.
        # For simplicity in document-level deduplication, we will flag the document.
        # Note: In a real "exact substring" system like the Rust one, we would only remove the substring.
        # But in Spark document-level workflows, it's common to drop the whole document or paragraph.
        # Here we implement a "dirty document" marking strategy.
        
        dirty_docs = exploded_df.join(dup_counts, "ngram_hash") \
            .select(id_col).distinct() \
            .withColumn("is_dirty", F.lit(True))

        # 6. Join back to original data
        clean_df = df.join(dirty_docs, id_col, "left_anti")
        
        print(f"Exact Dedup: Input {df.count()} docs, Output {clean_df.count()} docs")
        return clean_df

class NearDedup:
    def __init__(self, spark, shingle_size=3, minhash_seed=42, num_hashes=100, jaccard_threshold=0.2):
        self.spark = spark
        # Lowered shingle size to 3 to handle short texts better
        self.shingle_size = shingle_size
        self.minhash_seed = minhash_seed
        self.num_hashes = num_hashes
        self.jaccard_threshold = jaccard_threshold

    def process(self, df, text_col="text", id_col="id"):
        """
        Stage 2: Near-Duplicate Deduplication using MinHash LSH
        """
        print("Starting Near Deduplication (MinHash LSH)...")
        
        # 1. Tokenize (reusing logic but usually need words for shingles)
        tokenizer = Tokenizer(inputCol=text_col, outputCol="tokens")
        tokenized_df = tokenizer.transform(df)

        # 2. Shingling (N-Grams, usually N=5 or 9)
        ngram = NGram(n=self.shingle_size, inputCol="tokens", outputCol="shingles")
        shingled_df = ngram.transform(tokenized_df)

        # Filter out documents that are too short to have any shingles
        # If size(shingles) == 0, then the vector will be empty, causing MinHashLSH to crash
        shingled_df = shingled_df.filter(F.size(F.col("shingles")) > 0)

        # 3. Vectorization (CountVectorizer)
        # minDF=1 to ensure we keep features even for small datasets
        # binary=True is often better for MinHash (Set-based Jaccard)
        cv = CountVectorizer(inputCol="shingles", outputCol="features", vocabSize=1000000, minDF=1, binary=True)
        model = cv.fit(shingled_df)
        featurized_df = model.transform(shingled_df)

        # Double check: Filter out empty vectors that might have slipped through
        # (e.g. shingles exist but are not in vocabulary - unlikely with minDF=1 but possible if all are stop words etc)
        # Since UDFs can be flaky with PySpark local mode serialization, we try a simpler approach if possible.
        # But UDF is the standard way for Vector types. Let's retry the UDF with error handling or just rely on the shingle filter + minDF=1.
        # Actually, the previous crash was "Must have at least 1 non zero entry".
        # This means `features` vector was all zeros.
        # With minDF=1, this only happens if the document has NO shingles.
        # We already filtered `size(shingles) > 0`.
        # So let's add a UDF filter again but make it robust.
        
        @F.udf("boolean")
        def is_non_empty_vector(v):
            try:
                return v.numNonzeros() > 0
            except:
                return False

        featurized_df = featurized_df.filter(is_non_empty_vector(F.col("features")))

        # 4. MinHash LSH
        mh = MinHashLSH(inputCol="features", outputCol="hashes", numHashTables=5, seed=self.minhash_seed)
        model_mh = mh.fit(featurized_df)

        # 5. Find Similarity Join (Self-Join)
        # This returns pairs of (datasetA, datasetB) where distance < threshold
        # We look for duplicates, so distance (1-similarity) should be low (e.g. < 0.2 means > 80% similar)
        similarity_df = model_mh.approxSimilarityJoin(featurized_df, featurized_df, self.jaccard_threshold, distCol="JaccardDistance") \
            .select(
                F.col("datasetA." + id_col).alias("idA"), 
                F.col("datasetB." + id_col).alias("idB"), 
                F.col("JaccardDistance")
            ).filter("idA < idB") # Avoid duplicate pairs and self-loops

        # 6. Graph Connected Components to find clusters
        # We use a simple strategy here: for every pair (A, B), we mark B as a duplicate of A.
        # This is a greedy approach. For a true cluster analysis, we would need GraphFrames.
        # But for standard deduplication, simply dropping B is often sufficient.
        
        duplicates_to_remove = similarity_df.select("idB").distinct()
        
        # 7. Filter out duplicates
        clean_df = df.join(duplicates_to_remove, df[id_col] == duplicates_to_remove["idB"], "left_anti")

        print(f"Near Dedup: Input {df.count()} docs, Output {clean_df.count()} docs")
        return clean_df

class SparkDeduplicator:
    def __init__(self, spark):
        self.spark = spark

    def run(self, input_path, output_path):
        # Load Data
        # Reading text files as requested
        df = self.spark.read.text(input_path).withColumnRenamed("value", "text")
        
        # Add a unique ID column which is required by the deduplication logic
        df = df.withColumn("id", F.monotonically_increasing_id())
        
        df.cache()
        print(f"读取数据成功: Loaded {df.count()} documents.")
        df.printSchema()
        df.show(5, truncate=False)

        # Stage 1: Exact Substring Deduplication
        # Adjusted ngram_size to 5 to catch shorter duplicates in test data
        exact_deduper = ExactDedup(self.spark, ngram_size=5)
        df_stage1 = exact_deduper.process(df)
        df_stage1.cache()
        print(f"精确子串去重后文档数: {df_stage1.count()}")
        df_stage1.printSchema()
        df_stage1.show(5, truncate=False)


        # Stage 2: Near-Duplicate Deduplication
        near_deduper = NearDedup(self.spark)
        df_final = near_deduper.process(df_stage1)
        df_final.cache()
        print(f"近重复去重后文档数: {df_final.count()}")
        df_final.printSchema()
        df_final.show(5, truncate=False)


        # Save Results
        print(f"Saving {df_final.count()} documents to {output_path}...")
        df_final.write.mode("overwrite").parquet(output_path)
        print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spark Deduplication Pipeline")
    parser.add_argument("--input", type=str, required=True, help="Input HDFS path")
    parser.add_argument("--output", type=str, required=True, help="Output HDFS path")
    args = parser.parse_args()
    
    spark = SparkSession.builder \
        .appName("TextDeduplication") \
        .getOrCreate()
        
    deduper = SparkDeduplicator(spark)
    deduper.run(args.input, args.output)



"""
python3 spark_dedup.py --input test_input.txt --output test_output_spark_clean
"""