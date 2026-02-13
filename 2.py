import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import Tokenizer, NGram, MinHashLSH, CountVectorizer

# ========== 环境配置（提前初始化，避免冲突） ==========
# os.environ["JAVA_HOME"] = "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
os.environ["JAVA_HOME"] = "/Users/kai/java/jdk-17.0.2.jdk/Contents/Home"

def spark_text_deduplication():
    # ========== 1. 核心配置参数（集中管理，易调优） ==========
    INPUT_PATH = "test_input.txt"                # 输入文本文件路径
    NGRAM_SIZE = 5                               # 精确去重N-Gram长度
    JACCARD_THRESHOLD = 0.8                      # 近重复杰卡德距离阈值（0.8→相似度≥20%）
    SHINGLE_SIZE = 2                             # 分片长度（适配短文本）
    NUM_HASH_TABLES = 10                         # MinHash哈希表数量（提升精度）
    OUTPUT_SHOW_ROWS = 100                       # 显示结果行数

    # ========== 2. 创建SparkSession（优化配置） ==========
    spark = SparkSession.builder \
        .appName("MinimalDedup") \
        .master("local[*]") \
        .config("spark.driver.bindAddress", "127.0.0.1") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")  \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")  # 减少日志输出，只看关键信息

    # ========== 3. 加载原始数据（增加数据校验） ==========
    # 读取文本文件，处理空行
    df = spark.read.text(INPUT_PATH) \
        .withColumnRenamed("value", "text") \
        .filter(F.col("text").isNotNull()) \
        .filter(F.trim(F.col("text")) != "")  # 过滤空文本/全空格文本
    
    # 添加唯一ID，用于后续去重标识
    df = df.withColumn("id", F.monotonically_increasing_id()).cache()
    total_docs = df.count()
    print(f"【步骤3】加载原始数据：{total_docs} 条有效文档（已过滤空行）")
    if total_docs == 0:
        print("⚠️  无有效输入数据，程序退出")
        spark.stop()
        return

    # ========== 4. 基础精确去重（优化逻辑，增加调试） ==========
    # 4.1 分词：把文本拆成单词列表
    tokenizer = Tokenizer(inputCol="text", outputCol="tokens")
    tokenized_df = tokenizer.transform(df)

    # 4.2 生成N-Gram：把单词列表拆成固定长度的子串
    ngram = NGram(n=NGRAM_SIZE, inputCol="tokens", outputCol="ngrams")
    ngram_df = ngram.transform(tokenized_df)

    # 4.3 找出所有包含重复N-Gram的文档ID
    exploded_ngram = ngram_df.select("id", F.explode("ngrams").alias("ngram_str"))
    dup_ngrams = exploded_ngram.groupBy("ngram_str").count().filter("count > 1")
    dirty_docs = exploded_ngram.join(dup_ngrams, "ngram_str").select("id").distinct()
    dirty_docs_count = dirty_docs.count()

    # 4.4 过滤掉脏文档（含重复N-Gram的文档），得到干净文档
    df_exact = df.join(dirty_docs, "id", "left_anti").cache()
    exact_dedup_count = df_exact.count()
    print(f"【步骤4】精确去重后：{exact_dedup_count} 条文档（删除 {total_docs - exact_dedup_count} 条重复子串文档）")

    # ========== 5. 优化后的近重复去重（核心改进） ==========
    if exact_dedup_count == 0:
        print("⚠️  精确去重后无剩余文档，跳过近重复去重")
        df_final = df_exact
    else:
        # 5.1 文本归一化（关键！统一格式，提升相似度识别）
        df_normalized = df_exact.withColumn(
            "text_normalized",
            # 转小写 + 移除标点 + 合并多余空格
            F.regexp_replace(F.lower(F.col("text")), r"[^\w\s]", "")  # 移除非单词/空格字符
        ).withColumn(
            "text_normalized",
            F.regexp_replace(F.col("text_normalized"), r"\s+", " ")  # 合并多个空格为一个
        ).filter(F.trim(F.col("text_normalized")) != "")  # 过滤归一化后为空的文本
        df_normalized.show(OUTPUT_SHOW_ROWS, truncate=False)

        # 5.2 分词+生成短分片（适配短文本，提升检测精度）
        shingle_tokenizer = Tokenizer(inputCol="text_normalized", outputCol="tokens")
        shingle_ngram = NGram(n=SHINGLE_SIZE, inputCol="tokens", outputCol="shingles")
        shingle_df = shingle_tokenizer.transform(df_normalized)
        shingle_df = shingle_ngram.transform(shingle_df)
        # 过滤掉没有分片的文档（避免后续报错）
        shingle_df = shingle_df.filter(F.size("shingles") > 0).cache()
        shingle_valid_count = shingle_df.count()
        print(f"【步骤5】近重复预处理：{shingle_valid_count} 条有效分片文档")

        if shingle_valid_count == 0:
            df_final = df_exact
        else:
            # 5.3 向量化：扩大词汇表，确保所有分片都被收录
            cv = CountVectorizer(
                inputCol="shingles",
                outputCol="features",
                binary=True,       # 二进制向量（适配杰卡德相似度）
                minDF=1,           # 保留所有出现过的分片
                vocabSize=100000   # 扩大词汇表，避免分片丢失
            )
            cv_model = cv.fit(shingle_df)
            featurized_df = cv_model.transform(shingle_df)
            featurized_df.show(OUTPUT_SHOW_ROWS, truncate=False)



            # 5.4 用MinHash LSH找近重复文档对（优化配置）
            mh = MinHashLSH(
                inputCol="features",
                outputCol="hashes",
                numHashTables=NUM_HASH_TABLES,  # 增加哈希表，提升精度
                seed=42                         # 固定种子，结果可复现
            )
            # 自关联找相似文档对，保留距离值（便于调试）
            sim_df = mh.fit(featurized_df).approxSimilarityJoin(
                featurized_df, featurized_df, JACCARD_THRESHOLD, distCol="jaccard_distance"
            ).select(
                F.col("datasetA.id").alias("idA"),
                F.col("datasetB.id").alias("idB"),
                F.round(F.col("jaccard_distance"), 4).alias("jaccard_distance")  # 保留4位小数
            ).filter("idA < idB")  # 避免重复对和自关联

            # 打印相似文档对（调试关键）
            sim_count = sim_df.count()
            print(f"【步骤5】检测到 {sim_count} 对近重复文档：")
            if sim_count > 0:
                sim_df.show(OUTPUT_SHOW_ROWS, truncate=False)
            else:
                print("  无近重复文档对")

            # 5.5 过滤掉近重复文档
            duplicates_to_remove = sim_df.select("idB").distinct()
            df_final = df_exact.join(duplicates_to_remove, df_exact["id"] == duplicates_to_remove["idB"], "left_anti")
            near_dedup_count = df_final.count()
            print(f"【步骤5】近重复去重后：{near_dedup_count} 条文档（删除 {exact_dedup_count - near_dedup_count} 条近重复文档）")

    # ========== 6. 输出最终结果 ==========
    print("\n【最终去重结果】：")
    df_final.show(OUTPUT_SHOW_ROWS, truncate=False)
    print(f"\n📊 去重统计：原始 {total_docs} 条 → 精确去重后 {exact_dedup_count} 条 → 最终 {df_final.count()} 条")

    # 关闭Spark
    spark.stop()

# ========== 执行入口 ==========
if __name__ == "__main__":
    spark_text_deduplication()