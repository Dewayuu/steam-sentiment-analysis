import os
import sys

os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["hadoop.home.dir"] = "C:\\hadoop"
os.environ["SPARK_LOCAL_IP"] = "10.133.206.204"
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, regexp_replace
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, CountVectorizer, IDF

spark = SparkSession.builder \
    .appName("Preprocessing_MongoDB") \
    .master("spark://10.133.206.204:7077") \
    .config("spark.jars.packages", "org.mongodb.spark:mongo-spark-connector_2.12:3.0.1") \
    .config("spark.mongodb.input.uri", "mongodb+srv://dewayu:dewayu@steam-reviews.0jq0laa.mongodb.net/steam_reviews_db.raw_data") \
    .config("spark.mongodb.output.uri", "mongodb+srv://dewayu:dewayu@steam-reviews.0jq0laa.mongodb.net/steam_reviews_db.clean_data_spark") \
    .config("spark.driver.host", "10.133.206.204") \
    .config("spark.driver.port", "7078") \
    .config("spark.driver.blockManager.port", "7079") \
    .config("spark.blockManager.port", "7080") \
    .config("spark.network.timeout", "600s") \
    .config("spark.mongodb.input.partitioner", "MongoSamplePartitioner") \
    .config("spark.local.dir", "C:\\spark-temp") \
    .getOrCreate() 

print("\n" + "="*50)
print("Spark Session connected!")
print(f"Running Spark Version: {spark.version}")
print("="*50 + "\n")

# Load data mentah
df_raw = spark.read.format("mongo").load()
print("Sedang menghitung total data awal di MongoDB...")
print(f"Total data awal: {df_raw.count()}")

# Field relevan
df_clean = df_raw.select(
    col("recommendationid"),
    col("review").alias("original_text"),
    col("voted_up"),
    col("language"),
    col("author.playtime_at_review").alias("playtime"), 
    col("votes_up")                                     
)

# Handle missing values dan filter bahasa
df_clean = df_clean.filter(
    (col("original_text").isNotNull()) & 
    (col("language") == "english")
)

df_clean = df_clean.fillna({
    "playtime": 0,
    "votes_up": 0
})

# Text cleaning
df_clean = df_clean.withColumn("clean_text", lower(col("original_text")))

df_clean = df_clean.withColumn(
    "clean_text", 
    regexp_replace(col("clean_text"), "-", " ")
)

df_clean = df_clean.withColumn(
    "clean_text", 
    regexp_replace(col("clean_text"), "[\\r\\n]+", " ")
)

df_clean = df_clean.withColumn(
    "clean_text", 
    regexp_replace(col("clean_text"), "[^a-zA-Z ]", "")
)

df_clean = df_clean.withColumn(
    "clean_text", 
    regexp_replace(col("clean_text"), " +", " ")
)

df_clean = df_clean.filter(
    (col("clean_text").isNotNull()) & 
    (col("clean_text") != "") & 
    (col("clean_text") != " ")
)

# Tokenisasi dan stopwords remover
tokenizer = Tokenizer(inputCol="clean_text", outputCol="tokens")
df_tokenized = tokenizer.transform(df_clean)

remover = StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens")
df_final_clean = remover.transform(df_tokenized)

# Preview
print("Preview Hasil Preprocessing Lengkap:")
df_final_clean.select("original_text", "clean_text", "filtered_tokens", "playtime", "votes_up").show(3, truncate=40)

# Simpan ke MongoDB
final_count = df_final_clean.count()

if final_count > 0:
    df_to_save = df_final_clean.select(
        "recommendationid", 
        "original_text", 
        "clean_text", 
        "filtered_tokens",
        "voted_up",
        "playtime",
        "votes_up"
    )

    df_to_save.write \
        .format("mongo") \
        .mode("overwrite") \
        .save()

    print(f"Sukses! {final_count} data sampel berhasil diproses hingga Tokenisasi dan disimpan.")

    # TF
    cv = CountVectorizer(inputCol="filtered_tokens", outputCol="raw_features", vocabSize=5000)
    cv_model = cv.fit(df_final_clean) 
    df_tf = cv_model.transform(df_final_clean)

    # IDF
    idf = IDF(inputCol="raw_features", outputCol="features")
    idfModel = idf.fit(df_tf)
    df_tfidf = idfModel.transform(df_tf)

    df_tfidf.select("filtered_tokens", "features").show(20, truncate=False, vertical=True)

else:
    print("Gagal: Tidak ada data yang memenuhi kriteria untuk disimpan.")

spark.stop()