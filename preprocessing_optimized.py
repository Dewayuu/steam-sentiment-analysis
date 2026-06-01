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
from pyspark import StorageLevel

spark = SparkSession.builder \
    .appName("Preprocessing_MongoDB") \
    .master("spark://10.133.206.204:7077") \
    .config("spark.jars.packages", "org.mongodb.spark:mongo-spark-connector_2.12:3.0.1") \
    .config("spark.mongodb.input.uri", "mongodb+srv://dewayu:dewayu@steam-reviews.0jq0laa.mongodb.net/steam_reviews_db.raw_data") \
    .config("spark.mongodb.output.uri", "mongodb+srv://dewayu:dewayu@steam-reviews.0jq0laa.mongodb.net/steam_reviews_db.clean_data_spark") \
    .config("spark.driver.host", "10.133.206.204") \
    .config("spark.network.timeout", "800s") \
    .config("spark.mongodb.input.partitioner", "MongoSamplePartitioner") \
    .config("spark.mongodb.input.partitionerOptions.partitionSizeMB", "16") \
    .config("spark.local.dir", "C:\\spark-temp") \
    .getOrCreate() 

print("\n" + "="*50)
print("Spark Session connected!")
print(f"Running Spark Version: {spark.version}")
print("="*50 + "\n")

# Load data mentah
df_raw = spark.read.format("mongo").load()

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
df_final_clean = df_clean \
    .withColumn("clean_text", lower(col("original_text"))) \
    .withColumn("clean_text", regexp_replace(col("clean_text"), "-", " ")) \
    .withColumn("clean_text", regexp_replace(col("clean_text"), "[\\r\\n]+", " ")) \
    .withColumn("clean_text", regexp_replace(col("clean_text"), "[^a-zA-Z ]", "")) \
    .withColumn("clean_text", regexp_replace(col("clean_text"), " +", " ")) \
    .filter((col("clean_text").isNotNull()) & (col("clean_text") != "") & (col("clean_text") != " "))

# Tokenisasi dan stopwords remover
tokenizer = Tokenizer(inputCol="clean_text", outputCol="tokens")
df_tokenized = tokenizer.transform(df_final_clean)

remover = StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens")
df_res = remover.transform(df_tokenized)

df_res.persist(StorageLevel.MEMORY_ONLY)

# Preview
print("Preview Hasil Preprocessing Lengkap:")
df_res.select("original_text", "clean_text", "filtered_tokens", "playtime", "votes_up").show(3, truncate=40)

# Simpan ke MongoDB

df_to_save = df_res.select(
    "recommendationid", "original_text", "clean_text", "filtered_tokens", "voted_up", "playtime", "votes_up"
)

print("Memulai proses penyimpanan ke MongoDB Atlas...")
df_to_save.write.format("mongo").mode("overwrite").save()
print("Sukses! Data preprocessing berhasil disimpan.")

cv = CountVectorizer(inputCol="filtered_tokens", outputCol="raw_features", vocabSize=5000)
cv_model = cv.fit(df_res) 
df_tf = cv_model.transform(df_res)

idf = IDF(inputCol="raw_features", outputCol="features")
idfModel = idf.fit(df_tf)
df_tfidf = idfModel.transform(df_tf)

print("Hasil Analisis Fitur TF-IDF Cluster:")
df_tfidf.select("filtered_tokens", "features").show(5, truncate=40)

# Bebaskan memori RAM kembali
df_res.unpersist()

spark.stop()