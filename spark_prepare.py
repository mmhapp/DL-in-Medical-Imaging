import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pathlib import Path
import medmnist
import numpy as np
from medmnist import INFO
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, FloatType, IntegerType, StructField, StructType

DATA_FLAG = "pneumoniamnist"
OUT_DIR = Path("data")


def export_split_to_records(split: str):
    """Convert a MedMNIST split into lightweight Python rows for Spark."""
    dataset_class = getattr(medmnist, INFO[DATA_FLAG]["python_class"])
    ds = dataset_class(split=split, download=True)

    rows = []
    for idx in range(len(ds)):
        img, label = ds[idx]
        arr = np.asarray(img, dtype=np.float32).squeeze()  # shape (28, 28)
        rows.append((
            int(idx),
            split,
            int(np.asarray(label).ravel()[0]),
            int(arr.shape[0]),
            int(arr.shape[1]),
            float(arr.mean()),
            float(arr.std()),
            arr.ravel().tolist(),
        ))
    return rows


def main():
    spark = (
        SparkSession.builder
        .appName("PneumoniaMNIST-Spark-Prep")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    schema = StructType([
        StructField("idx", IntegerType(), nullable=False),
        StructField("split", IntegerType(), nullable=True),  # overridden below as StringType
    ])
    # Define explicit schema with split as StringType
    from pyspark.sql.types import ArrayType, StringType
    schema = StructType([
        StructField("idx", IntegerType(), nullable=False),
        StructField("split", StringType(), nullable=False),
        StructField("label", IntegerType(), nullable=False),
        StructField("height", IntegerType(), nullable=False),
        StructField("width", IntegerType(), nullable=False),
        StructField("mean_px", FloatType(), nullable=False),
        StructField("std_px", FloatType(), nullable=False),
        StructField("pixels", ArrayType(FloatType()), nullable=False),
    ])

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        raw_rows = export_split_to_records(split)
        df = spark.createDataFrame(raw_rows, schema=schema)

        # Laadunvarmistus: varmista kuvakoko ja poista mahdolliset täysin nollakontrastiset kuvat
        cleaned = df.filter(
            (F.col("height") == 28)
            & (F.col("width") == 28)
            & (F.col("std_px") > 1e-4)
        )

        # Koostetilastot Sparkilla (luokkajakauma ja kirkkaus)
        summary = (
            cleaned.groupBy("split", "label")
            .agg(
                F.count("*").alias("count"),
                F.round(F.avg("mean_px"), 2).alias("avg_intensity"),
                F.round(F.avg("std_px"), 2).alias("avg_contrast"),
            )
            .orderBy("label")
        )
        print(f"=== {split.upper()} summary (Spark) ===")
        summary.show(truncate=False)

        # Tallenna Parquet ilman raskasta pixels-saraketta erilliseen metadata-raporttiin
        # ja tallenna varsinainen datasetti Parquet-muotoon
        split_path = str(OUT_DIR / split)
        cleaned.write.mode("overwrite").parquet(split_path)

    spark.stop()
    print(f"Valmis. Parquet-aineistot tallennettu kansioon: {OUT_DIR}")


if __name__ == "__main__":
    main()