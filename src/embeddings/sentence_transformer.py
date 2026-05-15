# =========================================================
# IMPORTS
# =========================================================

# SentenceTransformer:
# High-level library designed specifically for generating
# semantic embeddings for search, clustering, retrieval, etc.
from sentence_transformers import SentenceTransformer

# Torch:
# Used for GPU acceleration and tensor operations
import torch

# Functional utilities from PyTorch
# (not heavily used here but useful for normalization/etc.)
import torch.nn.functional as F

# PostgreSQL database driver
import psycopg2

# Enables pgvector support inside psycopg2
# so numpy arrays can be inserted as vector types
from pgvector.psycopg2 import register_vector

# Progress bar utility
from tqdm import tqdm

# JSON parser
import json

# Used for preventing Windows sleep during long runs
import ctypes


# =========================================================
# CONFIGURATION
# =========================================================

# Input JSONL file.
#
# Expected format:
#
# {"id": "123", "text": "some text"}
# {"id": "124", "text": "another text"}
#
INPUT_FILE = r"data/processed/chunks.jsonl"

# PostgreSQL connection settings
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "embeddings",
    "user": "postgres",
    "password": "your_password"
}

# Number of texts processed together on GPU.
#
# Larger batch sizes:
# - improve GPU efficiency
# - increase throughput
# - use more VRAM
#
# Good starting values:
# 32, 64, 128
#
BATCH_SIZE = 64


# =========================================================
# PREVENT WINDOWS FROM SLEEPING
# =========================================================

# Long embedding jobs can run for hours.
#
# This prevents:
# - monitor sleep
# - system sleep
#
# while the script is running.
#
ctypes.windll.kernel32.SetThreadExecutionState(
    0x80000002 | 0x00000001
)


# =========================================================
# CHOOSE CPU OR GPU
# =========================================================

# If CUDA is available:
# -> use GPU
#
# otherwise:
# -> fall back to CPU
#
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

# multilingual-e5-base is an excellent multilingual
# semantic retrieval model.
#
# It performs MUCH better for embeddings than using
# raw transformer hidden states directly.
#
# This model is specifically trained for:
# - semantic similarity
# - retrieval
# - search
# - ranking
#
model = SentenceTransformer(
    "intfloat/multilingual-e5-base",
    device=device
)


# =========================================================
# ENABLE FLOAT16 INFERENCE
# =========================================================

# float16 cuts GPU memory usage roughly in half.
#
# Benefits:
# - lower VRAM usage
# - faster inference
# - larger batches possible
#
# This is inference only (not training),
# so precision loss is usually tiny.
#
if device.type == "cuda":
    model = model.half()


# =========================================================
# CONNECT TO POSTGRES
# =========================================================

# Open PostgreSQL connection
conn = psycopg2.connect(**DB_CONFIG)

# Register pgvector support so vector arrays
# can be inserted automatically
register_vector(conn)

# Create cursor for executing SQL
cur = conn.cursor()


# =========================================================
# ENABLE PGVECTOR EXTENSION
# =========================================================

# pgvector adds vector similarity search to PostgreSQL.
#
# This only runs once safely because of:
# IF NOT EXISTS
#
cur.execute("""
CREATE EXTENSION IF NOT EXISTS vector;
""")


# =========================================================
# CREATE TABLE
# =========================================================

# vector(768)
# means:
# -> fixed-length embedding vectors
# -> each embedding contains 768 dimensions
#
# Table columns:
#
# id
#   unique identifier
#
# text
#   original text chunk
#
# embedding
#   semantic embedding vector
#
cur.execute("""
CREATE TABLE IF NOT EXISTS embeddings (

    id TEXT PRIMARY KEY,

    text TEXT,

    embedding vector(768)

);
""")

# Save schema changes
conn.commit()


# =========================================================
# BATCH STORAGE
# =========================================================

# Temporary in-memory batch
batch = []


# =========================================================
# EMBEDDING FUNCTION
# =========================================================

def process_batch(batch_items):

    # -----------------------------------------------------
    # Extract IDs
    # -----------------------------------------------------

    # Store identifiers separately
    ids = [x["id"] for x in batch_items]


    # -----------------------------------------------------
    # Prepare texts
    # -----------------------------------------------------

    # E5 models expect instruction prefixes.
    #
    # "passage:" is used for indexing documents.
    #
    # If querying later:
    # -> use "query:"
    #
    texts = [
        f"passage: {x['text']}"
        for x in batch_items
    ]


    # -----------------------------------------------------
    # Generate embeddings
    # -----------------------------------------------------

    # normalize_embeddings=True is VERY important.
    #
    # This L2-normalizes vectors.
    #
    # Benefits:
    # - better cosine similarity
    # - faster ANN search
    # - more stable retrieval quality
    #
    embeddings = model.encode(

        texts,

        # Internal inference batch size
        batch_size=BATCH_SIZE,

        # Return torch tensors instead of Python lists
        convert_to_tensor=True,

        # Normalize vectors to unit length
        normalize_embeddings=True,

        # Hide nested progress bar
        show_progress_bar=False
    )


    # -----------------------------------------------------
    # Convert back to float32
    # -----------------------------------------------------

    # pgvector typically expects float32 vectors.
    #
    # Even though inference used float16 internally,
    # storing float32 avoids compatibility problems.
    #
    embeddings = embeddings.float()


    # -----------------------------------------------------
    # Move tensors from GPU -> CPU
    # -----------------------------------------------------

    # PostgreSQL insertion happens on CPU,
    # so vectors must leave GPU memory.
    #
    # numpy() is MUCH more efficient than .tolist()
    #
    return ids, texts, embeddings.cpu().numpy()


# =========================================================
# MAIN PROCESSING LOOP
# =========================================================

# Open dataset
with open(INPUT_FILE, "r", encoding="utf-8") as fin:

    # Iterate through dataset line-by-line
    for line in tqdm(fin, desc="Embedding"):

        # Parse JSON line
        batch.append(json.loads(line))


        # -------------------------------------------------
        # Process full batch
        # -------------------------------------------------

        if len(batch) >= BATCH_SIZE:

            # Generate embeddings
            ids, texts, embeddings = process_batch(batch)

            # Storage rows for SQL insertion
            rows = []

            # Build SQL tuples
            for i in range(len(ids)):

                rows.append((
                    str(ids[i]),
                    texts[i],
                    embeddings[i]
                ))


            # -------------------------------------------------
            # Bulk insert
            # -------------------------------------------------

            # executemany is MUCH faster than inserting
            # rows individually.
            #
            # ON CONFLICT prevents duplicate crashes.
            #
            cur.executemany("""

                INSERT INTO embeddings (

                    id,
                    text,
                    embedding

                )

                VALUES (%s, %s, %s)

                ON CONFLICT (id)
                DO NOTHING

            """, rows)

            # Save inserted rows
            conn.commit()

            # Reset batch
            batch = []


    # =====================================================
    # HANDLE FINAL PARTIAL BATCH
    # =====================================================

    # The dataset may not divide evenly by batch size.
    #
    # Process leftovers here.
    #
    if batch:

        ids, texts, embeddings = process_batch(batch)

        rows = []

        for i in range(len(ids)):

            rows.append((
                str(ids[i]),
                texts[i],
                embeddings[i]
            ))

        cur.executemany("""

            INSERT INTO embeddings (

                id,
                text,
                embedding

            )

            VALUES (%s, %s, %s)

            ON CONFLICT (id)
            DO NOTHING

        """, rows)

        conn.commit()


# =========================================================
# CREATE HNSW INDEX
# =========================================================

print("Creating HNSW index...")


# HNSW:
# Hierarchical Navigable Small World graph
#
# This is one of the best ANN
# (Approximate Nearest Neighbor) indexes.
#
# Benefits:
# - extremely fast similarity search
# - good recall
# - scalable
#
# vector_cosine_ops:
# -> cosine similarity distance metric
#
cur.execute("""

CREATE INDEX IF NOT EXISTS embeddings_hnsw_idx

ON embeddings

USING hnsw (
    embedding vector_cosine_ops
);

""")

conn.commit()


# =========================================================
# CLEANUP
# =========================================================

# Close database cursor
cur.close()

# Close database connection
conn.close()


# =========================================================
# RESTORE NORMAL WINDOWS POWER BEHAVIOR
# =========================================================

ctypes.windll.kernel32.SetThreadExecutionState(
    0x80000000
)


# =========================================================
# FINISHED
# =========================================================

print("Done.")