from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text
from tqdm import tqdm
import pandas as pd
import torch

# pgvector support (PostgreSQL vector type)
from pgvector.sqlalchemy import Vector

# =========================================================
# SPEED / THREADING CONFIG
# =========================================================

# Helps CPU-side ops (NOT GPU, but avoids bottlenecks)
torch.set_num_threads(4)

# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_engine():
    """
    Connect to PostgreSQL database.
    IMPORTANT:
    - host = localhost works because SSH tunnel maps remote DB to local port
    """

    username = "postgres"
    password = os.environ["PGPASSWORD"]
    host = "localhost"   # SSH tunnel makes laptop DB appear local
    port = "5432"
    database = "blogs"

    return create_engine(
        f"postgresql+psycopg2://{username}:{password}@{host}:{port}/{database}"
    )

# =========================================================
# CONFIG
# =========================================================

# Batch size for GPU encoding
# GTX 1060 (3GB VRAM) → keep small for stability
BATCH_SIZE = 16

# =========================================================
# LOAD GPU MODEL
# =========================================================

model = SentenceTransformer(
    "intfloat/multilingual-e5-base",
    device="cuda" if torch.cuda.is_available() else "cpu"
)

# =========================================================
# DB SETUP (RUN ONCE)
# =========================================================

engine = get_engine()

with engine.begin() as conn:

    # Enable pgvector extension (vector support in Postgres)
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))

    # Create table for embeddings if not exists
    conn.execute(text("""
        CREATE TABLE IF NOT EXISTS chunk_sentence_embeddings (
            chunk_id BIGINT PRIMARY KEY,
            authorid TEXT,
            text TEXT,
            embedding vector(768)
        );
    """))

# =========================================================
# LOAD DATA (ONCE)
# =========================================================

print("Loading chunks...")

df = pd.read_sql("""
    SELECT chunk_id, authorid, text
    FROM chunks
""", engine)

print(f"Loaded {len(df)} chunks")

# =========================================================
# EMBEDDING + INSERT LOOP
# =========================================================

for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Embedding"):

    # Safe batch slicing (handles last partial batch)
    end = min(start + BATCH_SIZE, len(df))
    batch = df.iloc[start:end]

    # E5 requires prefix for semantic meaning
    texts = [f"passage: {x}" for x in batch["text"].tolist()]

    # =====================================================
    # GPU EMBEDDING STEP
    # =====================================================
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    # =====================================================
    # FORMAT ROWS FOR POSTGRES INSERT
    # =====================================================
    rows = [
        {
            "chunk_id": int(row.chunk_id),
            "authorid": str(row.authorid),
            "text": row.text,
            "embedding": embeddings[i].tolist()
        }
        for i, row in enumerate(batch.itertuples(index=False))
    ]

    # =====================================================
    # INSERT INTO POSTGRES (ONLY ONCE — FIXED)
    # =====================================================
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO chunk_sentence_embeddings
            (chunk_id, authorid, text, embedding)
            VALUES (:chunk_id, :authorid, :text, :embedding)
            ON CONFLICT (chunk_id) DO NOTHING
        """), rows)

# =========================================================
# CREATE VECTOR INDEX (RUN AFTER INSERTS)
# =========================================================

print("Creating HNSW index...")

with engine.begin() as conn:
    conn.execute(text("""
        CREATE INDEX IF NOT EXISTS chunk_sentence_embeddings_hnsw_idx
        ON chunk_sentence_embeddings
        USING hnsw (embedding vector_cosine_ops);
    """))

# =========================================================
# DONE
# =========================================================

print("DONE")