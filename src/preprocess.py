import numpy as np
import pandas as pd
from sqlalchemy import create_engine


# -----------------------------
# DB CONNECTION
# -----------------------------
def get_engine():

    username = "postgres"
    password = "Colour2002!"
    host = "localhost"
    port = "5432"
    database = "blogs"

    return create_engine(
        f"postgresql+psycopg2://{username}:{password}@{host}:{port}/{database}"
    )


# -----------------------------
# LOAD FROM POSTGRES
# -----------------------------
def load_data(engine):

    query = """
    SELECT authorid, text
    FROM blogtext
    """

    return pd.read_sql(query, engine)


# -----------------------------
# PREPROCESSING
# -----------------------------
def filter_valid_text(df):

    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df = df[df["text"].str.split().str.len() >= 5]

    return df


def filter_authors(df, min_posts):

    return df.groupby("authorid").filter(lambda x: len(x) >= min_posts)


# -----------------------------
# CHUNKING
# -----------------------------
def chunk_text(text, chunk_word_count=200, overlap=0.25):

    words = text.split()

    step = int(chunk_word_count * (1 - overlap))
    step = max(1, step)

    chunks = []

    for i in range(0, len(words), step):

        chunk_words = words[i:i + chunk_word_count]

        if len(chunk_words) < 50:
            continue

        chunks.append(" ".join(chunk_words))

    return chunks


# -----------------------------
# BUILD CHUNKS DATASET
# -----------------------------
def build_chunks(df):

    rows = []
    total = len(df)

    print(f"Starting chunking for {total} rows...")

    chunk_id = 0  # global chunk counter

    for i, row in enumerate(df.itertuples(index=False), start=1):

        if i % 1000 == 0:
            print(f"Processed {i}/{total} rows")

        chunks = chunk_text(row.text)

        for c in chunks:

            rows.append({
                "chunk_id": chunk_id,
                "authorid": row.authorid,
                "text": c
            })

            chunk_id += 1

    return pd.DataFrame(rows)


# -----------------------------
# SAVE TO POSTGRES
# -----------------------------
def save_chunks(engine, df_chunks):

    df_chunks.to_sql(
        "chunks",
        engine,
        if_exists="replace",
        index=False,
        method="multi",
        chunksize=500
    )

    print(f"Saved {len(df_chunks)} chunks to PostgreSQL")


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def main():

    engine = get_engine()

    print("Loading data...", flush=True)
    df = load_data(engine)

    print("Filtering text...")
    df = filter_valid_text(df)

    print("Filtering authors...")
    df = filter_authors(df, 10)

    print("Chunking...")
    df_chunks = build_chunks(df)

    print(f"Total chunks: {len(df_chunks)}")

    print("Saving to PostgreSQL...")
    save_chunks(engine, df_chunks)

    print("DONE 🚀")


if __name__ == "__main__":
    main()