#raw files
 #  ↓
#preprocessing (YOU)
 #  ↓
#clean 200-word chunks + author labels
  # ↓
#tokenizer (BERT later)
 #  ↓
#embeddings

import numpy as np
import os
import json
import pandas as pd

def load_data():
    df = pd.read_csv("data/raw/population/blogtext.csv")
    df = df[["authorId", "text"]]   # do it once here
    return df


def filter_valid_text(df):
    # remove null
    df = df.dropna(subset=["text"])

    # strip whitespace
    df["text"] = df["text"].str.strip()

    # remove empty
    df = df[df["text"] != ""]

    # remove very short texts
    df = df[df["text"].str.split().str.len() >= 5]

    return df


def filter_authors(df, min_posts):
    df = df.groupby("authorId").filter(lambda x: len(x) >= min_posts)
    return df


def chunk_text(text, chunk_word_count=200, overlap=0.25):
    words = text.split()

    # compute step size
    step = int(chunk_word_count * (1 - overlap))
    step = max(1, step)  # safety guard

    chunks = []

    for i in range(0, len(words), step):
        chunk_words = words[i:i + chunk_word_count]

        # discard tiny chunks
        if len(chunk_words) < 50:
            continue

        chunk = " ".join(chunk_words)
        chunks.append(chunk)

    return chunks


def save_jsonl(dataset, path="data/processed/chunks.jsonl"):
    with open(path, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item) + "\n")
    

def main():

    df = load_data()
    df = filter_valid_text(df)
    df = filter_authors(df, 10)

    for _, row in df.iterrows():

        save_author(row["authorId"])

        chunks = chunk_text(row["text"])

        for c in chunks:

            save_blog_chunk(
                author_id=row["authorId"],
                text=c
            )


if __name__ == "__main__":
    main()


# main method “Only run this code if I execute this file directly from CMD”
