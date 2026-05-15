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



df = pd.read_csv("data/raw/population/blogtext.csv")

# Compute word counts per post
df["word_count"] = df["text"].astype(str).apply(lambda x: len(x.split()))

# Basic stats
mean_len = df["word_count"].mean()
std_len = df["word_count"].std()
min_len = df["word_count"].min()
max_len = df["word_count"].max()

print("📊 TEXT LENGTH STATISTICS")
print("-------------------------")
print(f"Mean word count: {mean_len:.2f}")
print(f"Std deviation:   {std_len:.2f}")
print(f"Min word count:  {min_len}")
print(f"Max word count:  {max_len}")

# Extra insight: percentiles
print("\n📈 Percentiles:")
for p in [50, 75, 90, 95, 99]:
    print(f"{p}th percentile: {np.percentile(df['word_count'], p):.2f}")

# main method “Only run this code if I execute this file directly from CMD”

# Count posts per author
author_counts = df["id"].value_counts()

# Basic stats
print("📊 POSTS PER AUTHOR STATS")
print("--------------------------")
print(f"Total authors: {len(author_counts)}")
print(f"Mean posts per author: {author_counts.mean():.2f}")
print(f"Min posts per author: {author_counts.min()}")
print(f"Max posts per author: {author_counts.max()}")

# Show most active authors
print("\n🔥 Top 10 most active authors:")
print(author_counts.head(10))

# Show least active authors
print("\n🧊 Bottom 10 least active authors:")
print(author_counts.tail(10))

# Optional: how many authors have at least N posts
for n in [1, 5, 10, 20, 50]:
    print(f"Authors with ≥ {n} posts: {(author_counts >= n).sum()}")

print(" ")
print("Filtered dataset info: ")
print(" ")

df = df[["id", "text"]]
df = df.groupby("id").filter(lambda x: len(x) >= 10)

print(df.head(4))
# main method “Only run this code if I execute this file directly from CMD”

print("Authors:", df["id"].nunique())
print("Posts:", len(df))

counts = df["id"].value_counts()

print(counts.describe())