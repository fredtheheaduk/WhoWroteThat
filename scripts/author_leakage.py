import json
import re

INPUT_FILE = r"data/processed/chunks.jsonl"

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

matches = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        item = json.loads(line)

        author = item.get("author", "")
        text = item.get("text", "")

        norm_author = normalize(author)
        norm_text = normalize(text)

        if norm_author and norm_author in norm_text:
            matches.append({
                "index": i,
                "author": author,
                "snippet": text[:300]
            })

print(f"\nFound {len(matches)} possible leaks.\n")

for m in matches[:20]:
    print("=" * 80)
    print(f"Index: {m['index']}")
    print(f"Author: {m['author']}")
    print(f"Snippet:\n{m['snippet']}\n")