from transformers import AutoTokenizer, AutoModel
import torch
import json
from tqdm import tqdm
import os
import ctypes

# Load tokenizer: converts raw text into token IDs the model can understand
tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")

# Load pretrained XLM-R model (outputs contextual embeddings for each token)
model = AutoModel.from_pretrained("xlm-roberta-base")

# Choose GPU if available (CUDA), otherwise fall back to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Move model weights onto GPU/CPU so computation happens on correct device
model.to(device)

# Switch model into inference mode (disables training-specific behaviors like dropout)
model.eval()

# Prevent Windows from going to sleep or turning off display during long runs
ctypes.windll.kernel32.SetThreadExecutionState(0x80000002 | 0x00000001)


def process_batch(batch):
    # Extract plain text strings from batch items
    texts = [x["text"] for x in batch]

    # Extract corresponding IDs so we can map embeddings back later
    ids = [x["id"] for x in batch]

    # Tokenize all texts into tensors:
    # - input_ids: numeric tokens
    # - attention_mask: tells model which tokens are real vs padding
    tokens = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=384
    )

    # Move token tensors to GPU/CPU so model and data are on same device
    tokens = {k: v.to(device) for k, v in tokens.items()}

    # Disable gradient tracking (we are not training, only inference)
    with torch.no_grad():

        # Run forward pass through transformer
        outputs = model(**tokens)

        # Get last hidden states (token-level contextual embeddings)
        hidden = outputs.last_hidden_state

        # Attention mask expanded to match hidden state shape
        # (so padding tokens can be ignored in pooling)
        mask = tokens["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()

        # Apply mask so padding tokens contribute zero
        summed = (hidden * mask).sum(dim=1)

        # Count how many real tokens exist per sequence
        counts = mask.sum(dim=1).clamp(min=1e-9)

        # Mean pooling: convert token embeddings into one sentence embedding
        embeddings = summed / counts

    # Move embeddings back to CPU and convert to Python list for JSON writing
    return ids, embeddings.cpu().tolist()


# Input dataset: JSONL file where each line is {id, text}
input_file = r"data/processed/chunks.jsonl"

# Output file for embeddings (one JSON per line)
output_file = r"data/processed/xlmr_embeddings.jsonl"

# Number of samples processed together on GPU for efficiency
BATCH_SIZE = 16

# Temporary storage for current batch
batch = []

# Overwrite output file so every run starts clean
open(output_file, "w").close()

# Open input (read) and output (append)
with open(input_file, "r", encoding="utf-8") as fin, \
     open(output_file, "a", encoding="utf-8") as fout:

    # Iterate through dataset with progress bar
    for line in tqdm(fin, desc="Rebuilding embeddings"):

        # Convert JSON line into Python dictionary
        batch.append(json.loads(line))

        # Once enough samples are collected, process them together
        if len(batch) == BATCH_SIZE:

            # Run model inference on GPU for entire batch
            ids, embs = process_batch(batch)

            # Write each embedding as a separate JSON line
            for i in range(len(embs)):
                fout.write(json.dumps({
                    "id": ids[i],
                    "embedding": embs[i]
                }) + "\n")

            # Force write to disk immediately (prevents data loss on crash)
            fout.flush()

            # Clear batch memory before next cycle
            batch = []

    # Handle leftover items that didn’t fill a full batch
    if batch:

        # Run final inference batch
        ids, embs = process_batch(batch)

        # Write remaining embeddings
        for i in range(len(embs)):
            fout.write(json.dumps({
                "id": ids[i],
                "embedding": embs[i]
            }) + "\n")

        # Ensure final data is saved
        fout.flush()

# Finished processing dataset
print("Done.")

# Restore normal Windows power/sleep behavior
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

# Enable optional auto-shutdown after completion
overnight = True

if overnight:
    print("Shutting down in 60 seconds...")

    # Schedule system shutdown (gives time to cancel if needed)
    os.system("shutdown /s /t 60")