import kagglehub
import os

path = kagglehub.dataset_download("rtatman/blog-authorship-corpus")

print("Dataset folder:", path)
print("Files inside:")
print(os.listdir(path))