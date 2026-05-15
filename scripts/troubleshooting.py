import json

# Path to your JSONL file
input_file = r"data/processed/chunks.jsonl"

with open(input_file, "r", encoding="utf-8") as f:

    for line_number, line in enumerate(f, start=1):

        try:
            item = json.loads(line)

        except json.JSONDecodeError as e:

            print(f"\nJSON ERROR ON LINE: {line_number}")
            print(f"Error: {e}")

            print("\nBROKEN LINE:")
            print(line[:2000])  # print first 2000 chars

            break