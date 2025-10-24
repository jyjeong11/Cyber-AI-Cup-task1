import json
import pandas as pd

CSV_PATH = "./test_predictions.csv"   # predictions CSV
JSON_PATH = "./datasets/test_conversations_detailed.json" # original JSON
OUTPUT_PATH = "./matched_results.csv" # results CSV

# load predictions CSV
df = pd.read_csv(CSV_PATH)

# load JSON (assuming list format)
with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# convert JSON to content -> filename mapping dictionary
content_to_filename = {}
for item in data:
    msgs = item.get("messages", [])
    content = " ".join([m.get("content", "") for m in msgs]) if msgs else ""
    content_to_filename[content.strip()] = item.get("filename")

# perform matching
matched_rows = []
for _, row in df.iterrows():
    input_text = str(row["input_text"]).strip()
    label = row.get("predicted_label", None)

    filename = content_to_filename.get(input_text)
    if filename:
        matched_rows.append({
            "filename": filename,
            "predicted_label": label
        })

# save results to CSV
out_df = pd.DataFrame(matched_rows)
out_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

print(f"✅ Matched results saved to {OUTPUT_PATH}")
