import os
import json
from openai import OpenAI
from dotenv import load_dotenv

# env setup
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# data loading
def load_custom_dataset():
    conversations = []

    # Load training data
    print("Loading training data...")
    with open("./datasets/finetuning_dataset_train.jsonl", "r") as f:
        train_count = 0
        for line in f:
            data = json.loads(line.strip())
            conversations.append(data["messages"])
            train_count += 1

    # Load validation data
    print("Loading validation data...")
    with open("./datasets/finetuning_dataset_val.jsonl", "r") as f:
        val_count = 0
        for line in f:
            data = json.loads(line.strip())
            conversations.append(data["messages"])
            val_count += 1

    print(f"Loaded {train_count} training conversations")
    print(f"Loaded {val_count} validation conversations")
    print(f"Total: {len(conversations)} conversations (train+val)")

    return conversations

conversations = load_custom_dataset()
print("\nSample conversation:")
print(conversations[0])  # sample

# data upload on OpenAI
print("\nUploading training file to OpenAI...")

# train data and validation data upload
train_file = client.files.create(
    file=open("./datasets/finetuning_dataset_train.jsonl", "rb"),
    purpose="fine-tune"
)

val_file = client.files.create(
    file=open("./datasets/finetuning_dataset_val.jsonl", "rb"),
    purpose="fine-tune"
)

# generate fine-tuning job
fine_tune = client.fine_tuning.jobs.create(
    training_file=train_file.id,
    validation_file=val_file.id,
    model="gpt-3.5-turbo",
    suffix="final",
    seed=77598969
)

print(f"\nStarted fine-tuning job: {fine_tune.id}")


