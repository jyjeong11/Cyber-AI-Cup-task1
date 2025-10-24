import os
import re
import json
import pandas as pd

from dotenv import load_dotenv
from openai import OpenAI

# env setup
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

JOB_ID_FINAL="ftjob-12kgF064i0Xb6H5lgQYhzSsX"  # replace with your actual job ID
# JOB_ID_FINAL="ftjob-12kgF064i0Xb6H5lgQYhzSsX"  # it's our final fine-tuning job id. If you want to verify that the results actually came from this task, you can use this model name with the API key provided.

job_status = client.fine_tuning.jobs.retrieve(JOB_ID_FINAL)

if job_status.status == "succeeded":
    fine_tuned_model = job_status.fine_tuned_model
    print(f"🎉 Fine-tuning completed! Model: {fine_tuned_model}")

# fine-tuned model name
FINE_TUNED_MODEL = fine_tuned_model

# load test dataset
def load_test_dataset():
    test_conversations = []

    with open("./datasets/test_conversation_final.jsonl", "r") as f:
        for line in f:
            data = json.loads(line.strip())
            messages = data["messages"]
            test_conversations.append(messages[0]["content"])  # user input

    return test_conversations

test_texts = load_test_dataset()

print(f"Loaded {len(test_texts)} test samples")

# extract prediction from model response
def extract_prediction(response):
    """Extract the predicted label (0 or 1) from model response string"""
    answer_match = re.search(r"Answer:\s*(\d+)", response)
    if answer_match:
        return int(answer_match.group(1))

    number_match = re.search(r"^\s*(\d+)", response)
    if number_match:
        return int(number_match.group(1))

    response_lower = response.lower()
    if "machine" in response_lower and "human" not in response_lower:
        return 1
    elif "human" in response_lower and "machine" not in response_lower:
        return 0

    return -1  # invalid

# generating predictions about test set
predictions = []
prediction_details = []

print("Generating predictions for test set...")
for i, test_text in enumerate(test_texts):
    if (i + 1) % 10 == 0:
        print(f"Processing sample {i+1}/{len(test_texts)}")

    messages = [
        {"role": "user", "content": test_text}
    ]

    try:
        response = client.chat.completions.create(
            model=FINE_TUNED_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=200
        )
        output_text = response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error at sample {i}: {e}")
        output_text = ""

    predicted_label = extract_prediction(output_text)

    predictions.append(predicted_label)
    prediction_details.append({
        "predicted_label": predicted_label,
        "response": output_text,
        "input": test_text

    })

print("\nPrediction generation completed!")
print(f"Valid predictions: {len([p for p in predictions if p != -1])}/{len(predictions)}")

valid_indices = [i for i, p in enumerate(predictions) if p != -1]
valid_predictions = [predictions[i] for i in valid_indices]

print(f"Using {len(valid_predictions)} valid predictions for evaluation")

if len(valid_predictions) > 0:
    results_df = pd.DataFrame([
        {
            "input_text": detail["input"],
            "predicted_label": detail["predicted_label"],
            "model_response": detail["response"]
        }
        for detail in prediction_details
    ])

    # save results to CSV
    results_df.to_csv("test_predictions.csv", index=False, encoding="utf-8-sig")

    print("\n✅ Predictions saved to 'test_predictions.csv'")

