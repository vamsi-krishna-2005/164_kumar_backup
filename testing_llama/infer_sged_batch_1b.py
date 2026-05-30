import torch
import json
import re
from tqdm import tqdm
from transformers import pipeline
import os
import warnings
from transformers import logging as hf_logging

# 1. Disable HF warnings
hf_logging.set_verbosity_error()

# 2. Disable Python warnings
warnings.filterwarnings("ignore")

# 3. Optional: silence tokenizer parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- CONFIG ----------------
model_id = "meta-llama/Llama-3.2-1B-Instruct"
hf_token = "YOUR_HF_TOKEN_HERE"
batch_size = 32
input_json = "/mnt/data/kumar/code/testing_llama/test_asr_decodings.json"
output_json = "test_asr_decodings_with_preds_llama_3_1b.json"

# ---------------- PIPELINE ----------------
pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    token=hf_token,
)

# ---------------- UTILS ----------------
def extract_prediction(text: str):
    match = re.search(
        r'"prediction"\s*:\s*"(Correct|Incorrect)"',
        text,
        re.IGNORECASE
    )
    return match.group(1) if match else "Invalid"

# ---------------- LOAD DATA ----------------
with open(input_json, "r") as f:
    data = json.load(f)


i = 0

# ---------------- BATCH INFERENCE ----------------
for start in tqdm(range(0, len(data), batch_size), desc="Running SGED"):
    batch = data[start:start + batch_size]

    messages_batch = []
    for ex in batch:
        messages_batch.append([
            {
                "role": "system",
                "content": "You are a grammar error detector. Classify a sentence as grammatically Correct or Incorrect."
            },
            {
                "role": "user",
                "content": (
                    "Classify the following sentence as grammatically Correct or Incorrect.\n\n"
                    f"Sentence:\n{ex['vakyansh']}\n\n"
                    "Output ONLY one valid JSON object in exactly this format:\n"
                    "{\"prediction\":\"Correct or Incorrect\",\"reason\":\"short reason\"}"
                )
            }
        ])

    outputs = pipe(
        messages_batch,
        max_new_tokens=40,
        do_sample=False,
    )

    # ---------------- PARSE OUTPUTS ----------------
    for ex, out in zip(batch, outputs):
        assistant_text = out[0]["generated_text"][-1]["content"]
        ex["prediction"] = extract_prediction(assistant_text)
    # i += 1
    # if i>20:
    #     break

# ---------------- SAVE ----------------
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"Saved predictions to {output_json}")
