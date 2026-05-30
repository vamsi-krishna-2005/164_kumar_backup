import torch
import json
import re
from tqdm import tqdm
from transformers import AutoTokenizer, Gemma3ForCausalLM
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
model_id = "google/gemma-3-4b-it"
hf_token = "YOUR_HF_TOKEN_HERE"
cache_dir = "/mnt/data/kumar/cache"
batch_size = 16
input_json = "/mnt/data/kumar/code/testing_llama/test_asr_decodings.json"
output_json = "test_asr_decodings_with_preds_gemma_3_4b.json"

# ---------------- MODEL SETUP ----------------
model = Gemma3ForCausalLM.from_pretrained(
    model_id, 
    torch_dtype=torch.bfloat16,
    device_map="auto",
    token=hf_token,
    cache_dir=cache_dir,
    
).eval()

tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token, cache_dir=cache_dir)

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
                "content": [{"type": "text", "text": "You are a grammar error detector. Classify a sentence as grammatically Correct or Incorrect."}]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text", 
                        "text": (
                            "Classify the following sentence as grammatically Correct or Incorrect.\n\n"
                            f"Sentence:\n{ex['vakyansh']}\n\n"
                            "Output ONLY one valid JSON object in exactly this format:\n"
                            "{\"prediction\":\"Correct or Incorrect\",\"reason\":\"short reason\"}"
                        )
                    }
                ]
            }
        ])

    # Apply chat template to each conversation
    texts = []
    for messages in messages_batch:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        texts.append(text)

    # Tokenize the batch
    model_inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)

    # ---------------- GENERATE ----------------
    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=40,
            do_sample=False
        )

    # Extract only the new tokens (assistant response)
    input_lengths = model_inputs.input_ids.shape[1]
    output_ids_list = [
        generated_ids[i][input_lengths:].tolist()
        for i in range(len(generated_ids))
    ]

    # Decode outputs
    decoded_outputs = [
        tokenizer.decode(output_ids, skip_special_tokens=True)
        for output_ids in output_ids_list
    ]

    # ---------------- PARSE OUTPUTS ----------------
    for ex, output_text in zip(batch, decoded_outputs):
        ex["prediction"] = extract_prediction(output_text)
    
    # i += 1
    # if i>20:
    #     break

# ---------------- SAVE ----------------
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"Saved predictions to {output_json}")
