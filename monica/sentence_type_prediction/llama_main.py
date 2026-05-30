import torch
import json
import pandas as pd
from tqdm import tqdm
from transformers import pipeline
import os
import warnings
import re

import os
import warnings
from transformers import logging as hf_logging

# Suppress python warnings
warnings.filterwarnings("ignore")

# Suppress transformers warnings
hf_logging.set_verbosity_error()

# Disable tokenizer parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Optional: silence generation config warnings
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# ---------------- WARNINGS OFF ----------------
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- CONFIG ----------------
model_id = "meta-llama/Llama-3.1-8B-Instruct"
hf_token = "YOUR_HF_TOKEN_HERE"

batch_size = 1

input_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/inputs"
output_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/outputs/llama"

# ---------------- SYSTEM PROMPT ----------------
system_prompt = """
You are a linguistic annotation assistant.

Task:
Classify English sentences into one of the following sentence types.

Labels:
Declarative
Imperative
Interrogative
Exclamatory

Rules:
- Assign exactly one label.
- Determine sentence function, not only punctuation.
- Do not modify the sentence.
- Reasoning must be ONE short sentence.
- Your response MUST contain ONLY valid JSON.
- Do not include markdown or explanations.
"""

# ---------------- LOAD MODEL ----------------
pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    token=hf_token
)

# ---------------- JSON PARSER ----------------
def extract_prediction(text: str):
    try:
        match = re.search(r'\{.*?\}', text, re.DOTALL)
        if match:
            result = json.loads(match.group())
            return (
                result.get("sentence", ""),
                result.get("label", ""),
                result.get("reasoning", "")
            )
    except:
        pass

    return "", "Invalid", "JSON parsing failed"

# ---------------- INFERENCE ----------------
for input_csv in os.listdir(input_csv_dir):

    if not input_csv.endswith(".csv"):
        continue

    input_csv_path = os.path.join(input_csv_dir, input_csv)
    output_csv_path = os.path.join(output_csv_dir, input_csv)

    os.makedirs(output_csv_dir, exist_ok=True)

    df = pd.read_csv(input_csv_path)
    # df = df[:20]

    outputs = []

    for start in tqdm(range(0, len(df), batch_size), desc="Running Batch Inference"):

        batch = df.iloc[start:start + batch_size]

        messages_batch = []

        for _, row in batch.iterrows():

            sentence = row["English"]

            messages_batch.append([
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"""
Classify the sentence.

Sentence:
{sentence}

Return ONLY valid JSON.

JSON format:
{{
"sentence": "Sentence",
"label": "Declarative | Imperative | Interrogative | Exclamatory",
"reasoning": "one short sentence reasoning"
}}
"""
                }
            ])

        # ---------------- GENERATE ----------------
        outputs_batch = pipe(
            messages_batch,
            max_new_tokens=80,
            do_sample=False,
            return_full_text=False
        )

        # ---------------- PARSE OUTPUT ----------------
        for (_, row), output in zip(batch.iterrows(), outputs_batch):

            generated_text = output[0]["generated_text"]

            sentence, label, reasoning = extract_prediction(generated_text)

            outputs.append({
                "Index": row["Index"],
                "Input_Sentence": row["English"],
                "Sentence": sentence,
                "Type": label,
                "Reasoning": reasoning
            })
        # break

    # ---------------- SAVE OUTPUT ----------------
    out_df = pd.DataFrame(outputs)

    out_df.to_csv(output_csv_path, index=False)

    print(f"Output CSV saved: {output_csv_path}")
    # break