import torch

import json
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, Gemma3ForCausalLM
import os
import warnings
import re
from transformers import logging as hf_logging
import ast
import torch._dynamo
torch._dynamo.config.suppress_errors = True
torch._dynamo.config.cache_size_limit = 512
torch._dynamo.disable()

# ---------------- WARNINGS OFF ----------------
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- CONFIG ----------------
model_id = "google/gemma-3-4b-it"
hf_token = "YOUR_HF_TOKEN_HERE"
cache_dir = "/mnt/data/kumar/cache"

batch_size = 1

input_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/inputs"
output_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/outputs/gemma"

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
model = Gemma3ForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    token=hf_token,
    cache_dir=cache_dir
).eval()

tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    token=hf_token,
    cache_dir=cache_dir
)

# ---------------- JSON PARSER ----------------
def extract_prediction(text: str):
    try:
        # Remove markdown code fences
        text = text.replace("```json", "").replace("```", "").replace("\n","").strip()

        # Extract dictionary
        # match = re.search(r'\{.*\}', text, re.DOTALL)
        # print(text)
        parsed = ast.literal_eval(text)

        # if match:
            # parsed = ast.literal_eval(text)

        return (
            parsed.get("sentence", ""),
            parsed.get("label", ""),
            parsed.get("reasoning", "")
        )

    except Exception:
        return "", "Invalid", "Parsing failed"


# ---------------- INFERENCE ----------------
for input_csv in os.listdir(input_csv_dir):

    if not input_csv.endswith(".csv"):
        continue

    input_csv_path = os.path.join(input_csv_dir, input_csv)
    output_csv_path = os.path.join(output_csv_dir, input_csv)

    os.makedirs(output_csv_dir, exist_ok=True)

    df = pd.read_csv(input_csv_path)
    # df = df[:10]

    outputs = []

    for start in tqdm(range(0, len(df), batch_size), desc="Running Batch Inference"):

        batch = df.iloc[start:start + batch_size]

        messages_batch = []

        for _, row in batch.iterrows():

            sentence = row["English"]

            messages_batch.append([
                {
                    "role": "system",
                    "content": [{"type": "text", "text": system_prompt}]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"""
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
                    ]
                }
            ])

        # ---------------- APPLY CHAT TEMPLATE ----------------
        texts = []
        for messages in messages_batch:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            texts.append(text)

        # ---------------- TOKENIZE ----------------
        model_inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True
        ).to(model.device)

        # ---------------- GENERATE ----------------
        with torch.inference_mode():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=80,
                do_sample=False
            )

        # ---------------- EXTRACT OUTPUT TOKENS ----------------
        input_len = model_inputs.input_ids.shape[1]

        output_ids_list = [
            generated_ids[i][input_len:].tolist()
            for i in range(len(generated_ids))
        ]

        decoded_outputs = [
            tokenizer.decode(ids, skip_special_tokens=True)
            for ids in output_ids_list
        ]
        # print(decoded_outputs)

        # ---------------- PARSE OUTPUT ----------------
        for (_, row), output_text in zip(batch.iterrows(), decoded_outputs):

            sentence, label, reasoning = extract_prediction(output_text)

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
