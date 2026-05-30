import torch
import json
import ast
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import warnings
import re
from transformers import logging as hf_logging


# ---------------- WARNINGS OFF ----------------
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- CONFIG ----------------
model_id = "mistralai/Mistral-7B-Instruct-v0.3"
hf_token = "YOUR_HF_TOKEN_HERE"
cache_dir = "/mnt/data/kumar/cache"

batch_size = 1

input_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/inputs"
output_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/outputs/mistral"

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
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    cache_dir=cache_dir
)
tokenizer.add_special_tokens({'pad_token': '[PAD]'})

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    cache_dir=cache_dir
).eval()

# ---------------- JSON PARSER ----------------
def extract_prediction(text: str):
    try:
        # match = re.search(r'\{.*\}', text, re.DOTALL)
        # if match:
        text = text.replace("\n","")
        if text[-1]!= "}":
            text = text+"}"
        parsed = ast.literal_eval(text)

        return (
            parsed.get("sentence", ""),
            parsed.get("label", ""),
            parsed.get("reasoning", "")
        )
    except:
    #     pass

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

        conversations = []

        for _, row in batch.iterrows():

            sentence = row["English"]

            conversations.append([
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

        # ---------------- APPLY CHAT TEMPLATE ----------------
        texts = [
            tokenizer.apply_chat_template(
                conv,
                tokenize=False,
                add_generation_prompt=True
            )
            for conv in conversations
        ]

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
                max_new_tokens=100,
                do_sample=False
            )

        # ---------------- REMOVE INPUT TOKENS ----------------
        input_len = model_inputs.input_ids.shape[1]

        outputs_ids = [
            generated_ids[i][input_len:]
            for i in range(len(generated_ids))
        ]

        decoded_outputs = [
            tokenizer.decode(ids, skip_special_tokens=True)
            for ids in outputs_ids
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
