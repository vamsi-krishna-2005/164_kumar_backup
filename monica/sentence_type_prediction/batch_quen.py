import torch
import json
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import warnings
from transformers import logging as hf_logging
import pandas as pd
import glob
import ast

# ---------------- WARNINGS OFF ----------------
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- CONFIG ----------------
model_name = "Qwen/Qwen2.5-7B-Instruct"
hf_token = "YOUR_HF_TOKEN_HERE"

cache_dir = "/mnt/data/kumar/cache"
batch_size = 4

input_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/inputs"
output_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/outputs/qwen"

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

# ---------------- MODEL SETUP ----------------
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    token=hf_token,
    cache_dir=cache_dir
)

# Important for batching
tokenizer.padding_side = "left"
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
    token=hf_token,
    cache_dir=cache_dir
).eval()

# ---------------- JSON PARSER ----------------
def extract_prediction(text: str):
    try:
        d = ast.literal_eval(text)
        return d["sentence"], d["label"], d["reasoning"]
    except Exception:
        return "", "Invalid", "JSON parsing failed"

# ---------------- BATCH INFERENCE ----------------
for input_csv in glob.glob(input_csv_dir + "/*.csv"):

    input_csv_name = input_csv.split("/")[-1]
    output_csv = f"{output_csv_dir}/{input_csv_name}"

    df = pd.read_csv(input_csv)
    outputs = []

    for start in tqdm(range(0, len(df), batch_size), desc="Running Batch Inference"):

        batch = df.iloc[start:start + batch_size]

        messages_batch = []
        messages_indexes = []
        sentences = []

        for _, row in batch.iterrows():

            sentence = row["English"]
            idx = row["Index"]

            sentences.append(sentence)
            messages_indexes.append(idx)

            messages_batch.append([
                {
                    "role": "system",
                    "content": system_prompt
                },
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
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            for messages in messages_batch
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
                max_new_tokens=80,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        # ---------------- CORRECT BATCH OUTPUT SLICING ----------------
        output_ids_list = []

        for i in range(len(generated_ids)):
            input_len = model_inputs.attention_mask[i].sum()
            output_ids = generated_ids[i][input_len:]
            output_ids_list.append(output_ids.tolist())

        # ---------------- DECODE ----------------
        decoded_outputs = [
            tokenizer.decode(ids, skip_special_tokens=True)
            for ids in output_ids_list
        ]

        # ---------------- PARSE ----------------
        for idx, sentence_o, output in zip(messages_indexes, sentences, decoded_outputs):

            sentence, label, reasoning = extract_prediction(output)

            outputs.append({
                "Index": idx,
                "Input_Sentence": sentence_o,
                "Sentence": sentence,
                "Type": label,
                "Reasoning": reasoning
            })
        
        break

    # ---------------- SAVE OUTPUT ----------------
    out_df = pd.DataFrame(outputs)
    out_df.to_csv(output_csv, index=False)

    print(f"Output CSV saved: {output_csv}")
    break