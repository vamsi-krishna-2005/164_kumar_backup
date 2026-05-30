import torch
import json
import re
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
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
model_name = "Qwen/Qwen2.5-7B-Instruct"
hf_token = "YOUR_HF_TOKEN_HERE"
cache_dir = "/mnt/data/kumar/cache"
batch_size = 4
# input_json = "/mnt/data/kumar/code/testing_llama/test_asr_decodings.json"
input_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/inputs"
output_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/outputs/qwen"

# ---------------- MODEL SETUP ----------------
tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token, cache_dir=cache_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
    token=hf_token,
    cache_dir=cache_dir
).eval()

# ---------------- UTILS ----------------
def extract_prediction(text: str):
    match = re.search(
        r'"prediction"\s*:\s*"(Correct|Incorrect)"',
        text,
        re.IGNORECASE
    )
    return match.group(1) if match else "Invalid"



prompt = """
You are a linguistic annotation assistant. Your task is to classify English sentences into their sentence types.

Possible Labels:

1. Declarative: A statement that conveys information or a fact.
2. Imperative: A command, request, instruction, or advice (often with an implied subject you).
3. Interrogative: A sentence that asks a question.
4. Exclamatory: A sentence expressing strong emotion, surprise, or emphasis.

Annotation Guidelines
- Assign exactly one label to each sentence.
- Choose only from: Declarative, Imperative, Interrogative, Exclamatory
- Determine the type based on sentence function, not only punctuation.
- Do not modify the sentence.

Output Format
Return the results only in JSON format using the following structure:

{ 
    "sentence": "What did I say?",
    "label": "Declarative",
    "reasoning": "Reasoning: It asks a question using the WH-word 'what'"
}


"""

for input_csv in glob.glob(input_csv_dir+"/*.csv"):
    input_csv_name = input_csv.split("/")[-1]
    output_csv = f"{output_csv_dir}/{input_csv_name}"
    df = pd.read_csv(input_csv)
    outputs = []

    # ---------------- BATCH INFERENCE ----------------
    for start in tqdm(range(0, len(data), batch_size), desc="Running SGED"):
        batch = data[start:start + batch_size]

        messages_batch = []
        messages_indexes = []
        for ex in batch:
            messages_indexes.append(ex['Index'])
            messages_batch.append([
                {
                    "role": "system",
                    "content": prompt

                },
                {
                    "role": "user",
                    "content": (
                        "Classify the following sentence into it's sentence type.\n\n"
                        f"Sentence:\n{ex['English']}\n\n"
                        )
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
        print(decoded_outputs)
        for idx, output in zip(messages_indexes,decoded_outputs):
            outputs.append((idx,output))
        
    out_df = pd.DataFrame(outpus, index=False)
    out_df.to_csv(output_csv)
    print("Output CSV {output_csv} is saved")
