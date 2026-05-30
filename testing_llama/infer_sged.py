import torch
from transformers import pipeline
import json
import re
import ast

model_id = "meta-llama/Llama-3.2-3B-Instruct"
cache_dir = "/mnt/data/kumar/cache"
hf_token = "YOUR_HF_TOKEN_HERE"
pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    token=hf_token,
    # cache_dir=cache_dir
)

sentence = "Sam have meet his girlfriend."

import json
import ast
import re

import ast

import ast

import re

def extract_prediction(text: str):
    """
    Extracts 'Correct' or 'Incorrect' from LLM output.
    Returns 'Invalid' if not found.
    """
    match = re.search(
        r'"prediction"\s*:\s*"(Correct|Incorrect)"',
        text,
        re.IGNORECASE
    )
    if match:
        return match.group(1)
    return "Invalid"





messages = [
    {
        "role": "system",
        "content": (
            "You are a grammar error detector. "
            "Your task is to classify a sentence as grammatically Correct or Incorrect. "
            "Follow the output rules strictly."
        )
    },
    {
        "role": "user",
        "content": (
            "Classify the following sentence as grammatically Correct or Incorrect.\n\n"
            "Rules:\n"
            "- Examine the sentence carefully for grammatical errors.\n"
            "- Choose exactly one label: Correct or Incorrect.\n"
            "- Do not assume correctness without checking.\n\n"
            "Sentence:\n"
            f"{sentence}\n\n"
            "Output ONLY one valid JSON object in exactly this format:\n"
            "{\"prediction\":\"Correct or Incorrect\",\"reason\":\"short reason\"}"
        )
    }
]
with open("/mnt/data/kumar/code/testing_llama/test_asr_decodings.json",'r') as f:
    test_dataset = json.load(f)


i = 0
for example in test_dataset:

    messages = [
            {
                "role": "system",
                "content": (
                    "You are a grammar error detector. "
                    "Your task is to classify a sentence as grammatically Correct or Incorrect. "
                    "Follow the output rules strictly."
                )
            },
            {
                "role": "user",
                "content": (
                    "Classify the following sentence as grammatically Correct or Incorrect.\n\n"
                    "Rules:\n"
                    "- Examine the sentence carefully for grammatical errors.\n"
                    "- Choose exactly one label: Correct or Incorrect.\n"
                    "- Do not assume correctness without checking.\n\n"
                    "Sentence:\n"
                    f"{example['vakyansh']}\n\n"
                    "Output ONLY one valid JSON object in exactly this format:\n"
                    "{\"prediction\":\"Correct or Incorrect\",\"reason\":\"short reason\"}"
                )
            }
        ]
    outputs = pipe(
        messages,
        max_new_tokens=30,
        do_sample=False,
        temperature=0.0,
    )
    pred = outputs[0]["generated_text"][-1]["content"]
    print(pred)
    # if pred[-2:] != '"}':
    #     pred += '"}'
    pred = extract_prediction(pred)
    print("-"*20)
    print(f"Input: {example['vakyansh']}")
    print(f"GT: {example['label']}")
    print(f"Output: {pred}")
    example["prediction": pred]
    i += 1
    if i>21:
        break
