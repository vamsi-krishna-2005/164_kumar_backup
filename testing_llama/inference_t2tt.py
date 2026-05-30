import pandas as pd
from datasets import  Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TextGenerationPipeline, pipeline
import torch
from tqdm import tqdm
import evaluate
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft import PeftModel
from datasets import load_dataset
from transformers import logging
import json

logging.set_verbosity_error()
bleu_metric = evaluate.load("bleu")
device = 'cuda'
base_model = "meta-llama/Llama-3.2-1B-Instruct"
# base_model = "./llama3.2-1b-instruct_t2tt_lora_hi_2_te/base_with_lora_merged_model"
# tokenizer_path = "./llama3.2-1b-instruct_t2tt_lora_hi_2_te/"
tokenizer_path = base_model
cache_dir = "/mnt/data/kumar/cache"
hf_token = "YOUR_HF_TOKEN_HERE"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, token=hf_token, cache_dir=cache_dir)
tokenizer.pad_token = tokenizer.eos_token
print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    token=hf_token,
    cache_dir=cache_dir
)
model.eval()
# english_text = "I am eating a fruit."
# # english_text = "His mother was at his bedside."
# # prompt_plain = f"Translate the following English text to Hindi:\n\nEnglish: {english_text}\n\nHindi"
# prompt_plain = f"Translate English to Hindi:\n{english_text}\n"
# inputs = tokenizer(prompt_plain, return_tensors="pt").to(device)

# output_ids = model.generate(**inputs, max_new_tokens=50, do_sample=False)
# translation_plain = tokenizer.decode(output_ids[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
# print("Plain prompt:", translation_plain)

# test_dataset = load_dataset("json", data_files="hubert_units_s2tt_data/test.json")["train"]#.select(range(5))
with open("/mnt/data/kumar/code/testing_llama/test_asr_decodings.json",'r') as f:
    test_dataset = json.load(f)
# test_dataset = load_dataset("json", data_files="/mnt/data/kumar/data/respin_hindi/test/test_te.json")["train"]#.select(range(5))

original_prompt = """
You are a grammar error detector.

Task:
Classify the given sentence as grammatically Correct or Incorrect.

Rules:
- Examine the sentence carefully for grammatical errors.
- If any grammatical error is present, classify it as Incorrect.
- You must choose exactly one label: Correct or Incorrect.
- Do not assume correctness without checking.

Sentence:
<SENTENCE>

Output rules (MANDATORY):
- Output ONLY one valid JSON object
- Do NOT add any text before or after the JSON
- Do NOT use markdown, lists, or explanations
- Use EXACTLY the following format

{"prediction":"Correct or Incorrect","reason":"short reason"}

"""

preds, refs = [], []
print("🔍 Generating translations...")
i = 0
f = open("predictions.json",'w',encoding='utf8')
predictions = []
with torch.no_grad():
    for example in tqdm(test_dataset):
        prompt = original_prompt.replace("<SENTENCE>", example["vakyansh"])
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        output_ids = model.generate(**inputs, max_new_tokens=250, do_sample=False)
        translation_only = tokenizer.decode(output_ids[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        print(translation_only)

        # f.write("-"*20)
        # f.write(f"\nInput: {example['src_text']}")
        # f.write(f"\nGT: {example['trg_text']}")
        # f.write(f"\nOutput: {translation_only}\n")
        preds.append(translation_only)
        refs.append(example["label"])

        print("-"*20)
        print(f"Input: {example['vakyansh']}")
        print(f"GT: {example['label']}")
        print(f"Output: {translation_only}")
        if i > 20:
            break
        i += 1
        # break


# bleu_score = bleu_metric.compute(predictions=preds, references=[[ref] for ref in refs])
# print(f"\n✅ BLEU Score: {bleu_score['bleu']:.4f}")





  

