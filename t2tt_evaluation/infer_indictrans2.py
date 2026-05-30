import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor
from IndicTransToolkit.collator import IndicDataCollator
import json
from tqdm import tqdm
import evaluate
import json
bleu_metric = evaluate.load("bleu")
from safetensors.torch import load_file

# recommended to run this on a gpu with flash_attn installed
# don't set attn_implemetation if you don't have flash_attn
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
cache_dir = "/mnt/data/kumar/cache"
hf_token = "YOUR_HF_TOKEN_HERE"

# src_lang, tgt_lang = "eng_Latn", "hin_Deva"
# src_lang, tgt_lang = "eng_Latn", "tel_Telu"
# src_lang, tgt_lang = "tel_Telu", "hin_Deva"
# src_lang, tgt_lang = "hin_Deva", "tel_Telu"

model_name_en_2_indic = "ai4bharat/indictrans2-en-indic-1B"
model_name_indic_2_indic = "ai4bharat/indictrans2-indic-indic-1B"

tokenizer_en_2_indic = AutoTokenizer.from_pretrained(model_name_en_2_indic, token = hf_token, trust_remote_code=True, cache_dir=cache_dir)
tokenizer_indic_2_indic = AutoTokenizer.from_pretrained(model_name_indic_2_indic,token = hf_token, trust_remote_code=True, cache_dir=cache_dir)

model_en_2_indic = AutoModelForSeq2SeqLM.from_pretrained(
        model_name_en_2_indic,
        trust_remote_code=True,
        attn_implementation="eager",
        cache_dir = cache_dir,
        token = hf_token
    ).to(DEVICE)
model_en_2_indic.eval()

model_indic_2_indic = AutoModelForSeq2SeqLM.from_pretrained(
        model_name_indic_2_indic,
        trust_remote_code=True,
        attn_implementation="eager",
        token = hf_token,
        cache_dir = cache_dir
    ).to(DEVICE)

model_indic_2_indic.eval()
ip = IndicProcessor(inference=True)


test_jsol_path ="/mnt/data/kumar/data/mt_testsets/flores+/flores+_devtest.json"
test_data = []
with open(test_jsol_path, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        test_data.append(item)

language_pairs = [
                    ("eng_Latn", "hin_Deva"),
                    ("eng_Latn", "tel_Telu"),
                    ("tel_Telu", "hin_Deva"),
                    ("hin_Deva", "tel_Telu")
                ]
for src_lang, tgt_lang in language_pairs:
    print(f"{src_lang}-->{tgt_lang}")
    if src_lang == "eng_Latn":
        model = model_en_2_indic
        tokenizer = tokenizer_en_2_indic
    else:
        model = model_indic_2_indic
        tokenizer = tokenizer_indic_2_indic
    i = 0
    preds, refs = [], []
    for item in tqdm(test_data):
        ip_sents = ip.preprocess_batch(
                    [item[src_lang]], src_lang=src_lang, tgt_lang=tgt_lang, is_target=False
                )
        inputs = tokenizer(
            ip_sents,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
        )#.to(DEVICE)

        # print(inputs)

        with torch.inference_mode():
            outputs = model.generate(**inputs.to(DEVICE), num_beams=5, num_return_sequences=1, max_length=500, use_cache=False)
           
        # print(outputs)
        translation_only = tokenizer.batch_decode(outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        # print(translation_only)
        # print(type(translation_only))
        # print(type(translation_only[0]))
        translation_only = ip.postprocess_batch(translation_only, lang=tgt_lang)[0]
        preds.append(translation_only)
        refs.append(item[tgt_lang])
    
        # f.write("-"*20)
        # f.write(f"\nInput: {item['src_text']}")
        # f.write(f"\nGT: {item['trg_text']}")
        # f.write(f"\nOutput: {translation_only}\n")

        # print("-"*20)
        # print(f"Input: {item[src_lang]}")
        # print(f"GT: {item[tgt_lang]}")
        # print(f"Output: {translation_only}")
        # if i >20:
        #     break
        # i += 1
        # break

    bleu_score = bleu_metric.compute(predictions=preds, references=[[ref] for ref in refs])
    # print(bleu_score)
    print(f"\n✅ BLEU Score: {bleu_score['bleu']:.4f}")
    # break

