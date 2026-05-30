import requests
import json
import glob
from tqdm import tqdm
import time
import evaluate
import json
bleu_metric = evaluate.load("bleu")

url = "https://ssmt.iiit.ac.in/onemt"

headers = {
    'Content-Type': 'application/json',
    'Accept': 'application/json'
}

def call_mt(text, source_language, target_language):
    data = {
        'text': text,
        'source_language': source_language,
        'target_language': target_language,
        'mode': 'versionvMD'
    }

    r = requests.post(url, headers=headers, json=data)
    try:
        result = json.loads(r.text)
        return result['data']
    except (json.JSONDecodeError, KeyError) as e:
        print("[Retrying] JSON decode failed. Waiting 1 second...")
        time.sleep(1)
        r = requests.post(url, headers=headers, json=data)
        try:
            result = json.loads(r.text)
            return result['data']
        except (json.JSONDecodeError, KeyError) as e2:
            raise RuntimeError(f"MT API failed after retry: {r.text[:100]}") from e2

def open_file(file_path, start_idx=0):
    with open(file_path,'r') as f:
        data = [l.strip() for l in f.readlines()[start_idx:]]
    return data

def write_file(data, file_path):
    with open(file_path,'w') as f:
        for line in data:
            f.write(line+"\n")

def write_jsonl(data, path):
    with open(path,'w') as f:
        for line in data:
            f.write(json.dumps(line)+"\n")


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
    i = 0
    preds, refs = [], []
    problems = []
    paired_trans = []
    for sample in tqdm(test_data,desc=f"{src_lang}-->{tgt_lang}"):
        i+=1
        if i % 10 == 0:  # every 10 requests
            print("Sleeping for 5 seconds...")
            time.sleep(5)
        # try:
            # time.sleep(3)
            trg_text = call_mt(sample[src_lang], src_lang[:3], tgt_lang[:3])
    #         paired_trans.append({
    #             'src_text': sample[src_lang],
    #             'trg_text': sample[tgt_lang],
    #             'trg_pred': trg_text,
    #             'src_lang': src_lang,
    #             'trg_lang': tgt_lang
    #         })
    #         preds.append(trg_text)
    #         refs.append(sample[tgt_lang])

    #     except Exception as e:
    #         print("-----------------------------------")
    #         print(f"{sample[src_lang]}")
    #         print(e)
    #         print("-----------------------------------")
    #         problems.append(sample[src_lang])
    #         continue
    #     # trg_trans.write(file_name+" "+trg_text+"\n")
    # bleu_score = bleu_metric.compute(predictions=preds, references=[[ref] for ref in refs])
    # print(f"\n✅ BLEU Score: {bleu_score['bleu']:.4f}")
    # write_jsonl(paired_trans, f"one_mt_big-flores+-{src_lang-tgt_lang}.json")
    # write_file(problems,f"one_mt_big-flores+-{src_lang-tgt_lang}_mt_probelms.txt")




