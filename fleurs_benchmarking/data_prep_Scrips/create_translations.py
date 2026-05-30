import json

def read_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
            data = [json.loads(line.strip()) for line in f.readlines()]
    return data

def write_jsonl(data, path):
    with open(path,'w') as f:
        for line in data:
            f.write(json.dumps(line)+"\n")

langs = ["en_us", "hi_in", "te_in"]

translation_map = {lang: {} for lang in langs}
data_path = "/mnt/data/kumar/data/fleurs_data/extracted_wavs"
for lang in langs:
    lang_name = lang.split("_")[0]
    meta_data = read_jsonl(f"{data_path}/{lang}/test/test.json")
    with open(f"{data_path}/{lang}/test/src_{lang_name}.txt",'w') as f:
        for sample in meta_data:
            translation_map[lang][sample['id']] = sample['src_text']
            audio_name = sample['audio_path'].split("/")[-1]
            f.write(f"{audio_name}\t{sample['src_text']}\n")

# for lang in langs:
#     print(f"lengs : {len(translation_map[lang])}")

for lang in langs:
    lang_name = lang.split("_")[0]
    meta_data = read_jsonl(f"{data_path}/{lang}/test/test.json")
    if lang_name == 'en':
        # en 2 hi
        en_2_hi = []
        with open(f"{data_path}/{lang}/test/trg_hi.txt",'w') as f:
            for sample in meta_data:
                if sample['id'] in translation_map['hi_in']:
                    sample_new = sample.copy()
                    sample_new['trg_text'] = translation_map['hi_in'][sample['id']]
                    sample_new['trg_lang'] = 'hi'
                    en_2_hi.append(sample_new)
                    audio_name = sample['audio_path'].split("/")[-1]
                    f.write(f"{audio_name}\t{sample_new['trg_text']}\n")
        print(f"en 2 hi: {len(en_2_hi)}")
        write_jsonl(en_2_hi, f"{data_path}/{lang}/test/test_hi.json")


        # en 2 te
        en_2_te = []
        with open(f"{data_path}/{lang}/test/trg_te.txt",'w') as f:
            for sample in meta_data:
                if sample['id'] in translation_map['te_in']:
                    sample_new = sample.copy()
                    sample_new['trg_text'] = translation_map['te_in'][sample['id']]
                    sample_new['trg_lang'] = 'te'
                    en_2_te.append(sample_new)
                    audio_name = sample['audio_path'].split("/")[-1]
                    f.write(f"{audio_name}\t{sample_new['trg_text']}\n")
        print(f"en 2 te: {len(en_2_te)}")
        write_jsonl(en_2_te, f"{data_path}/{lang}/test/test_te.json")


    if lang_name == 'hi':
        hi_2_te = []
        with open(f"{data_path}/{lang}/test/trg_te.txt",'w') as f:
            for sample in meta_data:
                if sample['id'] in translation_map['te_in']:
                    sample_new = sample.copy()
                    sample_new['trg_text'] = translation_map['te_in'][sample['id']]
                    sample_new['trg_lang'] = 'te'
                    hi_2_te.append(sample_new)
                    audio_name = sample['audio_path'].split("/")[-1]
                    f.write(f"{audio_name}\t{sample_new['trg_text']}\n")
        print(f"hi 2 te: {len(hi_2_te)}")
        write_jsonl(hi_2_te, f"{data_path}/{lang}/test/test_te.json")


    if lang_name == 'te':
        te_2_hi = []
        with open(f"{data_path}/{lang}/test/trg_hi.txt",'w') as f:
            for sample in meta_data:
                if sample['id'] in translation_map['hi_in']:
                    sample_new = sample.copy()
                    sample_new['trg_text'] = translation_map['hi_in'][sample['id']]
                    sample_new['trg_lang'] = 'hi'
                    te_2_hi.append(sample_new)
                    audio_name = sample['audio_path'].split("/")[-1]
                    f.write(f"{audio_name}\t{sample_new['trg_text']}\n")
        print(f"hi 2 te: {len(te_2_hi)}")
        write_jsonl(te_2_hi, f"{data_path}/{lang}/test/test_hi.json")




