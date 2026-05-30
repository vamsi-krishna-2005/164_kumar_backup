from datasets import load_dataset
from datasets import Audio
import os
import soundfile as sf
import json
from tqdm import tqdm
def save_audio(audio_array, sample_rate, file_path):
    sf.write(file_path, audio_array, sample_rate)

import numpy as np

def normalize_audio(audio_array):
    # Scale to -1.0 … 1.0
    max_val = np.max(np.abs(audio_array))
    if max_val > 0:
        audio_array = audio_array / max_val
    return audio_array

def write_jsonl(data, path):
    with open(path,'w') as f:
        for line in data:
            f.write(json.dumps(line)+"\n")

target_dir = "/mnt/data/kumar/data/fleurs_data"
langs = ["en_us", "hi_in", "te_in"]  # Hindi, Telugu, English-India
out_path = "/mnt/data/kumar/data/fleurs_data/extracted_wavs"
os.makedirs(out_path, exist_ok=True)

for lang in langs:
    print(lang)
    lang_name = lang.split("_")[0]
    meta_data = []
    os.makedirs(f"{out_path}/{lang}/audio", exist_ok=True)
    os.makedirs(f"{out_path}/{lang}/test", exist_ok=True)
    ds = load_dataset("google/fleurs", lang, cache_dir=target_dir)['test']
    ds = ds.cast_column("audio", Audio(decode=True))
    print(f"Length of dataset: {len(ds)}")
    for sample in tqdm(ds, total=len(ds), desc=lang):
        audio_name = sample['path'].split("/")[-1].split(".")[0]
        audio_path = f"{out_path}/{lang}/audio/{audio_name}.wav"
        save_audio(normalize_audio(sample['audio']['array']), sample['audio']['sampling_rate'], audio_path)

        meta_data.append({
            'audio_path': audio_path.split("/")[-1],
            "duration": len(sample['audio']['array'])/sample['audio']['sampling_rate'],
            'src_text': sample['transcription'],
            'id': sample['id'],
            # 'trg_text': ,
            "src_lang": lang_name,
            # 'trg_lang': ,
        }
        )
    write_jsonl(meta_data, f"{out_path}/{lang}/test/test.json")  
    