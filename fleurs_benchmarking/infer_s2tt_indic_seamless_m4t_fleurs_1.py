from transformers import AutoProcessor, SeamlessM4Tv2Model
from transformers import SeamlessM4Tv2ForSpeechToText
from transformers import SeamlessM4TTokenizer, SeamlessM4TFeatureExtractor
import torchaudio
import torchaudio.transforms as T
import evaluate
import json
import torch
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


bleu_metric = evaluate.load("bleu")
hf_token = "YOUR_HF_TOKEN_HERE"

def load_audio(audio_path, sr = 16000):
    audio_array, sample_rate = torchaudio.load(audio_path)
    if sample_rate != sr:
        resampler = T.Resample(orig_freq=sample_rate, new_freq=sr)
        audio_array = resampler(audio_array)
    return audio_array

cache_dir = "/mnt/data/kumar/cache"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# audio_root_path = "/mnt/data/kumar/data/sample_data_En2Hi_100hr/wav"
# test_jsol_path = "/mnt/data/kumar/data/sample_data_En2Hi_100hr/test/test.json"

# audio_root_path = "/mnt/data/kumar/data/sample_data_En2Hi_100hr/wav"
# test_jsol_path = "/mnt/data/kumar/data/sample_data_En2Hi_100hr/test/test_te.json"

# test_jsol_path = "/mnt/data/kumar/data/respin_hindi/test/test_te.json"
# audio_root_path = "/mnt/data/kumar/data"

test_jsol_path = "/mnt/data/kumar/data/respin_telugu/test/test_hi.json"
audio_root_path = "/mnt/data/kumar/data"

# audio_root_path = "/mnt/data/kumar/data/fleurs_data/extracted_wavs/en_us/audio"
# test_jsol_path = "/mnt/data/kumar/data/fleurs_data/extracted_wavs/en_us/test/test_hi.json"

# audio_root_path = "/mnt/data/kumar/data/fleurs_data/extracted_wavs/en_us/audio"
# test_jsol_path = "/mnt/data/kumar/data/fleurs_data/extracted_wavs/en_us/test/test_te.json"

# audio_root_path = "/mnt/data/kumar/data/fleurs_data/extracted_wavs/hi_in/audio"
# test_jsol_path = "/mnt/data/kumar/data/fleurs_data/extracted_wavs/hi_in/test/test_te.json"

# audio_root_path = "/mnt/data/kumar/data/fleurs_data/extracted_wavs/te_in/audio"
# test_jsol_path = "/mnt/data/kumar/data/fleurs_data/extracted_wavs/te_in/test/test_hi.json"

test_data = []
with open(test_jsol_path, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        test_data.append(item)

# processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large",  cache_dir=cache_dir)
# model = SeamlessM4Tv2Model.from_pretrained("facebook/seamless-m4t-v2-large", cache_dir=cache_dir).to(DEVICE)

model = SeamlessM4Tv2ForSpeechToText.from_pretrained("ai4bharat/indic-seamless", token = hf_token, cache_dir=cache_dir).to("cuda")
processor = AutoProcessor.from_pretrained("ai4bharat/indic-seamless", token = hf_token, cache_dir=cache_dir)
tokenizer = SeamlessM4TTokenizer.from_pretrained("ai4bharat/indic-seamless", token = hf_token, cache_dir=cache_dir)

i = 0
preds, refs = [], []
f = open("translations_s2tt_indic_seamless-v2-large_te_2_hi_synthetic.txt",'w',encoding='utf8')
for item in tqdm(test_data):
    file_path = f"{audio_root_path}/{item['audio_path']}"
    audio_array = load_audio(file_path)
    audio_inputs = processor(audios=audio_array, sampling_rate=16000, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output_tokens = model.generate(**audio_inputs, tgt_lang="hin")[0].cpu().numpy().squeeze()
        translation_only = tokenizer.decode(output_tokens, clean_up_tokenization_spaces=True, skip_special_tokens=True)


        # print(f"Translation from audio: {translation_only}")

    f.write("-"*20)
    f.write(f"\nInput: {item['src_text']}")
    f.write(f"\nGT: {item['trg_text']}")
    f.write(f"\nOutput: {translation_only}\n")

    preds.append(translation_only)
    refs.append(item["trg_text"])

    # print("-"*20)
    # print(f"Input: {item['src_text']}")
    # print(f"GT: {item['trg_text']}")
    # print(f"Output: {translation_only}")    
    # if i >20:
    #     break
    # i += 1

f.close()
bleu_score = bleu_metric.compute(predictions=preds, references=[[ref] for ref in refs])
# print(bleu_score)
print(f"\n✅ BLEU Score: {bleu_score['bleu']:.4f}")


