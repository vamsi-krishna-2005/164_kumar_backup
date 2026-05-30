import json

with open("/mnt/data/kumar/code/testing_llama/test_asr_decodings.json",'r') as f:
    data = json.load(f)

print(len(data))