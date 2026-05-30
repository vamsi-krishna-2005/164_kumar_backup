from datasets import load_dataset
from datasets import Audio

target_dir = "/mnt/data/kumar/data/fleurs_data"
langs = ["hi_in", "te_in", "en_us"]  # Hindi, Telugu, English-India

for lang in langs:
    ids = set()
    print(lang)
    ds = load_dataset("google/fleurs", lang, cache_dir=target_dir)['test']
    ds = ds.cast_column("audio", Audio(decode=True))
    print(f"Length of dataset: {len(ds)}")
    for sample in ds:
        ids.add(sample['id'])
        print(sample['audio']['sampling_rate'])
        break
    break
    # print(f"length: {len(ids)}")
    
    # # Write IDs to text file
    # output_file = f"{lang}.txt"
    # with open(output_file, 'w') as f:
    #     for id_val in sorted(ids):
    #         f.write(f"{id_val}\n")
    # print(f"Written {len(ids)} IDs to {output_file}")