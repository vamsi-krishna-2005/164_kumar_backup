# from datasets import load_dataset

# # Specify your target folder
# target_dir = "/mnt/data/kumar/data/fleurs_data"

# # Load specific languages
# langs = ["hi_in", "te_in", "en_in"]  # Hindi, Telugu, Hinglish (en-in)

# for lang in langs:
#     ds = load_dataset("google/fleurs", lang, cache_dir=target_dir)
#     print(f"Downloaded {lang} into {target_dir}")


from datasets import load_dataset

target_dir = "/mnt/data/kumar/data/fleurs_data"
langs = ["hi_in", "te_in", "en_us"]  # Hindi, Telugu, English-India

for lang in langs:
    ds = load_dataset("google/fleurs", lang, cache_dir=target_dir)
    print(f"Downloaded {lang} into {target_dir}")
