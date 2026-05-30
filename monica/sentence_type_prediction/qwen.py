import torch
import json
import re
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import warnings
from transformers import logging as hf_logging

# 1. Disable HF warnings
hf_logging.set_verbosity_error()

# 2. Disable Python warnings
warnings.filterwarnings("ignore")

# 3. Optional: silence tokenizer parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- CONFIG ----------------
model_name = "Qwen/Qwen2.5-7B-Instruct"
hf_token = "YOUR_HF_TOKEN_HERE"
cache_dir = "/mnt/data/kumar/cache"
batch_size = 1
# input_json = "/mnt/data/kumar/code/testing_llama/test_asr_decodings.json"
input_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/inputs"
output_csv_dir = "/mnt/data/kumar/code/monica/sentence_type_prediction/outputs/qwen"

# ---------------- MODEL SETUP ----------------
tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token, cache_dir=cache_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
    token=hf_token,
    cache_dir=cache_dir
).eval()

# ---------------- UTILS ----------------
def extract_prediction(text: str):
    match = re.search(
        r'"prediction"\s*:\s*"(Correct|Incorrect)"',
        text,
        re.IGNORECASE
    )
    return match.group(1) if match else "Invalid"

# ---------------- LOAD DATA ----------------
# with open(input_json, "r") as f:
#     data = json.load(f)

# data = []
i = 0

# prompt = """
# You are an expert Computational Linguist and Sociolinguist specializing in World Englishes. You have deep knowledge of the syntax, pragmatics, and discourse strategies of Indian English (IndE) versus prosody in Native English.
# You understand that in Native English, emphasis is often conveyed through prosodic stress (pitch, loudness, duration). In Indian English, however, speakers frequently rely on lexical focus particles to make prominence explicit.

# Your task is to model natural Indian English usage — not formal Standard English.

# 🔹 The Task

# I will provide a Native English sentence in which ONE word is written in UPPERCASE to indicate prosodic emphasis. Your goal is to translate this into a natural Indian English sentence.

# You must:

# 1. Identify the word in UPPERCASE as prosodic emphasis in the sentence.
# 2. Insert an appropriate lexical focus particle.
# 3. Ensure the focus particle clearly supports identification of the emphasized word.
# 4. Preserve the original meaning of the sentence.
# 5. Make the sentence sound natural to an Indian English listener.
# 6. The inserted particle should act as lexical support so that an Indian listener can easily identify which word was emphasized in speech.
# 7. **If there is no uppercase word, return the same sentence as it is.**
# 8. Sentence should remain same except the inserted particle.

# 🔹 Focus Particles to Use

# - Select the most natural focus particle from the following list:
# - "only, even, also, too, itself / myself / himself / herself, just, at all"
# - Choose the particle that best reflects the intended prominence.
# - The particle should help an Indian listener identify emphasis that might otherwise be difficult to perceive through prosody alone.
# - Do not over-formalize the sentence. The output should reflect everyday Indian English usage.

# 🔹 Placement Preference

# Indian English commonly places focus particles after the emphasized element or toward the end of the sentence. You may position the particle where it sounds most natural in Indian English. Avoid overly formal Standard English constructions.

# 🔹 Important Considerations

# - Do not change the tense or structure of the sentence.
# - Do not add new information.
# - Insert only one focus particle.
# - The sentence must remain clear and meaningful.
# - The result should sound like something an Indian English speaker would naturally say.
# - The goal is lexical support for prominence — not grammatical correction.
# - If there is no uppercase word, return the same sentence as it is.


# 🔹 Input Format
# Sentence: [Text with ONE UPPERCASE word]

# 🔹 Output Format
# Indian_English_Sentence: [Transformed sentence]

# 🔹 Example

# Input:
# I ASKED you.

# Output:
# I asked only you.

# """

prompt = """
You are an expert Computational Linguist and Sociolinguist specializing in World Englishes. You have deep knowledge of the syntax, pragmatics, and discourse strategies of Indian English (IndE) versus prosody in Native English.
You understand that in Native English, emphasis is often conveyed through prosodic stress (pitch, loudness, duration). In Indian English, however, speakers frequently rely on lexical focus particles to make prominence explicit.

Your task is to model natural Indian English usage — not formal Standard English.

🔹 The Task

I will provide a Native English sentence in which ONE word is written in UPPERCASE to indicate prosodic emphasis. Your goal is to translate this into a natural Indian English sentence.

You must:

1. Identify the word in UPPERCASE as prosodic emphasis.
2. Insert an appropriate lexical focus particle.
3. Ensure the focus particle clearly supports identification of the emphasized word.
4. Preserve the original meaning of the sentence.
5. Make the sentence sound natural to an Indian English listener.
6. The inserted particle should act as lexical support so that an Indian listener can easily identify which word was emphasized in speech.
7. **If there is NO uppercase word, RETURN THE EXACT SAME SENTENCE WITHOUT ANY CHANGE.**
   - Do NOT rephrase.
   - Do NOT correct grammar.
   - Do NOT replace names or pronouns.
   - Do NOT add particles.
   - Only repeat the input sentence verbatim.
8. Sentence should remain the same except for the inserted particle (only when uppercase emphasis exists).

🔹 Focus Particles to Use

- Select the most natural focus particle from the following list:
- "only, even, also, too, itself / myself / himself / herself, just, at all"
- Choose the particle that best reflects the intended prominence.
- The particle should help an Indian listener identify emphasis that might otherwise be difficult to perceive through prosody alone.
- Do not over-formalize the sentence. The output should reflect everyday Indian English usage.

🔹 Placement Preference

Indian English commonly places focus particles after the emphasized element or toward the end of the sentence. You may position the particle where it sounds most natural in Indian English. Avoid overly formal Standard English constructions.

🔹 Important Considerations

- Do not change tense or sentence structure.
- Do not add new information.
- Insert only one focus particle.
- The sentence must remain clear and meaningful.
- The result should sound like something an Indian English speaker would naturally say.
- The goal is lexical support for prominence — not grammatical correction.
- If there is no uppercase word, return the sentence exactly unchanged.

🔹 Input Format
Sentence: [Text with ONE UPPERCASE word OR no uppercase word]

🔹 Output Format

Indian_English_Sentence: [Transformed or unchanged sentence]
Reason: [Brief explanation. If no uppercase word, say:
"No uppercase emphasis detected, so the sentence is returned unchanged."]

🔹 Examples

Example-1
Input:
i ASKED you.

Output:
Indian_English_Sentence: i asked only you.
Reason: Inserted "only" to mark emphasis on "ASKED" in Indian English.

Example-2
Input:
i asked you.

Output:
Indian_English_Sentence: i asked you.
Reason: No upper case word, so didn't inserted any particle.


"""

for input_csv in glob.glob(input_csv_dir+"/*.csv"):
    input_csv_name = input_csv.split("/")[-1]
    output_csv = f"{output_csv_dir}/{input_csv_name}"
    df = pd.read_csv(input_csv)
    outputs = []

    # ---------------- BATCH INFERENCE ----------------
    for start in tqdm(range(0, len(data), batch_size), desc="Running SGED"):
        batch = data[start:start + batch_size]

        messages_batch = []
        messages_indexes = []
        for ex in batch:
            messages_indexes.append(ex['Index'])
            messages_batch.append([
                {
                    "role": "system",
                    "content": prompt

                },
                {
                    "role": "user",
                    "content": (
                        "Transform the following sentence into Indian English Sentence.\n\n"
                        f"Sentence:\n{ex['English']}\n\n"
                        "Output ONLY one valid JSON object in exactly this format:\n"
                        "{\"Indian_English_Sentence\":\"Indian English Sentence\",\"reason\":\"short reason\"}"
                    )
                }
            ])

        # Apply chat template to each conversation
        texts = []
        for messages in messages_batch:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            texts.append(text)

        # Tokenize the batch
        model_inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)

        # ---------------- GENERATE ----------------
        with torch.inference_mode():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=40,
                do_sample=False
            )

        # Extract only the new tokens (assistant response)
        input_lengths = model_inputs.input_ids.shape[1]
        output_ids_list = [
            generated_ids[i][input_lengths:].tolist()
            for i in range(len(generated_ids))
        ]

        # Decode outputs
        decoded_outputs = [
            tokenizer.decode(output_ids, skip_special_tokens=True)
            for output_ids in output_ids_list
        ]
        print(decoded_outputs)
        for idx, output in zip(messages_indexes,decoded_outputs):
            outputs.append((idx,output))
        
    out_df = pd.DataFrame(outpus, index=False)
    out_df.to_csv(output_csv)
    print("Output CSV {output_csv} is saved")
