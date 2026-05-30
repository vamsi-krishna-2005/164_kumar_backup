from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "mistralai/Mistral-7B-Instruct-v0.3"
hf_token = "YOUR_HF_TOKEN_HERE"
cache_dir = "/mnt/data/kumar/cache"
tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)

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

Indian_English_Sentence: [Transformed or same sentence]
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

Transform the following sentence into Indian English Sentence.

Sentence: i thought you said that you didnt trust tom

"""

def get_current_weather(location: str, format: str):
    """
    Get the current weather

    Args:
        location: The city and state, e.g. San Francisco, CA
        format: The temperature unit to use. Infer this from the users location. (choices: ["celsius", "fahrenheit"])
    """
    pass

conversation = [{"role": "user", "content": prompt}]
tools = [get_current_weather]


# format and tokenize the tool use prompt 
inputs = tokenizer.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
)

model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto", cache_dir=cache_dir)

inputs.to(model.device)
outputs = model.generate(**inputs, max_new_tokens=1000)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
