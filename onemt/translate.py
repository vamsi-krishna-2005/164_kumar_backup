import os
import json
import numpy as np
import ctranslate2
import sentencepiece as spm
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Paths
# BASE_DIR = os.path.dirname(__file__)
BASE_DIR = "/mnt/data/kumar/models/iiith-onemtbig/model_onemtbig/1"
SUBWORD_MODEL_PATH = os.path.join(BASE_DIR, "onemtbig_spm.model")
CT2_MODEL_PATH = os.path.join(BASE_DIR, "ct2_model")

# Language maps
iso_to_internal = {
    "as": "asm_Beng", "aw": "awa_Deva", "bn": "ben_Beng", "bh": "bho_Deva",
    "br": "bra_Deva", "bx": "brx_Deva", "doi": "doi_Deva", "go": "gom_Deva",
    "gn": "gon_Deva", "gu": "guj_Gujr", "hi": "hin_Deva", "hg": "hingh_Deva",
    "hc": "hoc_Wara", "kn": "kan_Knda", "ks": "kas_Arab", "ka": "kas_Deva",
    "kh": "kha_Latn", "lu": "lus_Latn", "ma": "mai_Deva", "mg": "mag_Deva",
    "ml": "mal_Mlym", "mr": "mar_Deva", "mn": "mni_Beng", "np": "npi_Deva",
    "or": "ory_Orya", "pa": "pan_Guru", "sa": "san_Deva", "st": "sat_Olck",
    "si": "sin_Sinh", "sn": "snd_Arab", "ta": "tam_Taml", "tc": "tcy_Knda",
    "te": "tel_Telu", "ur": "urd_Arab", "en": "eng_Latn", "xr": "xnr_Deva"
}

familymap = {
    "asm_Beng": "Magadhi", "awa_Deva": "CentralIndic", "ben_Beng": "Magadhi",
    "bho_Deva": "Magadhi", "bra_Deva": "CentralIndic", "brx_Deva": "TibetoBurman",
    "doi_Deva": "WesternIndic", "eng_Latn": "WestGermanic", "gom_Deva": "Maharashtri",
    "gon_Deva": "Dravidian", "guj_Gujr": "WesternIndic", "hin_Deva": "CentralIndic",
    "hingh_Deva": "CentralIndic", "hoc_Wara": "AustroAsiatic", "kan_Knda": "Dravidian",
    "kas_Arab": "WesternIndic", "kas_Deva": "WesternIndic", "kha_Latn": "AustroAsiatic",
    "lus_Latn": "TibetoBurman", "mag_Deva": "Magadhi", "mai_Deva": "Magadhi",
    "mal_Mlym": "Dravidian", "mar_Deva": "Maharashtri", "mni_Beng": "TibetoBurman",
    "npi_Deva": "CentralIndic", "ory_Orya": "Magadhi", "pan_Guru": "WesternIndic",
    "san_Deva": "Vedic", "sat_Olck": "AustroAsiatic", "sin_Sinh": "Maharashtri",
    "snd_Arab": "WesternIndic", "tam_Taml": "Dravidian", "tcy_Knda": "Dravidian",
    "tel_Telu": "Dravidian", "urd_Arab": "CentralIndic", "xnr_Deva": "CentralIndic"
}

def add_family(lang):
    return familymap[lang] + '+' + lang

# Load SentencePiece and CTranslate2 model
s = spm.SentencePieceProcessor(model_file=SUBWORD_MODEL_PATH)
model = ctranslate2.Translator(CT2_MODEL_PATH, device="cuda")

def get_model_inputs(source_text, sl, tl, max_input_subwords=254):
    """Split text into manageable subword chunks for translation."""
    model_inputs = []
    if source_text == "":
        return model_inputs

    nsl = iso_to_internal[sl]
    ntl = iso_to_internal[tl]

    while True:
        model_input = s.encode(
            f"###Translate$${add_family(nsl)}-to-{add_family(ntl)}### {source_text}",
            out_type=str
        )

        if len(model_input) <= max_input_subwords:
            model_inputs.append(model_input)
            break
        else:
            latest_end_positions = [
                i for i, m in enumerate(model_input)
                if ('.' in m or '?' in m or '!') and i <= max_input_subwords
            ]
            if latest_end_positions:
                latest_end_position = latest_end_positions[-1]
                model_inputs.append(model_input[:latest_end_position + 1])
                source_text = s.decode(model_input[latest_end_position + 1:])
            else:
                model_inputs.append(model_input[:max_input_subwords])
                source_text = s.decode(model_input[max_input_subwords:])

    return model_inputs

def translate_texts(source_texts, source_lang, target_lang, model_id="offline_model"):
    """Perform translation for a list of sentences."""
    logging.info(f"Translating {len(source_texts)} texts from {source_lang} → {target_lang}")

    if source_lang not in iso_to_internal or target_lang not in iso_to_internal:
        raise ValueError(f"Unsupported language codes: {source_lang}, {target_lang}")

    model_inputs, input_lengths = [], []
    for text in source_texts:
        chunks = get_model_inputs(text, source_lang, target_lang)
        model_inputs.extend(chunks)
        input_lengths.append(len(chunks))

    # Run translation
    translations = [s.decode(r.hypotheses[0]) for r in model.translate_iterable(
        model_inputs, beam_size=5, replace_unknowns=True
    )]

    # Recombine chunks
    split_points = np.cumsum(input_lengths)
    merged = [
        " ".join(translations[start:end])
        for start, end in zip([0] + list(split_points[:-1]), split_points)
    ]

    results = [{"source": src, "target": tgt} for src, tgt in zip(source_texts, merged)]
    output = {
        "output": results,
        "config": {
            "modelId": model_id,
            "language": {
                "sourceLanguage": source_lang,
                "targetLanguage": target_lang
            }
        }
    }

    logging.info(f"Translation completed for {len(results)} sentences.")
    return output

if __name__ == "__main__":
    # Example usage
    example_input = {
        "config": {
            "modelId": "offline_ct2_demo",
            "language": {"sourceLanguage": "en", "targetLanguage": "hi"}
        },
        "input": [
            {"source": "All songs written by David J. Matthews except where noted."},
            {"source": 'There are various standards for "acid-free" paper, with differing requirements.'}
        ]
    }

    source_texts = [item["source"] for item in example_input["input"]]
    source_lang = example_input["config"]["language"]["sourceLanguage"]
    target_lang = example_input["config"]["language"]["targetLanguage"]

    output = translate_texts(source_texts, source_lang, target_lang, example_input["config"]["modelId"])
    print(json.dumps(output, indent=2, ensure_ascii=False))
