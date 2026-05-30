# 164_kumar_backup

Emergency code backup before E2E server shutdown.

Contains Python scripts, models, and code for:
- Speech-to-Text and Text-to-Text translation
- Prosody-based machine translation
- LLM inference and finetuning
- Data processing utilities

## Large Files & Data

Note: The following directories are NOT included in this repository (stored separately):
- `cache/` - Model caches (excluded)
- `data/` - Training data (excluded)
- `models/` - Pretrained models (excluded)
- Large training directories: `contarsnative_s2tt/`, `llama_finetune_s2tt/`, `prosody_cascaded_ssmt/`, `indic_seamless_stt/`

See `.gitignore` for the complete list of excluded patterns.

## Structure

- `fleurs_benchmarking/` - FLEURS dataset evaluation scripts
- `indic_parler_tts/` - Indian language TTS synthesis
- `monica/` - LLM-based analysis scripts
- `t2tt_evaluation/` - Text-to-Text translation evaluation
- `testing_llama/` - LLaMA model testing
- `onemt/` - One-M-T translation utilities

## Setup

Update the environment variables and paths as needed when deploying to a new server.

---
Created: 2026-05-30
Backup for AI4Bharat-IIT Madras collaboration
