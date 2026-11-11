# Dataset: OPUS-100 (English to Urdu)

## Description
OPUS-100 is an English-centric multilingual corpus covering 100 languages sampled from the OPUS open-source collection. The English-Urdu (`en-ur`) pair comprises approximately 750,000 parallel training sentences and 2,000 official validation and test sentence pairs drawn from diverse web sources, subtitles, and localization files.

- **Source**: Hugging Face Datasets / OPUS Collection
- **Corpus URL**: [https://huggingface.co/datasets/Helsinki-NLP/opus-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100)
- **Pretrained Translation Model**: [Helsinki-NLP/opus-mt-en-ur](https://huggingface.co/Helsinki-NLP/opus-mt-en-ur)
- **Citation**: Zhang, B., Williams, P., Titov, I., & Sennrich, R. (2020). Improving Massively Multilingual Neural Machine Translation and Zero-Shot Translation. *Proceedings of ACL 2020*.

## Download & Loading Instructions

### Programmatic Streaming via Hugging Face Datasets
You can fetch the official train, validation, and test splits directly via the `datasets` library:
```python
from datasets import load_dataset

# Load OPUS-100 English-Urdu splits
dataset = load_dataset("Helsinki-NLP/opus-100", "en-ur")
train_data = dataset["train"]
val_data = dataset["validation"]
test_data = dataset["test"]
```

### Pretrained MarianMT Checkpoint
Pretrained weights for baseline benchmarking are automatically fetched via:
```python
from transformers import MarianMTModel, MarianTokenizer

model_name = "Helsinki-NLP/opus-mt-en-ur"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)
```
