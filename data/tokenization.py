import spacy

spacy_en = spacy.blank("en")
spacy_de = spacy.blank("de")

# Eng tokenizer
def tokenizer_en(sentence):
    tokens = spacy_en.tokenizer(sentence)

    return [token.text.lower() for token in tokens]

# German tokenizer
def tokenizer_de(sentence):
    tokens = spacy_de.tokenizer(sentence)

    return [token.text.lower() for token in tokens]


## ==========================================================

# Creating the vocabulary

from collections import Counter

special_tokens = ["<unk>", "<pad>", "<sos>", "<eos>"]

def build_vocab(sentences, tokenizer, min_freq=2):

    counter=Counter()

    for sentence in sentences:
        tokens = tokenizer(sentence)

        counter.update(tokens)

    # Keep tokens that appear at least min_freq times
    vocab = special_tokens + [
        word for word, freq in sorted(
            counter.items(),
            key=lambda x: (-x[1], x[0])
        )
        if freq >= min_freq and word not in special_tokens
    ]

    # Create token-to-ID dictionary
    stoi = {word: idx for idx, word in enumerate(vocab)}

    # Create ID-to-token dictionary
    itos = {idx: word for idx, word in enumerate(vocab)}

    return stoi, itos


#==================================================================
# test vocabulary

from datasets import load_dataset
import json

# Load dataset
dataset = load_dataset("bentrevett/multi30k")

train_data = dataset["train"]

# Extract English and German sentences
english_sentences = [
    item["en"]
    for item in train_data
]

german_sentences = [
    item["de"]
    for item in train_data
]

# Build English vocabulary
en_stoi, en_itos = build_vocab(
    english_sentences,
    tokenizer_en
)

# Build German vocabulary
de_stoi, de_itos = build_vocab(
    german_sentences,
    tokenizer_de
)

# Display vocabulary sizes
print("English vocabulary size:", len(en_stoi))
print("German vocabulary size:", len(de_stoi))

# Test tokenization
english = "Hello, how are you?"
german = "Hallo, wie geht es dir?"

print("\nEnglish tokens:", tokenizer_en(english))
print("German tokens:", tokenizer_de(german))

# Display numerical representations
english_ids = [
    en_stoi.get(token, en_stoi["<unk>"])
    for token in tokenizer_en(english)
]

german_ids = [
    de_stoi.get(token, de_stoi["<unk>"])
    for token in tokenizer_de(german)
]

print("\nEnglish IDs:", english_ids)
print("German IDs:", german_ids)

# Save vocabularies
with open("data/vocab.json", "w", encoding="utf-8") as f:

    json.dump({
        "en_stoi": en_stoi,
        "en_itos": en_itos,
        "de_stoi": de_stoi,
        "de_itos": de_itos
    }, f, ensure_ascii=False)

print("\nVocabulary saved successfully!")