import torch
import json
import spacy

from transformer import Transformer


# ============================================================
# 1. DEVICE CONFIGURATION
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# 2. TOKENIZERS
# ============================================================

spacy_en = spacy.blank("en")
spacy_de = spacy.blank("de")


def tokenize_en(sentence):

    return [
        token.text.lower()
        for token in spacy_en.tokenizer(sentence)
    ]


def tokenize_de(sentence):

    return [
        token.text.lower()
        for token in spacy_de.tokenizer(sentence)
    ]


# ============================================================
# 3. LOAD VOCABULARY
# ============================================================

with open("data/vocab.json", "r", encoding="utf-8") as f:

    vocab = json.load(f)


en_stoi = vocab["en_stoi"]
de_stoi = vocab["de_stoi"]


# Convert IDs back into words

if "en_itos" in vocab and "de_itos" in vocab:

    en_itos = {
        int(idx): word
        for idx, word in vocab["en_itos"].items()
    }

    de_itos = {
        int(idx): word
        for idx, word in vocab["de_itos"].items()
    }

else:

    en_itos = {
        idx: word
        for word, idx in en_stoi.items()
    }

    de_itos = {
        idx: word
        for word, idx in de_stoi.items()
    }


# ============================================================
# 4. LOAD TRAINED TRANSFORMER
# ============================================================

checkpoint_path = "transformer_model.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location=device
)


# Initialize Transformer

model = Transformer(

    src_vocab_size=checkpoint["src_vocab_size"],

    tgt_vocab_size=checkpoint["tgt_vocab_size"],

    src_pad_idx=checkpoint["src_pad_idx"],

    tgt_pad_idx=checkpoint["tgt_pad_idx"],

    d_model=checkpoint["d_model"],

    num_heads=checkpoint["num_heads"],

    d_ff=checkpoint["d_ff"],

    num_layers=checkpoint["num_layers"],

    dropout=checkpoint["dropout"]

).to(device)


# Load trained weights

model.load_state_dict(
    checkpoint["model_state_dict"]
)


# Evaluation mode

model.eval()


print("Transformer loaded successfully!")


# ============================================================
# 5. TRANSLATION FUNCTION
# ============================================================

def translate(sentence):

    model.eval()

    # Tokenize English sentence

    tokens = tokenize_en(sentence)


    # Convert English words into IDs

    src_ids = [
        en_stoi.get(token, en_stoi["<unk>"])
        for token in tokens
    ]


    # Add SOS and EOS

    src_ids = (
        [en_stoi["<sos>"]]
        + src_ids
        + [en_stoi["<eos>"]]
    )


    # Convert into tensor

    src = torch.tensor(
        [src_ids],
        dtype=torch.long
    ).to(device)


    # Start German sequence with SOS

    tgt_ids = [
        de_stoi["<sos>"]
    ]


    # Autoregressive decoding

    max_length = 50

    with torch.no_grad():

        for _ in range(max_length):

            # Convert generated tokens into tensor

            tgt = torch.tensor(
                [tgt_ids],
                dtype=torch.long
            ).to(device)


            # Transformer forward pass

            output = model(src, tgt)


            # Get last position prediction

            next_token = output[:, -1, :].argmax(dim=-1).item()


            # Stop at EOS

            if next_token == de_stoi["<eos>"]:

                break


            # Append predicted token

            tgt_ids.append(next_token)


    # Convert IDs into German words

    translated_words = []

    for idx in tgt_ids[1:]:

        word = de_itos[idx]

        translated_words.append(word)


    # Join tokens

    translation = " ".join(translated_words)

    return translation


# ============================================================
# 6. TEST TRANSLATION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 50)

    print("ENGLISH TO GERMAN TRANSLATOR")

    print("=" * 50)


    while True:

        sentence = input("\nEnter English sentence (or 'exit'): ")

        if sentence.lower() == "exit":

            break


        german_translation = translate(sentence)


        print("\nEnglish:", sentence)

        print("German:", german_translation)