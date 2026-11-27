import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from datasets import load_dataset

from functools import partial

import spacy
import json
import random


# ============================================================
# 1. CONFIGURATION
# ============================================================

BATCH_SIZE = 32
NUM_EPOCHS = 10

D_MODEL = 256
NUM_HEADS = 8
D_FF = 1024
NUM_LAYERS = 3
DROPOUT = 0.1

LEARNING_RATE = 0.0001

MODEL_PATH = "transformer_model.pth"
VOCAB_PATH = "data/vocab.json"

SEED = 42


# Set random seeds
random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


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
# 3. TRANSLATION DATASET
# ============================================================

class TranslationDataset(Dataset):

    def __init__(self, data, en_stoi, de_stoi):

        self.data = data

        self.en_stoi = en_stoi
        self.de_stoi = de_stoi


    def __len__(self):

        return len(self.data)


    def __getitem__(self, idx):

        item = self.data[idx]

        # Extract English and German sentences

        if "translation" in item:

            english = item["translation"]["en"]
            german = item["translation"]["de"]

        else:

            english = item["en"]
            german = item["de"]


        # Tokenization

        en_tokens = tokenize_en(english)
        de_tokens = tokenize_de(german)


        # Convert tokens into numerical IDs

        en_ids = [
            self.en_stoi.get(token, self.en_stoi["<unk>"])
            for token in en_tokens
        ]

        de_ids = [
            self.de_stoi.get(token, self.de_stoi["<unk>"])
            for token in de_tokens
        ]


        # Add Start and End tokens

        en_ids = (
            [self.en_stoi["<sos>"]]
            + en_ids
            + [self.en_stoi["<eos>"]]
        )

        de_ids = (
            [self.de_stoi["<sos>"]]
            + de_ids
            + [self.de_stoi["<eos>"]]
        )


        # Convert to PyTorch tensors

        return (
            torch.tensor(en_ids, dtype=torch.long),
            torch.tensor(de_ids, dtype=torch.long)
        )


# ============================================================
# 4. COLLATE FUNCTION (PADDING)
# ============================================================

def collate_fn(batch, en_pad_idx, de_pad_idx):

    # Separate English and German sequences

    src_batch, tgt_batch = zip(*batch)


    # Pad English sequences

    src_batch = pad_sequence(
        src_batch,
        batch_first=True,
        padding_value=en_pad_idx
    )


    # Pad German sequences

    tgt_batch = pad_sequence(
        tgt_batch,
        batch_first=True,
        padding_value=de_pad_idx
    )


    return src_batch, tgt_batch


# ============================================================
# 5. LOAD DATASET AND VOCABULARY
# ============================================================

def prepare_data():

    print("\nLoading dataset...")

    dataset = load_dataset("bentrevett/multi30k")

    train_data = dataset["train"]
    valid_data = dataset["validation"]


    print("Training samples:", len(train_data))
    print("Validation samples:", len(valid_data))


    # Load vocabulary

    with open(VOCAB_PATH, "r", encoding="utf-8") as f:

        vocab = json.load(f)


    en_stoi = vocab["en_stoi"]
    de_stoi = vocab["de_stoi"]


    # Vocabulary sizes

    src_vocab_size = len(en_stoi)
    tgt_vocab_size = len(de_stoi)


    # Special token indices

    en_pad_idx = en_stoi["<pad>"]
    de_pad_idx = de_stoi["<pad>"]


    # Create datasets

    train_dataset = TranslationDataset(
        train_data,
        en_stoi,
        de_stoi
    )

    valid_dataset = TranslationDataset(
        valid_data,
        en_stoi,
        de_stoi
    )


    # Create DataLoaders

    collator = partial(
        collate_fn,
        en_pad_idx=en_pad_idx,
        de_pad_idx=de_pad_idx
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


    print("\nDataLoader created successfully!")

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(valid_loader))

    print("English vocabulary:", src_vocab_size)
    print("German vocabulary:", tgt_vocab_size)


    return (
        train_loader,
        valid_loader,
        src_vocab_size,
        tgt_vocab_size,
        en_pad_idx,
        de_pad_idx
    )


# ============================================================
# 6. TRAINING FUNCTION
# ============================================================

def train(model, loader, optimizer, criterion, device, pad_idx):

    model.train()

    total_loss = 0
    total_tokens = 0


    for batch_idx, (src, tgt) in enumerate(loader):

        # Move data to device

        src = src.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)


        # Teacher Forcing

        tgt_input = tgt[:, :-1]

        tgt_output = tgt[:, 1:]


        # Clear previous gradients

        optimizer.zero_grad()


        # Forward Pass

        output = model(src, tgt_input)


        # Reshape output for CrossEntropyLoss

        output = output.reshape(
            -1,
            output.shape[-1]
        )

        tgt_output = tgt_output.reshape(-1)


        # Calculate Loss

        loss = criterion(
            output,
            tgt_output
        )


        # Backpropagation

        loss.backward()


        # Gradient Clipping

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )


        # Update Model Parameters

        optimizer.step()


        # Accumulate token-weighted loss

        valid_tokens = (tgt_output != pad_idx).sum().item()

        total_loss += loss.item() * valid_tokens

        total_tokens += valid_tokens


        # Print batch progress

        if (batch_idx + 1) % 100 == 0:

            print(
                f"Batch [{batch_idx + 1}/{len(loader)}] "
                f"Loss: {loss.item():.4f}"
            )


    return total_loss / total_tokens


# ============================================================
# 7. VALIDATION FUNCTION
# ============================================================

def evaluate(model, loader, criterion, device, pad_idx):

    model.eval()

    total_loss = 0
    total_tokens = 0


    with torch.no_grad():

        for src, tgt in loader:

            # Move data to device

            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)


            # Teacher Forcing

            tgt_input = tgt[:, :-1]

            tgt_output = tgt[:, 1:]


            # Forward Pass

            output = model(src, tgt_input)


            # Reshape

            output = output.reshape(
                -1,
                output.shape[-1]
            )

            tgt_output = tgt_output.reshape(-1)


            # Calculate Loss

            loss = criterion(
                output,
                tgt_output
            )


            # Accumulate token-weighted loss

            valid_tokens = (tgt_output != pad_idx).sum().item()

            total_loss += loss.item() * valid_tokens

            total_tokens += valid_tokens


    return total_loss / total_tokens


# ============================================================
# 8. MAIN TRAINING PIPELINE
# ============================================================

def main():

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    (
        train_loader,
        valid_loader,
        src_vocab_size,
        tgt_vocab_size,
        en_pad_idx,
        de_pad_idx
    ) = prepare_data()


    # --------------------------------------------------------
    # Device Configuration
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nUsing device:", device)


    # --------------------------------------------------------
    # Import Transformer
    # --------------------------------------------------------

    from transformer import Transformer


    # --------------------------------------------------------
    # Initialize Transformer
    # --------------------------------------------------------

    model = Transformer(

        src_vocab_size=src_vocab_size,

        tgt_vocab_size=tgt_vocab_size,

        src_pad_idx=en_pad_idx,

        tgt_pad_idx=de_pad_idx,

        d_model=D_MODEL,

        num_heads=NUM_HEADS,

        d_ff=D_FF,

        num_layers=NUM_LAYERS,

        dropout=DROPOUT

    ).to(device)


    print(
        "\nTotal trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )


    # --------------------------------------------------------
    # Loss Function
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        ignore_index=de_pad_idx
    )


    # --------------------------------------------------------
    # Adam Optimizer
    # --------------------------------------------------------

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )


    # --------------------------------------------------------
    # Training Configuration
    # --------------------------------------------------------

    best_valid_loss = float("inf")


    # --------------------------------------------------------
    # Training Loop
    # --------------------------------------------------------

    for epoch in range(NUM_EPOCHS):

        print("\n" + "=" * 50)

        print(
            f"EPOCH {epoch + 1}/{NUM_EPOCHS}"
        )

        print("=" * 50)


        # Training

        train_loss = train(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            de_pad_idx
        )


        # Validation

        valid_loss = evaluate(
            model,
            valid_loader,
            criterion,
            device,
            de_pad_idx
        )


        # Display results

        print("\nEpoch Results")

        print(f"Training Loss:   {train_loss:.4f}")

        print(f"Validation Loss: {valid_loss:.4f}")


        # ----------------------------------------------------
        # Save Best Model
        # ----------------------------------------------------

        if valid_loss < best_valid_loss:

            best_valid_loss = valid_loss

            torch.save(
                {
                    "epoch": epoch + 1,

                    "model_state_dict": model.state_dict(),

                    "optimizer_state_dict": optimizer.state_dict(),

                    "best_valid_loss": best_valid_loss,

                    "src_vocab_size": src_vocab_size,

                    "tgt_vocab_size": tgt_vocab_size,

                    "src_pad_idx": en_pad_idx,

                    "tgt_pad_idx": de_pad_idx,

                    "d_model": D_MODEL,

                    "num_heads": NUM_HEADS,

                    "d_ff": D_FF,

                    "num_layers": NUM_LAYERS,

                    "dropout": DROPOUT

                },
                MODEL_PATH
            )

            print("\nBest model saved!")

        else:

            print("\nValidation loss did not improve.")


    print("\n" + "=" * 50)

    print("TRAINING COMPLETED")

    print("=" * 50)

    print("Best validation loss:", best_valid_loss)

    print("Model saved at:", MODEL_PATH)


# ============================================================
# 9. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()