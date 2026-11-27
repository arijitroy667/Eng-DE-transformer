# Transformer: English-to-German Neural Machine Translation

A PyTorch implementation of the original **Encoder-Decoder Transformer architecture**, based on the research paper *Attention Is All You Need* (2017).

This project implements a Transformer neural machine translation model from scratch to translate English sentences into German. It covers the complete development pipeline, including dataset preparation, tokenization, vocabulary construction, positional encoding, attention mechanisms, encoder-decoder architecture, model training, and autoregressive inference.

The primary objective of this project is to understand and implement the fundamental architecture behind modern Transformer-based AI systems without relying on pretrained translation models.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Research Reference](#research-reference)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Dataset](#dataset)
- [Implementation Details](#implementation-details)
  - [1. Tokenization and Vocabulary](#1-tokenization-and-vocabulary)
  - [2. Token Embeddings](#2-token-embeddings)
  - [3. Positional Encoding](#3-positional-encoding)
  - [4. Scaled Dot-Product Attention](#4-scaled-dot-product-attention)
  - [5. Multi-Head Attention](#5-multi-head-attention)
  - [6. Position-wise Feed-Forward Network](#6-position-wise-feed-forward-network)
  - [7. Transformer Encoder](#7-transformer-encoder)
  - [8. Transformer Decoder](#8-transformer-decoder)
  - [9. Complete Transformer](#9-complete-transformer)
  - [10. Training Pipeline](#10-training-pipeline)
  - [11. Autoregressive Inference](#11-autoregressive-inference)
- [Model Configuration](#model-configuration)
- [Installation](#installation)
- [Dataset and Vocabulary Preparation](#dataset-and-vocabulary-preparation)
- [Training](#training)
- [Inference and Translation](#inference-and-translation)
- [Training Methodology](#training-methodology)
- [Future Improvements](#future-improvements)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Project Overview

The Transformer is a deep learning architecture that relies entirely on attention mechanisms to model relationships between tokens in a sequence.

Unlike traditional recurrent neural networks (RNNs) and Long Short-Term Memory networks (LSTMs), Transformers do not require sequential recurrent processing to understand input sequences.

This project implements an Encoder-Decoder Transformer for English-to-German neural machine translation.

### Key Features

- Complete Transformer architecture implemented using PyTorch.
- Separate English and German token embeddings.
- Sinusoidal positional encoding.
- Scaled Dot-Product Attention.
- Multi-Head Attention.
- Position-wise Feed-Forward Networks.
- Residual connections and Layer Normalization.
- Masked Decoder Self-Attention.
- Encoder-Decoder Cross-Attention.
- Padding and causal attention masks.
- Teacher Forcing during training.
- Cross-Entropy Loss with padding ignored.
- Adam optimization and gradient clipping.
- Model checkpointing based on validation loss.
- Autoregressive text generation.
- Greedy decoding for translation.

The model is trained from randomly initialized weights using parallel English-German sentence pairs.

**No pretrained language model or pretrained translation weights are used.**

---

## Research Reference

This implementation is based on the original research paper:

**Attention Is All You Need**

Authors: Ashish Vaswani et al.

Published: 2017

Research paper: https://arxiv.org/abs/1706.03762

The implementation follows the fundamental Encoder-Decoder architecture proposed in the paper, with a smaller configuration to make experimentation more practical.

---

## Architecture

The model consists of two primary components:

1. Transformer Encoder
2. Transformer Decoder

The Encoder processes the English input and produces contextual representations.

The Decoder uses these representations, together with previously generated German tokens, to generate the translation.

### Overall Architecture

```text
                 ENGLISH INPUT
                       |
                       v
                   Tokenization
                       |
                       v
                    Token IDs
                       |
                       v
                 Token Embedding
                       |
                       v
                Positional Encoding
                       |
                       v
                TRANSFORMER ENCODER
                       |
                       v
                 Encoder Output
                       |
                       |
                       +-----------------------+
                       |                       |
                       |                       v
                       |                 Cross-Attention
                       |                       ^
                       |                       |
                       v                       |
                 TRANSFORMER DECODER <---------+
                       ^
                       |
                 German Embedding
                       ^
                       |
                Positional Encoding
                       ^
                       |
                  German Input
                       |
                       v
                 Decoder Output
                       |
                       v
                 Linear Projection
                       |
                       v
                 German Vocabulary
                       |
                       v
                  Token Prediction
                       |
                       v
                German Translation
```

### Encoder Architecture

Each Encoder layer consists of:

1. Multi-Head Self-Attention.
2. Residual Connection and Layer Normalization.
3. Position-wise Feed-Forward Network.
4. Residual Connection and Layer Normalization.

```text
             Encoder Input
                   |
                   v
          Multi-Head Self-Attention
                   |
                   v
                Add & Norm
                   |
                   v
          Feed-Forward Network
                   |
                   v
                Add & Norm
                   |
                   v
             Encoder Output
```

Multiple Encoder layers are stacked to create the complete Encoder.

### Decoder Architecture

Each Decoder layer consists of:

1. Masked Multi-Head Self-Attention.
2. Residual Connection and Layer Normalization.
3. Encoder-Decoder Cross-Attention.
4. Residual Connection and Layer Normalization.
5. Position-wise Feed-Forward Network.
6. Residual Connection and Layer Normalization.

```text
              Decoder Input
                    |
                    v
         Masked Multi-Head Attention
                    |
                    v
                 Add & Norm
                    |
                    v
          Encoder-Decoder Attention <---- Encoder Output
                    |
                    v
                 Add & Norm
                    |
                    v
          Feed-Forward Network
                    |
                    v
                 Add & Norm
                    |
                    v
              Decoder Output
```

---

## Project Structure

```text
Transformer/
│
├── data/
│   ├── prepare_data.py
│   ├── tokenization.py
│   └── vocab.json
│
├── embeddings.py
│
├── positional_encoding.py
│
├── attention.py
│
├── multi_head_attention.py
│
├── feed_forward.py
│
├── encoder.py
│
├── decoder.py
│
├── transformer.py
│
├── train.py
│
├── main.py
│
├── transformer_model.pth
│
├── requirements.txt
│
└── README.md
```

### File Descriptions

| File | Responsibility |
|---|---|
| `prepare_data.py` | Loads and prepares the parallel translation dataset. |
| `tokenization.py` | Tokenizes sentences and builds English and German vocabularies. |
| `vocab.json` | Stores vocabulary-to-index and index-to-vocabulary mappings. |
| `embeddings.py` | Implements token embeddings. |
| `positional_encoding.py` | Implements sinusoidal positional encoding. |
| `attention.py` | Implements Scaled Dot-Product Attention. |
| `multi_head_attention.py` | Implements Multi-Head Attention. |
| `feed_forward.py` | Implements the position-wise Feed-Forward Network. |
| `encoder.py` | Implements Encoder layers and the complete Encoder. |
| `decoder.py` | Implements Decoder layers and the complete Decoder. |
| `transformer.py` | Combines the Encoder, Decoder, embeddings, masks, and output projection. |
| `train.py` | Implements dataset loading, batching, training, validation, and checkpoint saving. |
| `main.py` | Loads the trained model and performs English-to-German translation. |
| `transformer_model.pth` | Stores the best validation checkpoint. |

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| PyTorch | Deep learning framework |
| spaCy | English and German tokenization |
| Hugging Face Datasets | Dataset loading |
| JSON | Vocabulary storage |

---

## Dataset

The model uses the **Multi30k English-German translation dataset**.

Dataset repository:

https://huggingface.co/datasets/bentrevett/multi30k

The dataset contains parallel English-German sentence pairs.

The dataset is divided into:

| Dataset | Number of Samples |
|---|---:|
| Training | 29,000 |
| Validation | 1,014 |
| Testing | 1,000 |

The training pipeline uses the training and validation splits.

The test split is available for future translation evaluation.

### Example

English:

```text
I love machine learning.
```

German:

```text
Ich liebe maschinelles Lernen.
```

Each sentence is tokenized and converted into numerical token IDs before being passed to the Transformer.

### Special Tokens

The vocabulary contains four special tokens:

| Token | Description |
|---|---|
| `<unk>` | Represents unknown words. |
| `<pad>` | Pads sequences to equal lengths. |
| `<sos>` | Indicates the beginning of a sentence. |
| `<eos>` | Indicates the end of a sentence. |

---

# Implementation Details

## 1. Tokenization and Vocabulary

**File:** `data/tokenization.py`

Before processing sentences, we convert natural language into tokens.

spaCy's blank English and German tokenizers are used.

Example:

```text
Input:
I love machine learning.

Tokens:
["i", "love", "machine", "learning", "."]
```

Each token is mapped to a numerical index using its corresponding vocabulary.

Two separate vocabularies are maintained:

- English vocabulary.
- German vocabulary.

The vocabulary mappings are stored in `data/vocab.json`.

Unknown tokens are mapped to `<unk>`.

---

## 2. Token Embeddings

**File:** `embeddings.py`

Token IDs are converted into dense numerical representations using trainable embedding layers.

Mathematically:

\[
Embedding(x)=E[x]
\]

Where:

- \(x\) represents the token ID.
- \(E\) represents the trainable embedding matrix.

The English and German languages use separate embedding layers.

The embedding dimension is:

\[
d_{model}=256
\]

The embedding representations are scaled by:

\[
\sqrt{d_{model}}
\]

This follows the embedding scaling approach used in the original Transformer.

---

## 3. Positional Encoding

**File:** `positional_encoding.py`

Since Transformers do not use recurrent connections, positional information must be introduced explicitly.

This implementation uses sinusoidal positional encoding.

The mathematical equations are:

\[
PE(pos,2i)=
\sin\left(
\frac{pos}{10000^{2i/d_{model}}}
\right)
\]

\[
PE(pos,2i+1)=
\cos\left(
\frac{pos}{10000^{2i/d_{model}}}
\right)
\]

Where:

- \(pos\) represents token position.
- \(i\) represents embedding dimension index.
- \(d_{model}\) represents embedding dimension.

The positional encoding is added to token embeddings:

\[
X=Embedding(x)+PE
\]

---

## 4. Scaled Dot-Product Attention

**File:** `attention.py`

Scaled Dot-Product Attention calculates the relevance of different tokens in a sequence.

The mathematical formulation is:

\[
Attention(Q,K,V)=
Softmax\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
\]

Where:

- Q = Query.
- K = Key.
- V = Value.
- \(d_k\) = Key dimension.

The implementation also supports attention masks to prevent attention to restricted positions.

---

## 5. Multi-Head Attention

**File:** `multi_head_attention.py`

Instead of performing attention once, Multi-Head Attention performs several attention operations in parallel.

Each attention head learns different relationships between tokens.

The formulation is:

\[
MultiHead(Q,K,V)=
Concat(head_1,\ldots,head_h)W_O
\]

Each attention head is calculated using:

\[
head_i=Attention(QW_i^Q,KW_i^K,VW_i^V)
\]

The implementation uses eight attention heads.

\[
h=8
\]

Each head operates on:

\[
d_k=\frac{256}{8}=32
\]

---

## 6. Position-wise Feed-Forward Network

**File:** `feed_forward.py`

The Feed-Forward Network processes each token representation independently using the same trainable network.

Its architecture consists of:

1. Linear transformation.
2. ReLU activation.
3. Second linear transformation.

Mathematically:

\[
FFN(x)=
ReLU(xW_1+b_1)W_2+b_2
\]

The dimensions are:

\[
256\rightarrow1024\rightarrow256
\]

The same network parameters are shared across all sequence positions.

---

## 7. Transformer Encoder

**File:** `encoder.py`

The Encoder consists of multiple stacked Encoder layers.

Each layer contains:

- Multi-Head Self-Attention.
- Residual connections.
- Layer Normalization.
- Feed-Forward Network.
- Dropout.

The implementation uses Post-LayerNorm:

\[
X_1=LayerNorm(X+MHA(X))
\]

\[
X_2=LayerNorm(X_1+FFN(X_1))
\]

The complete Encoder produces contextual representations of the English input.

---

## 8. Transformer Decoder

**File:** `decoder.py`

The Decoder contains three major sublayers.

### Masked Self-Attention

Prevents the Decoder from accessing future target tokens.

A causal mask is used to restrict attention.

For a sequence length of four:

\[
M=
\begin{bmatrix}
1&0&0&0\\
1&1&0&0\\
1&1&1&0\\
1&1&1&1
\end{bmatrix}
\]

### Encoder-Decoder Cross-Attention

Connects the Encoder and Decoder.

The Query comes from the Decoder, while Key and Value come from the Encoder.

\[
Q=X_{decoder}W_Q
\]

\[
K=X_{encoder}W_K
\]

\[
V=X_{encoder}W_V
\]

This allows the Decoder to use contextual information from the English sentence while generating German tokens.

### Feed-Forward Network

Processes the contextualized Decoder representations.

Each Decoder layer contains three residual connections and three Layer Normalization operations.

---

## 9. Complete Transformer

**File:** `transformer.py`

This file combines all previously implemented components into one complete Encoder-Decoder Transformer.

It contains:

- English token embeddings.
- German token embeddings.
- Positional encoding.
- Transformer Encoder.
- Transformer Decoder.
- Source padding mask.
- Target padding and causal masks.
- Final linear vocabulary projection.

The final projection transforms Decoder representations into German vocabulary logits.

\[
Output=X_{decoder}W+b
\]

The resulting output has the shape:

\[
(B,S,V)
\]

Where:

- B = Batch size.
- S = Target sequence length.
- V = German vocabulary size.

The model returns raw logits, which are used directly by Cross-Entropy Loss during training.

---

## 10. Training Pipeline

**File:** `train.py`

The training pipeline implements the complete supervised learning process.

### Dataset Loading

The Multi30k dataset is loaded using Hugging Face Datasets.

### Batching and Padding

Sentences have different lengths, so padding is applied to create uniform batch dimensions.

PyTorch's `DataLoader` handles batch generation.

### Teacher Forcing

During training, the target German sequence is shifted by one position.

Example:

Decoder input:

```text
<sos> ich liebe maschinelles lernen
```

Expected output:

```text
ich liebe maschinelles lernen <eos>
```

The Decoder receives the correct previous tokens while learning to predict the next token.

### Loss Function

Cross-Entropy Loss measures the difference between predicted vocabulary logits and expected German token IDs.

Padding positions are ignored using:

```python
nn.CrossEntropyLoss(ignore_index=de_pad_idx)
```

### Optimizer

Adam is used to update the model parameters.

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)
```

### Backpropagation

Gradients are calculated using:

```python
loss.backward()
```

Gradient clipping is applied:

```python
torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0
)
```

The optimizer then updates the model parameters.

### Validation

The model is evaluated on the validation dataset after each epoch.

The best checkpoint is saved whenever validation loss improves.

The checkpoint contains:

- Model parameters.
- Optimizer state.
- Vocabulary sizes.
- Padding indices.
- Model configuration.
- Best validation loss.
- Training epoch.

---

## 11. Autoregressive Inference

**File:** `main.py`

After training, the saved Transformer checkpoint is loaded for translation.

The implementation uses Greedy Decoding.

The process begins with:

```text
<sos>
```

The model predicts one German token at a time.

Each newly generated token is appended to the Decoder input.

Generation continues until:

- `<eos>` is generated, or
- The maximum generation length is reached.

The next token is selected using:

```python
next_token = output[:, -1, :].argmax(dim=-1)
```

The generated token IDs are converted back into German words using the vocabulary.

This implements autoregressive translation without requiring any pretrained model.

---

# Model Configuration

The implementation uses a smaller Transformer configuration than the original 2017 model.

This makes experimentation more practical on consumer hardware.

| Hyperparameter | Value |
|---|---:|
| Model dimension (`d_model`) | 256 |
| Attention heads | 8 |
| Feed-Forward dimension (`d_ff`) | 1024 |
| Encoder layers | 3 |
| Decoder layers | 3 |
| Dropout | 0.1 |
| Batch size | 32 |
| Learning rate | 0.0001 |
| Training epochs | 10 |
| Optimizer | Adam |
| Loss function | Cross-Entropy Loss |
| Decoding strategy | Greedy Decoding |

### Original Transformer vs This Implementation

| Parameter | Original Transformer | This Project |
|---|---:|---:|
| Model dimension | 512 | 256 |
| Attention heads | 8 | 8 |
| FFN dimension | 2048 | 1024 |
| Encoder layers | 6 | 3 |
| Decoder layers | 6 | 3 |

The fundamental architecture remains the same, while the model dimensions and depth are reduced.

---

# Installation

## 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate into the project:

```bash
cd Transformer
```

## 2. Create a Virtual Environment

Windows:

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
python -m venv venv
```

```bash
source venv/bin/activate
```

## 3. Install Dependencies

Install PyTorch according to your hardware and operating system.

Official installation instructions:

https://pytorch.org/get-started/locally/

Install the remaining dependencies:

```bash
pip install datasets spacy
```

Alternatively, if a `requirements.txt` file is provided:

```bash
pip install -r requirements.txt
```

---

# Dataset and Vocabulary Preparation

The project uses the Multi30k dataset.

The dataset is loaded through:

```python
from datasets import load_dataset

dataset = load_dataset("bentrevett/multi30k")
```

The vocabulary must be generated before training.

Run the data preparation scripts from the project root:

```bash
python data/prepare_data.py
```

```bash
python data/tokenization.py
```

The vocabulary file should be generated at:

```text
data/vocab.json
```

It must contain English and German vocabulary mappings, including the following special tokens:

```text
<unk>
<pad>
<sos>
<eos>
```

**Important:** The vocabulary used during training must also be used during inference. Changing the vocabulary after training will invalidate the correspondence between token IDs and learned embedding weights.

---

# Training

Once the dataset and vocabulary are ready, execute:

```bash
python train.py
```

The training script automatically:

1. Loads the Multi30k dataset.
2. Loads the English and German vocabularies.
3. Creates training and validation DataLoaders.
4. Initializes the Transformer.
5. Configures the Adam optimizer.
6. Calculates Cross-Entropy Loss.
7. Performs backpropagation.
8. Updates model parameters.
9. Evaluates validation loss.
10. Saves the best-performing checkpoint.

The training script automatically selects CUDA when available; otherwise, it uses CPU.

### Training Output

The terminal displays training and validation loss after each epoch.

Example:

```text
Using device: cuda

==================================================
EPOCH 1/10
==================================================

Batch [100/907] Loss: ...

Epoch Results

Training Loss: ...
Validation Loss: ...

Best model saved!
```

The checkpoint is saved as:

```text
transformer_model.pth
```

The exact filename should match the `MODEL_PATH` configured in `train.py`.

---

# Inference and Translation

After training is completed, execute:

```bash
python main.py
```

The script loads the saved checkpoint and starts an interactive translation interface.

Example:

```text
==================================================
ENGLISH TO GERMAN TRANSLATOR
==================================================

Enter English sentence (or 'exit'):
```

Enter an English sentence:

```text
I love machine learning.
```

The model processes the sentence and generates a German translation.

To terminate the program:

```text
exit
```

### Translation Pipeline

```text
English Sentence
       |
       v
   Tokenization
       |
       v
    Token IDs
       |
       v
     Encoder
       |
       v
  Encoder Output
       |
       v
     Decoder
       |
       v
  Greedy Decoding
       |
       v
 German Token IDs
       |
       v
  Vocabulary Lookup
       |
       v
German Translation
```

---

# Future Improvements

This project provides a foundation for experimenting with Transformer architectures and neural machine translation.

Several improvements can be explored:

### Model Improvements

- Increase the number of Encoder and Decoder layers.
- Experiment with larger embedding dimensions.
- Implement the original Transformer learning-rate schedule.
- Introduce label smoothing.
- Experiment with different positional encoding strategies.

### Training Improvements

- Implement Beam Search.
- Add automatic checkpoint resumption.
- Introduce mixed-precision training.
- Implement learning-rate scheduling.
- Experiment with larger parallel translation datasets.
- Implement early stopping.

### Evaluation Improvements

- Implement BLEU score evaluation.
- Compare Greedy Decoding against Beam Search.
- Evaluate translation quality on the test dataset.
- Analyze attention weights.
- Study training and validation loss curves.

### Engineering Improvements

- Add unit tests for individual Transformer components.
- Add experiment tracking.
- Implement a command-line translation interface.
- Develop a web-based translation interface.
- Add model configuration management.

---

# Acknowledgements

This project was developed as a hands-on implementation of the original Transformer architecture.

References:

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
2. [PyTorch Documentation](https://pytorch.org/docs/stable/index.html).
3. [Hugging Face Datasets](https://huggingface.co/docs/datasets/index).
4. [spaCy Documentation](https://spacy.io/usage).

---

# License

This project is intended for educational and research purposes.

Add an appropriate open-source license, such as the MIT License, if you intend to distribute the repository under those terms.