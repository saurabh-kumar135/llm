# LLM From Scratch, Safety Fine-Tuning & Mechanistic Interpretability

End-to-end PyTorch language-modeling experiments progressing from character-level autoregressive baselines to a **124M–1.5B GPT-2 Transformer**, **FineWeb** streaming pretraining, **safety SFT with gradient checkpointing**, and **mechanistic interpretability (`TransformerLens` + L1 Sparse Autoencoders)**.

---

## Repository Contents

### 1. GPT-2 (124M) Transformer From Scratch
- **[`wholeGpt1-Copy2.ipynb`](./wholeGpt1-Copy2.ipynb):** Full PyTorch GPT-2 124M architecture (`GPT_CONFIG_124M`: `vocab_size=50257`, `context_length=1024`, `emb_dim=768`, `n_heads=12`, `n_layers=12`) implementing `MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`, residual `TransformerBlock`, `GPTModel`, `tiktoken` tokenization, `GPTDatasetV1`, training loop, and autoregressive generation (inspired by Sebastian Raschka's *Build a Large Language Model (From Scratch)*).

### 2. Kaggle Training, Interpretability & Constrained Tool-Calling Notebooks (`notebooks/`)
- **[`notebooks/parallelism-demo-llm.ipynb`](./notebooks/parallelism-demo-llm.ipynb)** ([Kaggle](https://www.kaggle.com/code/saurabhkumar135/parallelism-demo-llm)): Streams HuggingFace **FineWeb** text into NumPy memory-mapped binary shards (`tokenize_to_memmap`, `MemmapDataset`) for checkpointed GPT-2 pretraining.
- **[`notebooks/fine-tunning.ipynb`](./notebooks/fine-tunning.ipynb)** ([Kaggle](https://www.kaggle.com/code/saurabhkumar135/fine-tunning)): Full GPT-2 (`Small` → `XL`) safety fine-tuning on Bianchi et al.'s safety mix (`3%` mix + Alpaca `-100` response-only loss masking), including a `46 → 48` layer GPT-2 XL fix and `TransformerBlock` gradient checkpointing + `bfloat16` AMP to resolve GPU OOM.
- **[`notebooks/transformer-circuits-replication.ipynb`](./notebooks/transformer-circuits-replication.ipynb)** ([Kaggle](https://www.kaggle.com/code/saurabhkumar135/notebook581615e15a)): Replicates Anthropic's *A Mathematical Framework for Transformer Circuits* using **`TransformerLens`** (`HookedTransformer`, induction heads, QK/OV circuit decomposition).
- **[`notebooks/sparse-autoencoders1.ipynb`](./notebooks/sparse-autoencoders1.ipynb)** ([Kaggle](https://www.kaggle.com/code/saurabhkumar135/sparse-autoencoders1)): Trains an L1-penalized Sparse Autoencoder (`class SAE(nn.Module)`) on frozen layer-20 residual activations and runs `generate_with_sae_intervention` feature steering.
- **[`notebooks/mistral-cfg-tool-calling.ipynb`](./notebooks/mistral-cfg-tool-calling.ipynb)** ([Kaggle](https://www.kaggle.com/code/saurabhkumar135/mistral-cfg-tool-calling-kaggle-final-output-ipynb)): Custom `HavenToCFGLogitsProcessor` constraining `Mistral-7B-Instruct` decoding to valid JSON tool-call schemas.

### 3. Character-Level Autoregressive Foundations (`makemore.py`)
- **[`makemore.py`](./makemore.py) & [`names.txt`](./names.txt):** Preserved foundational character-level autoregressive implementation by **Andrej Karpathy** (`Bigram → MLP → WaveNet/CNN → RNN → LSTM → GRU → Transformer`), used as the starting baseline before moving to subword BPE GPT-2 models above.
