# Transformer

This directory contains the code for the Transformer model.

## Files

- `annotated_model.py`: Contains the original Transformer class with detailed comments.
- `test.py`: A basic test file to test whether the model is working as expected.
- `model.py`: A clean, modular implementation of the transformer architecture that's easier to understand than the original.
- `tokenizer.py`: Picks the tokenizer for the language pair in the config.
- `config.py`: The settings for the model and the training.
- `dataset.py`: The translation dataset that `train.py` and `demo.py` use.
- `training_utils.py`: The evaluation loop and the timestamp helper that `train.py` and `demo.py` share.
- `train.py`: Trains the model for translation. The details are in [TRAINING.md](./TRAINING.md).
- `demo.py`: A more comprehensive demo that sets up a small translation training task using a subset of the opus-100 dataset.
- `visualization.py`: Tools to visualize key components of the transformer, including attention patterns and positional encodings.

The model in `model.py` successfully implements the core transformer architecture with:

- Pre-norm residual connections for better training stability
- Modular components with clear interfaces
- Built-in text handling and generation capabilities
- Comprehensive parameter configuration

When running the visualization script, it generated several visualization files:

- `attention_patterns.png`: Shows the attention patterns across different heads
- `positional_encoding.png`: Displays the positional encoding patterns

The demonstration shows that the model can:

- Process raw text input directly
- Generate sequences with greedy decoding
- Properly handle masking for attention
- Maintain the correct tensor shapes throughout the network

Since this is an untrained model, the generated sequences aren't meaningful translations - they're just demonstrating the functionality of the architecture itself. With proper training, this model could be used for translation, summarization, or other sequence-to-sequence tasks.

## TODO: Original Paper Replication

- [x] Multi-head attention with encoded embeddings
- [x] Feed forward
- [x] Add & Norm
- [x] Residual connection
- [x] Encoder
- [x] Decoder
- [x] Connection between encoder and decoder
- [x] Create a working architecture with a simple string as input
- [x] Expand the architecture to work with batches
- [ ] Dataset, DataLoader, etc.
- [ ] Training loop
- [ ] Evaluation metrics
- [ ] Inference

---

<p align="center">
    <a href="#table-of-contents">Go to the top</a> | <a href="../1-diving-deeper/README.md">Go back to 1-diving-deeper</a>
</p>
