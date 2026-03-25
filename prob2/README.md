# Character-Level Name Generation Using RNN Variants

**NLU Assignment 2 — Problem 2** | B23CS1008

Generate Indian names character-by-character using three from-scratch RNN architectures:
1. **Vanilla RNN** — classic Elman RNN with tanh activation
2. **Bidirectional LSTM** — forward + backward LSTM cells with gating
3. **RNN with Bahdanau Attention** — LSTM + additive attention over past hidden states

All recurrent cells are implemented manually (no `nn.RNN` / `nn.LSTM`), only using `nn.Linear`, `nn.Embedding`, and `nn.Parameter`.

---

## Results Summary

| Model | Parameters | Novelty (%) | Diversity | Training Time |
|-------|-----------|------------|-----------|---------------|
| Vanilla RNN | 25,405 | 97.5% | 0.960 | ~31s |
| BiLSTM | 178,010 | 100.0% | 1.000 | ~109s |
| RNN + Attention | 153,662 | 44.2% | 0.869 | ~172s |

**Sample generated names:**
- Vanilla RNN: Anandari, Chanakant, Shamhan, Dhayugushin
- RNN + Attention: Wadekar, Chetan, Ilayaraja, Hriday, Tundev

---

## Project Structure

```
prob_2/
├── main.py                 # Entry point — runs everything end-to-end
├── models.py               # All 3 model architectures (from scratch)
├── dataset.py              # Character-level data loading & vocab building
├── train.py                # Training loop, generation, pipeline orchestration
├── evaluate.py             # Novelty, diversity, qualitative analysis
├── TrainingNames.txt       # Dataset: 1000 Indian names
├── report.tex              # Generated LaTeX report
├── report.pdf              # Compiled PDF report
├── training_results.json   # Raw training metrics
├── evaluation_results.json # Raw evaluation metrics
├── generated/              # Generated name files (one per model)
│   ├── VanillaRNN_names.txt
│   ├── BiLSTM_names.txt
│   └── RNN_Attention_names.txt
├── checkpoints/            # Saved model weights (.pt files)
└── README.md               # This file
```

---

## Setup & Installation

### Option A: Conda (Recommended)

```bash
# Create conda environment
conda create -n nlu_a2 python=3.10 -y
conda activate nlu_a2

# Install PyTorch (CPU-only — sufficient for this task)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# (Optional) Install LaTeX for PDF report compilation
# Ubuntu/Debian:
sudo apt install texlive-full
# Or minimal:
sudo apt install texlive-latex-extra texlive-fonts-recommended texlive-science
```

### Option B: Python venv

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install PyTorch (CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## Running

```bash
# Run the full pipeline (train → generate → evaluate → report)
python main.py
```

This will:
1. Load 1000 Indian names from `TrainingNames.txt`
2. Build a character vocabulary (a-z + special tokens, 29 total)
3. Train all 3 models for 150 epochs each
4. Generate 200 names per model
5. Evaluate novelty & diversity

**Expected runtime:** ~5 minutes on CPU.


---

## Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Hidden size | 128 | Balance between capacity and overfitting |
| Embedding size | 32 | Small vocab (~30 chars) doesn't need large embeddings |
| Learning rate | 0.003 | Standard for Adam optimizer |
| Epochs | 150 | Sufficient for convergence |
| Batch size | 64 | ~16 batches per epoch |
| Dropout | 0.1 | Light regularisation |
| Gradient clipping | 5.0 | Prevents exploding gradients |
| Temperature | 0.8 | Generation sampling temperature |
| Names generated | 200 | Per model, for evaluation |

---

## Key References

1. Elman, J. (1990). Finding structure in time. *Cognitive Science*, 14(2).
2. Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8).
3. Schuster, M. & Paliwal, K. (1997). Bidirectional RNNs. *IEEE Trans. Signal Processing*.
4. Bahdanau, D. et al. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. *ICLR*.
5. Karpathy, A. (2015). The Unreasonable Effectiveness of Recurrent Neural Networks. [Blog](https://karpathy.github.io/2015/05/21/rnn-effectiveness/).
6. Kingma, D. & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR*.

See `report.pdf` for the complete reference list (16 references).

---

## Dependencies

- **Python** 3.10+
- **PyTorch** 2.x (CPU-only is fine)
- No other Python packages required
