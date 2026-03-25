# NLU Assignment 2

This repository contains my complete submission for NLU Assignment 2, organized into two problem folders and one combined report.

## Repository Description

The project is split into:
- Problem 1: Word2Vec-based corpus building, training, semantic analysis, and visualization on IIT Jodhpur text data
- Problem 2: Character-level name generation using Vanilla RNN, BiLSTM, and RNN with Attention

A single combined assignment report is included as `report.pdf`.

## Quick Navigation

- Problem 1 README: [prob1/README.md](prob1/README.md)
- Problem 2 README: [prob2/README.md](prob2/README.md)
- Combined Report: [report.pdf](report.pdf)

## Folder Structure

```text
github/
├── prob1/
│   ├── README.md
│   ├── data_collector.py
│   ├── preprocessor.py
│   ├── word2vec_trainer.py
│   ├── semantic_analysis.py
│   ├── visualizer.py
│   ├── main.py
│   ├── prob1.pdf
│   ├── requirements.txt
│   ├── environment.yml
│   ├── models/
│   ├── data/
│   └── outputs/
├── prob2/
│   ├── README.md
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── main.py
│   ├── prob2.pdf
│   ├── training_results.json
│   ├── evaluation_results.json
│   ├── TrainingNames.txt
│   ├── checkpoints/
│   └── generated/
└── report.pdf
```

## How to Run

### Problem 1

```bash
cd prob1
python main.py
```

### Problem 2

```bash
cd prob2
python main.py
```

## Deliverables Included

- Full source code for both problems
- Processed corpus and vocabulary files (Problem 1)
- Trained model checkpoints (Problem 1 and Problem 2)
- Generated outputs and visualizations
- Combined final report as `report.pdf`

## Author

Bhargav Shekokar  
B23CS1008
