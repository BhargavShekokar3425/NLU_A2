"""
main.py - Run the entire pipeline end-to-end
=============================================

This is the ONE script you run to:
1. Train all 3 models on the Indian names dataset
2. Generate names with each model
3. Evaluate novelty & diversity

Usage:
    python main.py

That's it. Go grab a coffee while it trains.

REFERENCES:
  - See models.py for architecture references
  - See train.py for training strategy references
  - See evaluate.py for evaluation metric references

WHAT'S HAPPENING UNDER THE HOOD:
  1. Load 1000 Indian names from TrainingNames.txt
  2. Build character vocabulary (a-z + special tokens)
  3. Create 3 models: VanillaRNN, BiLSTM, RNN+Attention
  4. Train each one for 150 epochs on the name prediction task
  5. Generate 200 names per model
  6. Compute novelty (% new names) and diversity (% unique)

ALTERNATIVES TO THIS PIPELINE:
  - Could use Weights & Biases for experiment tracking
  - Could use Ray Tune for hyperparameter search
  - Could use tensorboard for live loss visualization
  - But we're keeping it simple and self-contained
"""

import os
import sys
import time

# make sure we're in the right directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from train import run_full_pipeline
from evaluate import full_evaluation
# from generate_report import generate_report


def main():
    """
    Main entry point. Runs everything.
    
    Pro tip: if training takes too long, reduce num_epochs to 80-100.
    Quality will be slightly worse but it'll be much faster.
    """
    
    print("=" * 60)
    print("  CHARACTER-LEVEL NAME GENERATION USING RNN VARIANTS")
    print("  NLU Assignment 2 - Problem 2")
    print("=" * 60)
    
    total_start = time.time()
    
    # ============================================
    # PHASE 1: TRAIN ALL MODELS & GENERATE NAMES
    # ============================================
    # This is the heavy lifting. Each model trains for 150 epochs.
    # On CPU, expect ~2-5 minutes total for all 3 models.
    # On GPU, much faster obviously.
    
    print("\n" + "=" * 60)
    print("  PHASE 1: TRAINING & GENERATION")
    print("=" * 60)
    
    results = run_full_pipeline(
        data_path='TrainingNames.txt',
        num_epochs=150,      # sweet spot: enough to converge, not too slow
        batch_size=64,       # ~16 batches per epoch for 1000 names
        hidden_size=128,     # capacity: 128 units per hidden state
        embed_size=32,       # character embeddings: 32-dimensional
        lr=0.003,            # Adam learning rate
        num_generate=200,    # 200 names per model for evaluation
    )
    
    # ============================================
    # PHASE 2: EVALUATE ALL MODELS
    # ============================================
    # Compute novelty, diversity, and qualitative analysis
    
    print("\n" + "=" * 60)
    print("  PHASE 2: EVALUATION")
    print("=" * 60)
    
    eval_results = full_evaluation(
        training_names=results['training_names'],
        generated_dict=results['generated_names']
    )
    
    # ============================================
    # PHASE 3: GENERATE REPORT
    # ============================================
    # Beautiful LaTeX report with TikZ diagrams, PGFPlots charts, and analysis
    
    # print("\n" + "=" * 60)
    # print("  PHASE 3: REPORT GENERATION")
    # print("=" * 60)
    
    # report_path = generate_report(
    # training_results_path='training_results.json',
    # eval_results_path='evaluation_results.json',
    # output_path='report.tex'
    # )
    
    # ============================================
    # DONE!
    # ============================================
    
    total_time = time.time() - total_start
    
    print("\n" + "=" * 60)
    print("  ALL DONE!")
    print("=" * 60)
    print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"\n  Output files:")
    # print(f"    - report.tex               (LaTeX source)")
    # print(f"    - report.pdf               (compiled PDF, if pdflatex was found)")
    print(f"    - generated/VanillaRNN_names.txt")
    print(f"    - generated/BiLSTM_names.txt")
    print(f"    - generated/RNN_Attention_names.txt")
    print(f"    - training_results.json    (raw training data)")
    print(f"    - evaluation_results.json  (raw evaluation data)")
    print(f"    - checkpoints/             (saved model weights)")
    # print(f"\n  Compile report: pdflatex report.tex && pdflatex report.tex")
    

if __name__ == '__main__':
    main()
