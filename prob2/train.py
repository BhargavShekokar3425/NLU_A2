"""
train.py - Training loop and name generation pipeline
======================================================

This is where the actual learning happens. The training loop:
1. Feed batches of names into the model
2. Model predicts next character at each position
3. Compare predictions to actual targets (cross-entropy loss)
4. Backpropagate gradients and update weights
5. Repeat until the model gets good at predicting characters

REFERENCES:
  [1] Cross-Entropy Loss for sequence prediction:
      https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
  [2] Adam optimizer (Kingma & Ba, 2015): "Adam: A Method for Stochastic Optimization"
      https://arxiv.org/abs/1412.6980
  [3] Gradient clipping (Pascanu et al., 2013): "On the difficulty of training RNNs"
      https://arxiv.org/abs/1211.5063
  [4] Learning rate scheduling:
      https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  [5] Teacher forcing (Williams & Zipser, 1989):
      https://ieeexplore.ieee.org/document/6795228

TRAINING STRATEGY:
  - We use "teacher forcing" during training: feed the ACTUAL previous character
    as input, not the model's own prediction. This is standard practice.
  - ALTERNATIVE: "scheduled sampling" (Bengio et al., 2015) where you gradually
    switch from teacher forcing to free-running. can improve generation quality.
    https://arxiv.org/abs/1506.03099
  - We clip gradients to prevent explosion (common in RNNs)
  - Adam optimizer because it adapts learning rates per-parameter. 
    ALTERNATIVE: SGD with momentum, but Adam converges faster for small datasets.
"""

import torch
import torch.nn as nn
import time
import random
import os
import json

from models import VanillaRNN, BidirectionalLSTM, RNNWithAttention, count_parameters, get_model_summary
from dataset import load_names, build_vocab, create_dataloader


def train_model(model, dataloader, char_to_idx, num_epochs=100, lr=0.003, 
                clip_grad=5.0, device='cpu', model_name='model', save_dir='checkpoints'):
    """
    Train one model on the name dataset.
    
    Args:
        model: the neural network
        dataloader: batched training data
        char_to_idx: character to index mapping
        num_epochs: how many times to go through the full dataset
        lr: learning rate (0.003 works well for Adam on this task)
            ALTERNATIVE: use lr=0.01 with SGD, or lr=0.001 with AdamW
        clip_grad: max gradient norm for clipping
            prevents exploding gradients - super important for RNNs!
            Ref: Pascanu et al. (2013) [3]
        device: 'cuda' or 'cpu'
        model_name: for saving checkpoints
        save_dir: where to save model weights
    
    Returns:
        losses: list of per-epoch average losses (for plotting)
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model.to(device)
    model.train()
    
    # Cross-entropy loss with padding ignored
    # ignore_index=0 means the PAD token doesn't contribute to loss
    # this is important because we don't want the model to "learn" padding
    criterion = nn.CrossEntropyLoss(ignore_index=char_to_idx['<PAD>'])
    
    # Adam optimizer - the workhorse of modern deep learning
    # betas=(0.9, 0.999) are the defaults and work great
    # weight_decay is L2 regularization - helps prevent overfitting
    # ALTERNATIVE: AdamW (decoupled weight decay) - Loshchilov & Hutter, 2019
    # https://arxiv.org/abs/1711.05101
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    # learning rate scheduler - reduce LR when loss plateaus
    # patience=10 means: if loss doesn't improve for 10 epochs, halve the LR
    # ALTERNATIVE: cosine annealing, warmup+decay, cyclic LR
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    
    losses = []
    best_loss = float('inf')
    
    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Epochs: {num_epochs}, LR: {lr}, Device: {device}")
    print(f"{'='*50}")
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # forward pass
            optimizer.zero_grad()
            logits, _ = model(inputs)
            
            # reshape for cross-entropy: (batch*seq_len, vocab_size) vs (batch*seq_len,)
            # cross-entropy expects: (N, C) and (N,) where C = num classes
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            
            # backward pass
            loss.backward()
            
            # gradient clipping - literally just caps the gradient magnitude
            # without this, RNNs can have gradient norms of 1000+ which blows up training
            # Ref: Pascanu et al. (2013) - showed this is essential for RNNs
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            
            # update weights
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        losses.append(avg_loss)
        scheduler.step(avg_loss)
        
        # print progress every 10 epochs (don't spam the console)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            elapsed = time.time() - start_time
            current_lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch+1:3d}/{num_epochs} | Loss: {avg_loss:.4f} | "
                  f"LR: {current_lr:.6f} | Time: {elapsed:.1f}s")
        
        # save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(save_dir, f'{model_name}_best.pth'))
    
    total_time = time.time() - start_time
    print(f"  Training complete! Best loss: {best_loss:.4f}, Time: {total_time:.1f}s")
    
    # load best model for generation
    model.load_state_dict(torch.load(os.path.join(save_dir, f'{model_name}_best.pth'), 
                                      map_location=device, weights_only=True))
    
    return losses


def generate_names(model, idx_to_char, char_to_idx, num_names=200, 
                   temperature=0.8, max_len=20):
    """
    Generate a bunch of names using the trained model.
    
    Strategy: 
    - For each name, randomly pick a starting character from the alphabet
    - Let the model generate the rest character by character
    - Capitalize first letter (because names)
    
    temperature=0.8 gives a nice balance:
    - Not too repetitive (would happen at 0.3)
    - Not too random/garbage (would happen at 1.5)
    
    ALTERNATIVE: could use nucleus sampling (top-p) from Holtzman et al. (2020)
    "The Curious Case of Neural Text Degeneration"
    https://arxiv.org/abs/1904.09751
    """
    model.eval()
    generated = []
    
    # get all valid starting characters (lowercase letters)
    start_chars = [ch for ch in char_to_idx.keys() 
                   if ch not in ['<PAD>', '<SOS>', '<EOS>'] and ch.isalpha()]
    
    for _ in range(num_names):
        # pick a random starting character
        start_ch = random.choice(start_chars)
        start_idx = char_to_idx[start_ch]
        
        name = model.generate(start_idx, idx_to_char, char_to_idx, 
                             max_len=max_len, temperature=temperature)
        
        # capitalize and clean up
        if name:
            name = name[0].upper() + name[1:] if len(name) > 1 else name.upper()
            # filter out very short names (less than 2 chars) or very long ones
            if 2 <= len(name) <= 20:
                generated.append(name)
    
    return generated


def save_generated_names(names, filepath):
    """save generated names to file, one per line"""
    with open(filepath, 'w', encoding='utf-8') as f:
        for name in names:
            f.write(name + '\n')
    print(f"  Saved {len(names)} names to {filepath}")


def run_full_pipeline(data_path='TrainingNames.txt', num_epochs=150, 
                      batch_size=64, hidden_size=128, embed_size=32,
                      lr=0.003, num_generate=200, device=None):
    """
    THE BIG FUNCTION - runs everything end to end.
    
    1. Load data
    2. Build vocab
    3. Create all 3 models
    4. Train each model
    5. Generate names with each model
    6. Save everything
    
    Returns a dict with all results for the evaluation script to use.
    """
    
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # ---- STEP 1: Load and preprocess data ----
    print("\n[STEP 1] Loading training data...")
    names = load_names(data_path)
    print(f"  Loaded {len(names)} names")
    
    # ---- STEP 2: Build vocabulary ----
    print("\n[STEP 2] Building character vocabulary...")
    char_to_idx, idx_to_char, vocab_size = build_vocab(names)
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Characters: {[ch for ch in char_to_idx if not ch.startswith('<')]}")
    
    # ---- STEP 3: Create dataloader ----
    print("\n[STEP 3] Creating data loader...")
    dataloader = create_dataloader(names, char_to_idx, batch_size=batch_size)
    print(f"  Batch size: {batch_size}, Num batches: {len(dataloader)}")
    
    # ---- STEP 4: Initialize models ----
    print("\n[STEP 4] Initializing models...")
    
    models_dict = {
        'VanillaRNN': VanillaRNN(vocab_size, embed_size, hidden_size),
        'BiLSTM': BidirectionalLSTM(vocab_size, embed_size, hidden_size),
        'RNN_Attention': RNNWithAttention(vocab_size, embed_size, hidden_size),
    }
    
    # print model summaries
    model_summaries = {}
    for name, model in models_dict.items():
        summary, param_count = get_model_summary(model, name)
        model_summaries[name] = {'summary': summary, 'params': param_count}
        print(summary)
    
    # ---- STEP 5: Train all models ----
    all_losses = {}
    all_generated = {}
    training_times = {}
    
    for model_name, model in models_dict.items():
        print(f"\n{'#'*60}")
        print(f"# Training {model_name}")
        print(f"{'#'*60}")
        
        t_start = time.time()
        losses = train_model(
            model, dataloader, char_to_idx,
            num_epochs=num_epochs, lr=lr, device=device,
            model_name=model_name
        )
        t_end = time.time()
        training_times[model_name] = t_end - t_start
        all_losses[model_name] = losses
        
        # ---- STEP 6: Generate names ----
        print(f"\n  Generating {num_generate} names with {model_name}...")
        generated = generate_names(model, idx_to_char, char_to_idx, 
                                  num_names=num_generate, temperature=0.8)
        all_generated[model_name] = generated
        
        # save generated names
        os.makedirs('generated', exist_ok=True)
        save_generated_names(generated, f'generated/{model_name}_names.txt')
        
        # show some samples
        print(f"  Sample generated names ({model_name}):")
        for sample in generated[:10]:
            print(f"    - {sample}")
    
    # ---- STEP 7: Save results ----
    results = {
        'training_names': names,
        'vocab_size': vocab_size,
        'char_to_idx': char_to_idx,
        'idx_to_char': {str(k): v for k, v in idx_to_char.items()},
        'model_summaries': {k: {'params': v['params']} for k, v in model_summaries.items()},
        'losses': {k: v for k, v in all_losses.items()},
        'generated_names': all_generated,
        'training_times': training_times,
        'hyperparameters': {
            'num_epochs': num_epochs,
            'batch_size': batch_size,
            'hidden_size': hidden_size,
            'embed_size': embed_size,
            'learning_rate': lr,
            'num_generate': num_generate,
        }
    }
    
    # save losses for plotting
    with open('training_results.json', 'w') as f:
        json.dump({
            'losses': all_losses,
            'model_params': {k: v['params'] for k, v in model_summaries.items()},
            'training_times': training_times,
            'hyperparameters': results['hyperparameters'],
        }, f, indent=2)
    
    print(f"\n{'='*60}")
    print("  TRAINING COMPLETE!")
    print(f"{'='*60}")
    
    return results


if __name__ == '__main__':
    # run the full pipeline
    # you can tweak these hyperparameters:
    # - num_epochs: more = better (usually), but diminishing returns after ~150
    # - hidden_size: 128 is a good balance between capacity and overfitting risk
    # - lr: 0.003 for Adam is pretty standard
    
    results = run_full_pipeline(
        data_path='TrainingNames.txt',
        num_epochs=150,
        batch_size=64,
        hidden_size=128,
        embed_size=32,
        lr=0.003,
        num_generate=200,
    )
