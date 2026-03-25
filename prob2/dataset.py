"""
dataset.py - Character-level dataset handling for name generation


This module handles all the boring-but-essential data stuff:
- Loading names from file
- Building character vocabulary (char <-> index mappings)
- Converting names to padded tensor sequences
- Creating PyTorch DataLoader for batched training

REFERENCES:
  [1] PyTorch Data Loading tutorial:
      https://pytorch.org/tutorials/beginner/data_loading_tutorial.html
  [2] Character-level tokenization approach from Karpathy's char-rnn:
      https://github.com/karpathy/char-rnn
  [3] Padding strategies for variable-length sequences:
      https://pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pad_sequence.html

HOW THE ENCODING WORKS (really simple actually):
  - Each unique character gets an integer ID
  - Special tokens: <PAD>=0, <SOS>=1 (start), <EOS>=2 (end)
  - "Raj" becomes: [<SOS>, R, a, j, <EOS>, <PAD>, <PAD>, ...]
  - Padding ensures all sequences have same length for batching
  
ALTERNATIVE APPROACHES:
  - One-hot encoding: works but wastes memory (vocab_size-dim vectors)
  - Byte-pair encoding (BPE): overkill for character-level, more for words
  - Unicode codepoint encoding: handles more scripts but unnecessary here
"""

import torch
from torch.utils.data import Dataset, DataLoader
import os


class NameDataset(Dataset):
    """
    Custom dataset for character-level name sequences.
    
    Each name is turned into a sequence of character indices with 
    start/end tokens. The model learns to predict each next character
    given the previous ones.
    
    Input sequence:  [<SOS>, R, a, j, e, s, h]
    Target sequence: [R, a, j, e, s, h, <EOS>]
    
    See? The target is just the input shifted by one position.
    This is how all autoregressive language models work - predict next token.
    
    Ref: "teacher forcing" concept from Williams & Zipser (1989)
    https://ieeexplore.ieee.org/document/6795228
    """
    
    def __init__(self, names, char_to_idx, max_len=None):
        self.names = names
        self.char_to_idx = char_to_idx
        
        # max_len: longest name + 2 (for SOS and EOS tokens)
        # ALTERNATIVE: could use dynamic batching (group similar lengths)
        # but for names (mostly 3-15 chars), fixed padding is fine
        if max_len is None:
            self.max_len = max(len(name) for name in names) + 2  # +2 for SOS, EOS
        else:
            self.max_len = max_len
    
    def __len__(self):
        return len(self.names)
    
    def __getitem__(self, idx):
        name = self.names[idx]
        
        # build input: <SOS> + characters
        # build target: characters + <EOS>
        # the model sees the input and tries to predict the target
        
        input_seq = [self.char_to_idx['<SOS>']]
        target_seq = []
        
        for ch in name.lower():  # lowercase everything for consistency
            if ch in self.char_to_idx:
                input_seq.append(self.char_to_idx[ch])
                target_seq.append(self.char_to_idx[ch])
        
        target_seq.append(self.char_to_idx['<EOS>'])
        
        # pad to max_len
        # PAD token = 0, same as what nn.CrossEntropyLoss ignores with ignore_index=0
        pad_token = self.char_to_idx['<PAD>']
        while len(input_seq) < self.max_len:
            input_seq.append(pad_token)
        while len(target_seq) < self.max_len:
            target_seq.append(pad_token)
        
        # truncate if somehow longer (shouldn't happen but defensive coding yo)
        input_seq = input_seq[:self.max_len]
        target_seq = target_seq[:self.max_len]
        
        return torch.tensor(input_seq, dtype=torch.long), torch.tensor(target_seq, dtype=torch.long)


def load_names(filepath):
    """
    Load names from a text file (one name per line).
    
    Strips whitespace, removes empty lines, converts to lowercase.
    
    why lowercase? because 'Raj' and 'raj' should be the same name to the model.
    we capitalize the first letter at generation time.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        names = [line.strip() for line in f if line.strip()]
    return names


def build_vocab(names):
    """
    Build character vocabulary from the name list.
    
    Returns:
    - char_to_idx: dict mapping character -> integer index
    - idx_to_char: dict mapping integer index -> character
    - vocab_size: total number of unique tokens (chars + special tokens)
    
    Special tokens (these are standard in NLP):
    - <PAD> (0): padding for batch alignment
    - <SOS> (1): start of sequence - signals "start generating"  
    - <EOS> (2): end of sequence - signals "stop generating"
    
    ALTERNATIVE: could add <UNK> for unknown chars but our vocab is closed
    (we know all possible chars upfront), so not needed.
    """
    # collect all unique characters from all names
    chars = set()
    for name in names:
        for ch in name.lower():
            chars.add(ch)
    
    # sort for reproducibility (sets are unordered)
    chars = sorted(chars)
    
    # build mappings with special tokens first
    char_to_idx = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2}
    idx_to_char = {0: '<PAD>', 1: '<SOS>', 2: '<EOS>'}
    
    for i, ch in enumerate(chars, start=3):
        char_to_idx[ch] = i
        idx_to_char[i] = ch
    
    vocab_size = len(char_to_idx)
    
    return char_to_idx, idx_to_char, vocab_size


def create_dataloader(names, char_to_idx, batch_size=64, shuffle=True, max_len=None):
    """
    Wrap everything into a PyTorch DataLoader for batched training.
    
    DataLoader handles: batching, shuffling, multiprocessing
    
    batch_size=64 is a reasonable default for 1000 names
    ALTERNATIVE: could use batch_size=32 for smoother gradients,
    or batch_size=128 for faster training. 64 is the goldilocks zone.
    
    Ref: Smith et al. (2018) "Don't Decay the Learning Rate, Increase the Batch Size"
    https://arxiv.org/abs/1711.00489
    """
    dataset = NameDataset(names, char_to_idx, max_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, 
                           drop_last=False, num_workers=0)
    return dataloader
