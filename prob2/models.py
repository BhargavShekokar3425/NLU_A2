"""
models.py - All three RNN-based character-level name generation models
=====================================================================

Built from scratch using PyTorch. No fancy high-level libs, just raw tensors & modules.

REFERENCES USED IN THIS FILE:
  [1] Elman, J. (1990). "Finding structure in time." Cognitive Science, 14(2), 179-211.
      - The OG RNN paper. Our VanillaRNN is basically this.
      - https://onlinelibrary.wiley.com/doi/abs/10.1207/s15516709cog1402_1

  [2] Hochreiter, S. & Schmidhuber, J. (1997). "Long Short-Term Memory." Neural Computation.
      - The classic LSTM paper. Our BLSTM is built on this.
      - https://www.bioinf.jku.at/publications/older/2604.pdf
      
  [3] Schuster, M. & Paliwal, K. (1997). "Bidirectional recurrent neural networks."
      IEEE Transactions on Signal Processing, 45(11), 2673-2681.
      - Why we read sequences both ways - bidirectional idea.
      - https://ieeexplore.ieee.org/document/650093

  [4] Bahdanau, D., Cho, K. & Bengio, Y. (2015). "Neural Machine Translation by 
      Jointly Learning to Align and Translate." ICLR 2015.
      - The attention mechanism we use in Model 3.
      - https://arxiv.org/abs/1409.0473

  [5] Karpathy, A. (2015). "The Unreasonable Effectiveness of Recurrent Neural Networks."
      - Great blog explaining char-level RNNs. Basically our inspiration.
      - https://karpathy.github.io/2015/05/21/rnn-effectiveness/

  [6] PyTorch Documentation: https://pytorch.org/docs/stable/nn.html
      - For understanding nn.Module, Parameter, etc.

  [7] Goodfellow, I., Bengio, Y. & Courville, A. (2016). "Deep Learning." MIT Press.
      - Chapter 10: Sequence Modeling. Good theoretical background.
      - https://www.deeplearningbook.org/contents/rnn.html

HOW WE'RE DOING THIS :
  - We take names, convert them to sequences of character indices
  - Feed them character-by-character into the network
  - The network learns to predict the next character
  - At generation time, we sample from the predicted distribution
  - That's literally it. No magic, just pattern matching on steroids.

ALTERNATIVES WE COULD HAVE USED (but didn't):
  - GRU instead of LSTM: Fewer parameters, sometimes works just as well.
    (Cho et al., 2014: https://arxiv.org/abs/1406.1078)
  - Transformer: Way overkill for this task, plus we'd need positional encodings
    and multi-head attention. Not worth it for short names.
  - Markov Chains: Simple, fast, but can't capture long-range dependencies.
    Would probably work OK for short names tho ngl.
  - Character n-gram models: Even simpler. Just frequency counting basically.
"""

import torch
import torch.nn as nn
import math


# ============================================================================
# MODEL 1: VANILLA RNN
# ============================================================================
# 
# The simplest recurrent architecture. Just a hidden state that gets updated
# at each timestep. Think of it like this:
#
# h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + bias)
# y_t = W_ho * h_t + bias
#
# That's the whole thing. Seriously. The "memory" is just h_t getting passed
# along. Problem is, gradients can vanish/explode over long sequences (see
# Bengio et al., 1994: "Learning long-term dependencies with gradient descent 
# is difficult" - https://ieeexplore.ieee.org/document/279181)
#
# But for short names (5-15 chars), it actually works surprisingly well!
#
# ALTERNATIVE: Could use ReLU instead of tanh activation. Le et al. (2015)
# showed this can help with vanishing gradients. But tanh is the classic choice
# and constrains outputs to [-1, 1] which is nice for stability.
# (https://arxiv.org/abs/1504.00941)
# ============================================================================

class VanillaRNN(nn.Module):
    """
    hand-rolled vanilla RNN for character generation.
    
    the architecture is dead simple:
    - embedding layer: maps char indices -> dense vectors
    - rnn cell: the actual recurrent bit (h_t = tanh(W*x + U*h + b))
    - output layer: maps hidden state -> character probabilities
    
    we could've used nn.RNN but where's the fun in that? plus, implementing
    from scratch lets us really understand what's happening under the hood.
    
    Ref: Elman (1990), Karpathy's char-rnn blog post [5]
    """
    
    def __init__(self, vocab_size, embed_size=32, hidden_size=128, num_layers=1, dropout=0.1):
        super(VanillaRNN, self).__init__()
        
        # --- store config so we can inspect later ---
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers  
        # technically we only use 1 layer here but keeping the param for consistency
        # ALTERNATIVE: stack multiple layers where output of layer N feeds into layer N+1
        # this would give us a "deep" RNN (Pascanu et al., 2014)
        
        # --- layers ---
        # embedding: because one-hot vectors are wasteful af
        # (learned embeddings capture similarity between characters)
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        # the actual RNN weights - implementing the cell manually
        # h_t = tanh(W_ih @ x_t + b_ih + W_hh @ h_{t-1} + b_hh)
        # could also use nn.Linear here but this is more explicit
        self.W_ih = nn.Linear(embed_size, hidden_size)   # input -> hidden
        self.W_hh = nn.Linear(hidden_size, hidden_size)  # hidden -> hidden
        
        # dropout for regularization - prevents overfitting on our small dataset
        # (Srivastava et al., 2014: https://jmlr.org/papers/v15/srivastava14a.html)
        self.dropout = nn.Dropout(dropout)
        
        # output projection: hidden state -> logits over vocabulary
        self.fc_out = nn.Linear(hidden_size, vocab_size)
        
        # weight initialization - Xavier/Glorot uniform
        # (Glorot & Bengio, 2010: http://proceedings.mlr.press/v9/glorot10a.html)
        # ALTERNATIVE: Kaiming/He init for ReLU activations, orthogonal init for RNNs
        self._init_weights()
    
    def _init_weights(self):
        """Xavier init because it works well with tanh activation."""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(self, x, hidden=None):
        """
        Forward pass - process one sequence.
        
        x: (batch, seq_len) - character indices
        hidden: (batch, hidden_size) - previous hidden state, None for fresh start
        
        returns: logits (batch, seq_len, vocab_size), hidden state
        """
        batch_size, seq_len = x.size()
        
        # init hidden state to zeros if not provided
        if hidden is None:
            hidden = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        # embed the input characters
        embedded = self.embedding(x)  # (batch, seq_len, embed_size)
        embedded = self.dropout(embedded)
        
        # process each timestep - this is the core RNN loop
        # NOTE: yes, this is sequential and can't be parallelized. that's the 
        # fundamental limitation of RNNs compared to Transformers.
        # but for short sequences (names), it's totally fine.
        outputs = []
        for t in range(seq_len):
            x_t = embedded[:, t, :]  # (batch, embed_size)
            
            # the magic formula: h_t = tanh(W_ih*x_t + W_hh*h_{t-1})
            # tanh squashes to [-1, 1], acts as a "soft gate"
            hidden = torch.tanh(self.W_ih(x_t) + self.W_hh(hidden))
            
            outputs.append(hidden)
        
        # stack outputs along time dimension
        output = torch.stack(outputs, dim=1)  # (batch, seq_len, hidden_size)
        output = self.dropout(output)
        
        # project to vocabulary size for predictions
        logits = self.fc_out(output)  # (batch, seq_len, vocab_size)
        
        return logits, hidden
    
    def generate(self, start_char_idx, idx_to_char, char_to_idx, max_len=20, temperature=0.8):
        """
        Generate a name character by character.
        
        temperature controls randomness:
          - low (0.1): very conservative, picks most likely chars
          - high (1.5): more random, more creative but also more garbage
          - 0.8 is a nice sweet spot for names
        
        Ref: Hinton (2015) on temperature in softmax - "distillation" paper
        https://arxiv.org/abs/1503.02531
        """
        self.eval()
        with torch.no_grad():
            device = next(self.parameters()).device
            current = torch.tensor([[start_char_idx]], device=device)
            hidden = None
            result = [idx_to_char[start_char_idx]]
            
            for _ in range(max_len):
                logits, hidden = self.forward(current, hidden)
                logits = logits[:, -1, :] / temperature  # scale by temperature
                
                # sample from the distribution (not greedy - we want variety!)
                # ALTERNATIVE: beam search for more "optimal" names
                # but sampling gives us diversity which is what we want
                probs = torch.softmax(logits, dim=-1)
                next_idx = torch.multinomial(probs, 1)
                
                char = idx_to_char[next_idx.item()]
                if char == '<EOS>':  # stop token
                    break
                result.append(char)
                current = next_idx
            
            return ''.join(result)


# ============================================================================
# MODEL 2: BIDIRECTIONAL LSTM (BLSTM)
# ============================================================================
#
# ok so LSTMs are a big upgrade from vanilla RNNs. the key insight (from
# Hochreiter & Schmidhuber, 1997) is adding GATES that control information flow:
#
# forget gate:  f_t = sigmoid(W_f @ [h_{t-1}, x_t] + b_f)
# input gate:   i_t = sigmoid(W_i @ [h_{t-1}, x_t] + b_i)  
# cell update:  c̃_t = tanh(W_c @ [h_{t-1}, x_t] + b_c)
# cell state:   c_t = f_t * c_{t-1} + i_t * c̃_t
# output gate:  o_t = sigmoid(W_o @ [h_{t-1}, x_t] + b_o)
# hidden state: h_t = o_t * tanh(c_t)
#
# the forget gate lets the network "decide" what to remember and what to 
# throw away. this is why LSTMs can handle longer sequences without the
# vanishing gradient problem.
#
# BIDIRECTIONAL means we run TWO LSTMs: one forward, one backward.
# for names, this helps because:
# - "esh" at the end affects how we read "Ram" at the start (Ramesh)
# - suffixes like "-kumar", "-priya" are super common pattern endings
# - the backward pass can capture these suffix patterns
#
# ALTERNATIVE: GRU (Gated Recurrent Unit) - Cho et al., 2014
# merges forget & input gates into a single "update gate"
# fewer params, often similar performance. but LSTM is the classic.
# ============================================================================

class BidirectionalLSTM(nn.Module):
    """
    Bidirectional LSTM for char-level name generation.
    
    Wait, you might ask: "how do you GENERATE with a bidirectional model?"
    good question! for generation, we only use the forward direction.
    the backward direction helps during TRAINING by giving richer representations.
    at generation time, it's forward-only (since we don't know the future, duh).
    
    Think of it like this: training is like studying with answer key visible,
    generation is the actual exam where you only see what came before.
    
    Ref: Schuster & Paliwal (1997) [3], Graves (2012) "Supervised Sequence 
    Labelling with Recurrent Neural Networks"
    https://www.cs.toronto.edu/~graves/preprint.pdf
    """
    
    def __init__(self, vocab_size, embed_size=32, hidden_size=128, num_layers=1, dropout=0.1):
        super(BidirectionalLSTM, self).__init__()
        
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        # --- FORWARD LSTM CELL (manual implementation) ---
        # each gate has its own weight matrices for input and hidden
        # 4 gates x 2 matrices each = 8 weight matrices total for forward
        
        # this is kinda verbose but it's clear what's happening
        # ALTERNATIVE: could use a single big matrix and split it (more efficient)
        # like: W_all = nn.Linear(embed_size + hidden_size, 4 * hidden_size)
        # then split into i, f, g, o. PyTorch's nn.LSTMCell does this internally.
        
        # Forward direction gates
        self.fwd_ii = nn.Linear(embed_size, hidden_size)   # input gate - input part
        self.fwd_hi = nn.Linear(hidden_size, hidden_size)  # input gate - hidden part
        self.fwd_if = nn.Linear(embed_size, hidden_size)   # forget gate - input part
        self.fwd_hf = nn.Linear(hidden_size, hidden_size)  # forget gate - hidden part
        self.fwd_ig = nn.Linear(embed_size, hidden_size)   # cell gate - input part
        self.fwd_hg = nn.Linear(hidden_size, hidden_size)  # cell gate - hidden part
        self.fwd_io = nn.Linear(embed_size, hidden_size)   # output gate - input part
        self.fwd_ho = nn.Linear(hidden_size, hidden_size)  # output gate - hidden part
        
        # Backward direction gates (same structure, different weights)
        self.bwd_ii = nn.Linear(embed_size, hidden_size)
        self.bwd_hi = nn.Linear(hidden_size, hidden_size)
        self.bwd_if = nn.Linear(embed_size, hidden_size)
        self.bwd_hf = nn.Linear(hidden_size, hidden_size)
        self.bwd_ig = nn.Linear(embed_size, hidden_size)
        self.bwd_hg = nn.Linear(hidden_size, hidden_size)
        self.bwd_io = nn.Linear(embed_size, hidden_size)
        self.bwd_ho = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        
        # output layer: 2*hidden_size because we concatenate forward & backward
        # during training. at generation time, we only use hidden_size.
        self.fc_out_train = nn.Linear(hidden_size * 2, vocab_size)  # for training
        self.fc_out_gen = nn.Linear(hidden_size, vocab_size)        # for generation
        
        self._init_weights()
    
    def _init_weights(self):
        """Xavier init + forget gate bias = 1 (Jozefowicz et al., 2015 trick)
        
        setting forget gate bias to 1 means the network starts by remembering
        everything. it can learn to forget later. this simple trick helps A LOT.
        Ref: https://proceedings.mlr.press/v37/jozefowicz15.pdf
        """
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        # forget gate bias trick
        nn.init.ones_(self.fwd_if.bias)
        nn.init.ones_(self.fwd_hf.bias)
        nn.init.ones_(self.bwd_if.bias)
        nn.init.ones_(self.bwd_hf.bias)
    
    def _lstm_cell(self, x_t, h_prev, c_prev, direction='fwd'):
        """
        One step of an LSTM cell. This is the heart of the model.
        
        The gates control information flow like valves in a pipe:
        - forget gate: "should I keep the old memory?"
        - input gate: "should I write new info?"
        - output gate: "what should I actually output?"
        
        x_t: (batch, embed_size)
        h_prev: (batch, hidden_size)  
        c_prev: (batch, hidden_size) - the cell state, this is the "memory highway"
        """
        if direction == 'fwd':
            i = torch.sigmoid(self.fwd_ii(x_t) + self.fwd_hi(h_prev))  # input gate
            f = torch.sigmoid(self.fwd_if(x_t) + self.fwd_hf(h_prev))  # forget gate
            g = torch.tanh(self.fwd_ig(x_t) + self.fwd_hg(h_prev))     # candidate cell
            o = torch.sigmoid(self.fwd_io(x_t) + self.fwd_ho(h_prev))  # output gate
        else:  # backward
            i = torch.sigmoid(self.bwd_ii(x_t) + self.bwd_hi(h_prev))
            f = torch.sigmoid(self.bwd_if(x_t) + self.bwd_hf(h_prev))
            g = torch.tanh(self.bwd_ig(x_t) + self.bwd_hg(h_prev))
            o = torch.sigmoid(self.bwd_io(x_t) + self.bwd_ho(h_prev))
        
        # update cell state: forget old stuff + add new stuff
        c_t = f * c_prev + i * g
        # hidden state: filtered version of cell state
        h_t = o * torch.tanh(c_t)
        
        return h_t, c_t
    
    def forward(self, x, hidden=None):
        """
        Forward pass with bidirectional processing.
        
        During training: run both directions, concatenate outputs
        The backward pass CAN see the future, which helps learn better representations.
        """
        batch_size, seq_len = x.size()
        device = x.device
        
        embedded = self.embedding(x)
        embedded = self.dropout(embedded)
        
        # init states
        h_fwd = torch.zeros(batch_size, self.hidden_size, device=device)
        c_fwd = torch.zeros(batch_size, self.hidden_size, device=device)
        h_bwd = torch.zeros(batch_size, self.hidden_size, device=device)
        c_bwd = torch.zeros(batch_size, self.hidden_size, device=device)
        
        # forward pass: left to right (normal reading order)
        fwd_outputs = []
        for t in range(seq_len):
            h_fwd, c_fwd = self._lstm_cell(embedded[:, t, :], h_fwd, c_fwd, 'fwd')
            fwd_outputs.append(h_fwd)
        
        # backward pass: right to left (reading backwards, like palindrome practice lol)
        bwd_outputs = []
        for t in range(seq_len - 1, -1, -1):
            h_bwd, c_bwd = self._lstm_cell(embedded[:, t, :], h_bwd, c_bwd, 'bwd')
            bwd_outputs.insert(0, h_bwd)  # insert at front to maintain order
        
        # concatenate forward and backward
        fwd_out = torch.stack(fwd_outputs, dim=1)  # (batch, seq_len, hidden)
        bwd_out = torch.stack(bwd_outputs, dim=1)  # (batch, seq_len, hidden)
        combined = torch.cat([fwd_out, bwd_out], dim=2)  # (batch, seq_len, 2*hidden)
        combined = self.dropout(combined)
        
        logits = self.fc_out_train(combined)  # (batch, seq_len, vocab_size)
        
        return logits, (h_fwd, c_fwd)
    
    def generate(self, start_char_idx, idx_to_char, char_to_idx, max_len=20, temperature=0.8):
        """
        Generation mode - forward direction only.
        
        Can't use backward direction here because... we don't know the future.
        If we did, we wouldn't need a generative model lmao.
        
        The forward LSTM should have learned enough during training (with the help
        of backward context) to generate decent names on its own.
        """
        self.eval()
        with torch.no_grad():
            device = next(self.parameters()).device
            current = torch.tensor([[start_char_idx]], device=device)
            h = torch.zeros(1, self.hidden_size, device=device)
            c = torch.zeros(1, self.hidden_size, device=device)
            result = [idx_to_char[start_char_idx]]
            
            for _ in range(max_len):
                emb = self.embedding(current).squeeze(1)
                h, c = self._lstm_cell(emb, h, c, 'fwd')
                
                # use the generation-specific output layer
                logits = self.fc_out_gen(h) / temperature
                probs = torch.softmax(logits, dim=-1)
                next_idx = torch.multinomial(probs, 1)
                
                char = idx_to_char[next_idx.item()]
                if char == '<EOS>':
                    break
                result.append(char)
                current = next_idx
            
            return ''.join(result)


# ============================================================================
# MODEL 3: RNN WITH BASIC ATTENTION
# ============================================================================
#
# Attention is the "look back at previous hidden states" mechanism from
# Bahdanau et al. (2015) [4]. Instead of compressing the ENTIRE sequence
# into one fixed-size hidden vector (which is asking a lot tbh), attention
# lets the model "focus" on relevant parts of the input at each step.
#
# Here's the deal:
# 1. At each timestep t, we have hidden state h_t
# 2. We compute "attention scores" between h_t and ALL previous hidden states
# 3. These scores become weights (after softmax)
# 4. We take a weighted sum of previous states = "context vector"
# 5. Combine context + h_t to make the prediction
#
# For name generation, this means:
# - When generating the 5th character, the model can "look back" at chars 1-4
# - It might focus more on recent chars (for local patterns like "sh" -> likely "r" or "a")
# - Or on the first char (to maintain name style consistency)
#
# ALTERNATIVE attention styles:
# - Luong attention (Luong et al., 2015): simpler, uses dot product
# https://arxiv.org/abs/1508.04025
# - Self-attention (Vaswani et al., 2017): attention in transformers
# https://arxiv.org/abs/1706.03762
# We're using additive attention (Bahdanau style) because it's the most
# intuitive for teaching purposes.
# ============================================================================

class RNNWithAttention(nn.Module):
    """
    RNN + Additive Attention for character generation.
    
    The base RNN is an LSTM (because vanilla RNN + attention would be kinda
    weird - if your base model can't remember stuff, what's the point of
    attending to things it already forgot? lol)
    
    Architecture breakdown:
    1. LSTM processes the sequence
    2. At each step, attention module looks at all previous LSTM outputs
    3. Creates a context vector (weighted combo of past outputs)
    4. Concatenates context + current hidden state
    5. Projects to vocabulary for next-char prediction
    
    Ref: Bahdanau et al. (2015) [4], Luong et al. (2015)
    """
    
    def __init__(self, vocab_size, embed_size=32, hidden_size=128, num_layers=1, dropout=0.1):
        super(RNNWithAttention, self).__init__()
        
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        # LSTM cell (reusing the manual implementation approach)
        # could also use the same separate-gate style as BLSTM above
        # but let's use nn.Linear for the combined input for variety
        # ALTERNATIVE: use GRUCell here for fewer params
        self.lstm_ii = nn.Linear(embed_size, hidden_size)
        self.lstm_hi = nn.Linear(hidden_size, hidden_size)
        self.lstm_if = nn.Linear(embed_size, hidden_size)
        self.lstm_hf = nn.Linear(hidden_size, hidden_size)
        self.lstm_ig = nn.Linear(embed_size, hidden_size)
        self.lstm_hg = nn.Linear(hidden_size, hidden_size)
        self.lstm_io = nn.Linear(embed_size, hidden_size)
        self.lstm_ho = nn.Linear(hidden_size, hidden_size)
        
        # --- ATTENTION LAYERS ---
        # Bahdanau/additive attention:
        # score(h_t, h_s) = v^T * tanh(W_1 * h_t + W_2 * h_s)
        # where h_t is current hidden state, h_s are past hidden states
        #
        # W_1, W_2 project to an "attention space", v maps to a scalar score
        # it's called "additive" because we ADD the projections (vs dot product)
        self.attn_W1 = nn.Linear(hidden_size, hidden_size)  # for current state
        self.attn_W2 = nn.Linear(hidden_size, hidden_size)  # for past states
        self.attn_v = nn.Linear(hidden_size, 1)              # score projection
        
        # combine attention context + hidden state -> prediction
        self.combine = nn.Linear(hidden_size * 2, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_size, vocab_size)
        
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        nn.init.ones_(self.lstm_if.bias)
        nn.init.ones_(self.lstm_hf.bias)
    
    def _lstm_step(self, x_t, h_prev, c_prev):
        """single LSTM step - same mechanics as BLSTM but without direction param"""
        i = torch.sigmoid(self.lstm_ii(x_t) + self.lstm_hi(h_prev))
        f = torch.sigmoid(self.lstm_if(x_t) + self.lstm_hf(h_prev))
        g = torch.tanh(self.lstm_ig(x_t) + self.lstm_hg(h_prev))
        o = torch.sigmoid(self.lstm_io(x_t) + self.lstm_ho(h_prev))
        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)
        return h_t, c_t
    
    def _compute_attention(self, current_hidden, past_hiddens):
        """
        Compute attention weights and context vector.
        
        Basically: "which past hidden states are most relevant to what
        I'm doing right now?"
        
        current_hidden: (batch, hidden_size) - where I am now
        past_hiddens: (batch, num_past, hidden_size) - where I've been
        
        returns: context (batch, hidden_size), weights (batch, num_past)
        """
        batch_size = current_hidden.size(0)
        num_past = past_hiddens.size(1)
        
        if num_past == 0:
            # no past states to attend to - just return zeros
            # this happens at the very first timestep
            return torch.zeros_like(current_hidden), None
        
        # project current state: (batch, hidden_size) -> (batch, 1, hidden_size)
        query = self.attn_W1(current_hidden).unsqueeze(1)
        
        # project past states: (batch, num_past, hidden_size) -> same shape
        keys = self.attn_W2(past_hiddens)
        
        # additive attention score
        # query broadcasts across num_past dimension
        scores = self.attn_v(torch.tanh(query + keys))  # (batch, num_past, 1)
        scores = scores.squeeze(2)  # (batch, num_past)
        
        # softmax to get attention weights (they sum to 1)
        attn_weights = torch.softmax(scores, dim=-1)  # (batch, num_past)
        
        # weighted sum of past hidden states
        # this is the "context" - a summary of what's relevant
        context = torch.bmm(attn_weights.unsqueeze(1), past_hiddens)  # (batch, 1, hidden)
        context = context.squeeze(1)  # (batch, hidden_size)
        
        return context, attn_weights
    
    def forward(self, x, hidden=None):
        """
        Forward pass with attention mechanism.
        
        At each timestep:
        1. Run LSTM step
        2. Attend to all previous LSTM outputs
        3. Combine current state + attention context
        4. Predict next character
        """
        batch_size, seq_len = x.size()
        device = x.device
        
        embedded = self.embedding(x)
        embedded = self.dropout(embedded)
        
        h = torch.zeros(batch_size, self.hidden_size, device=device)
        c = torch.zeros(batch_size, self.hidden_size, device=device)
        
        all_outputs = []
        past_hiddens_list = []
        
        for t in range(seq_len):
            x_t = embedded[:, t, :]
            h, c = self._lstm_step(x_t, h, c)
            
            # compute attention over all past hidden states
            if len(past_hiddens_list) > 0:
                past = torch.stack(past_hiddens_list, dim=1)  # (batch, t, hidden)
                context, _ = self._compute_attention(h, past)
            else:
                context = torch.zeros_like(h)
            
            # combine: concat hidden + context, then project
            combined = torch.cat([h, context], dim=-1)  # (batch, 2*hidden)
            output = torch.tanh(self.combine(combined))  # (batch, hidden)
            
            all_outputs.append(output)
            past_hiddens_list.append(h.detach())  
            # detach to save memory - we don't backprop through attention's past states
            # ALTERNATIVE: don't detach for full gradient flow (more memory, maybe better)
        
        output = torch.stack(all_outputs, dim=1)  # (batch, seq_len, hidden)
        output = self.dropout(output)
        logits = self.fc_out(output)  # (batch, seq_len, vocab_size)
        
        return logits, (h, c)
    
    def generate(self, start_char_idx, idx_to_char, char_to_idx, max_len=20, temperature=0.8):
        """
        Generate a name using RNN + Attention.
        
        During generation, attention is super useful because the model can
        literally "look back" at what characters it already generated.
        This helps maintain consistency (e.g., if it started with "Ra",
        it might attend to "R" when deciding what comes after "a").
        """
        self.eval()
        with torch.no_grad():
            device = next(self.parameters()).device
            current = torch.tensor([[start_char_idx]], device=device)
            h = torch.zeros(1, self.hidden_size, device=device)
            c = torch.zeros(1, self.hidden_size, device=device)
            result = [idx_to_char[start_char_idx]]
            past_hiddens = []
            
            for _ in range(max_len):
                emb = self.embedding(current).squeeze(1)
                h, c = self._lstm_step(emb, h, c)
                
                if len(past_hiddens) > 0:
                    past = torch.stack(past_hiddens, dim=1)
                    context, _ = self._compute_attention(h, past)
                else:
                    context = torch.zeros_like(h)
                
                combined = torch.cat([h, context], dim=-1)
                output = torch.tanh(self.combine(combined))
                
                logits = self.fc_out(output) / temperature
                probs = torch.softmax(logits, dim=-1)
                next_idx = torch.multinomial(probs, 1)
                
                past_hiddens.append(h.clone())
                
                char = idx_to_char[next_idx.item()]
                if char == '<EOS>':
                    break
                result.append(char)
                current = next_idx
            
            return ''.join(result)


# ============================================================================
# UTILITY: Count trainable parameters
# ============================================================================
def count_parameters(model):
    """
    Count trainable params. Useful for comparing model complexity.
    
    Rule of thumb (from practical experience):
    - < 10K params: probably underfitting
    - 10K - 100K params: sweet spot for char-level name generation
    - > 1M params: overkill, will overfit on 1000 names
    """
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total


def get_model_summary(model, model_name):
    """Pretty print model architecture & param count."""
    total_params = count_parameters(model)
    
    summary = f"\n{'='*60}\n"
    summary += f"  {model_name}\n"
    summary += f"{'='*60}\n"
    summary += f"  Total trainable parameters: {total_params:,}\n"
    summary += f"  Vocab size: {model.vocab_size}\n"
    summary += f"  Embedding size: {model.embed_size}\n"
    summary += f"  Hidden size: {model.hidden_size}\n"
    summary += f"{'='*60}\n"
    
    # per-layer breakdown
    for name, param in model.named_parameters():
        if param.requires_grad:
            summary += f"  {name:40s} {str(list(param.shape)):20s} = {param.numel():>8,}\n"
    summary += f"{'='*60}\n"
    
    return summary, total_params
