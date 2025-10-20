# Transformers

Implementation of Transformer architecture from scratch using numpy, based on the paper ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762).

Author: Meenatchi Sundari

## 📋 Overview

The Transformer is a deep learning architecture that relies entirely on attention mechanisms, eliminating the need for recurrence and convolutions. This repository provides educational implementations of self-attention, multi-head attention, and the complete encoder-decoder Transformer model.

## 📁 Repository Structure

```
.
├── Self_attention_mechanism.ipynb    # Self-attention from scratch
├── Multi_Head_Attention.ipynb        # Multi-head attention mechanism
├── Transformer.ipynb                 # Complete Transformer using numpy
├── Transformers_notes.pdf            # Detailed notes and theory
├── LICENSE                           # MIT License
└── README.md                         # This file
```

## 📦 What's Inside

### Self-Attention Mechanism
- Scaled dot-product attention implementation
- Query, Key, Value projection matrices
- Attention weight calculation and visualization
- Softmax normalization and scaling

### Multi-Head Attention
- Parallel attention heads for different representation subspaces
- Independent Query, Key, Value projections per head
- Attention concatenation and output projection
- Attention pattern diversity analysis

### Complete Transformer
- Full encoder-decoder architecture
- Positional encoding using sine and cosine functions
- Multi-head self-attention and cross-attention layers
- Position-wise feed-forward networks
- Layer normalization and residual connections
- Causal masking for autoregressive decoding
- Padding masks for variable-length sequences
- Training loop with optimizer and loss function

## 🧮 Key Concepts

**Self-Attention Formula:**
```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

Where:
- **Q** (Query): What we're looking for
- **K** (Key): What each position offers
- **V** (Value): The actual information
- **d_k**: Dimension of key vectors (for scaling)

**Multi-Head Attention:**
```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_O
where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

Benefits:
- Learn different types of relationships simultaneously
- Attend to information from different representation subspaces
- Capture both local and global dependencies

## 🏗️ Transformer Architecture
<div align="center">
<img width="496" height="327" alt="image" src="https://github.com/user-attachments/assets/6323bf2e-4182-4499-8a28-545aaa43aed1" />
</div>

### Architecture Components

**Encoder:**
- Input Embedding + Positional Encoding
- Multi-Head Self-Attention
- Add & Normalize (Residual Connection)
- Position-wise Feed-Forward Network
- Add & Normalize (Residual Connection)
- Repeated N times (typically 6 layers)

**Decoder:**
- Output Embedding + Positional Encoding
- Masked Multi-Head Self-Attention (prevents looking ahead)
- Add & Normalize
- Multi-Head Cross-Attention (attends to encoder output)
- Add & Normalize
- Position-wise Feed-Forward Network
- Add & Normalize
- Repeated N times (typically 6 layers)

**Key Components:**
- **Positional Encoding**: Injects sequence order information
- **Multi-Head Attention**: Learns multiple attention patterns
- **Feed-Forward Networks**: Applies non-linear transformations
- **Layer Normalization**: Stabilizes training
- **Residual Connections**: Enables gradient flow in deep networks
- **Masking**: Prevents attention to future tokens (decoder) and padding

## 🎓 Credits & Acknowledgments

This implementation was learned from and inspired by:

- **Attention Is All You Need** (Vaswani et al., 2017) - The original Transformer paper
- **Andrej Karpathy** - YouTube tutorials and educational content on transformers and deep learning
- **3Blue1Brown** - Excellent visual explanations of neural networks and attention mechanisms
- **GeeksforGeeks** - Comprehensive tutorials and implementation guides on transformers

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

⭐ **Star this repository if you found it helpful!**
