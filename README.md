# Self-Pruning Neural Network (CIFAR-10)

## Overview

This project implements a neural network that learns to prune its own weights during training using learnable gate parameters and L1 regularization.

## Key Idea

Each weight is multiplied by a learnable gate:

* Gate → 1 → active
* Gate → 0 → pruned

## Results

| Lambda | Accuracy | Sparsity |
| ------ | -------- | -------- |
| 1e-5   | 55.36%   | 23.86%   |
| 1e-4   | 56.40%   | 62.64%   |
| 1e-3   | 51.95%   | 96.37%   |

## Insights

* Increasing λ increases sparsity
* High sparsity can reduce accuracy
* λ = 1e-4 provides best trade-off

## Tech Stack

* PyTorch
* CIFAR-10
* Matplotlib

## How to Run

```bash
pip install -r requirements.txt
python self_pruning_nn.py
```
