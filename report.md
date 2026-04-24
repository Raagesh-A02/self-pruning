# Self-Pruning Neural Network

## Overview

This project implements a self-pruning neural network where each weight is associated with a learnable gate parameter. These gates dynamically control whether a connection is active or pruned during training, enabling the network to optimize both accuracy and efficiency simultaneously.

---

## Methodology

### Prunable Linear Layer

A custom 'PrunableLinear' layer was implemented where each weight has a corresponding learnable parameter called 'gate_scores'. These are passed through a sigmoid function to obtain gate values between 0 and 1.

The effective weights used in the forward pass are:


pruned_weights = weight * sigmoid(gate_scores)


This allows the network to softly control the importance of each connection.

---

### Sparsity Regularization

To encourage pruning, an L1 penalty was applied on all gate values:


Total Loss = Classification Loss + λ × Sparsity Loss


Where:

* Sparsity Loss = sum of all gate values
* λ controls the trade-off between accuracy and sparsity

The L1 penalty pushes many gate values towards zero, effectively pruning those weights.

---

## Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
| ------ | ----------------- | ------------------ |
| 1e-5   | 55.36             | 23.86              |
| 1e-4   | 56.40             | 62.64              |
| 1e-3   | 51.95             | 96.37              |

---

## Analysis

The results demonstrate a clear trade-off between model accuracy and sparsity:

* **Low λ (1e-5):**
  Minimal pruning occurs, resulting in lower sparsity but stable accuracy.

* **Medium λ (1e-4):**
  Achieves the best balance, with significant pruning (62.64%) while maintaining strong accuracy.

* **High λ (1e-3):**
  Leads to aggressive pruning (96.37%), removing most connections and reducing model performance.

This confirms that increasing λ strengthens sparsity but can negatively impact predictive performance.

---

## Gate Distribution

The distribution of gate values shows a strong concentration near zero for higher λ values, indicating successful pruning of unimportant connections. A smaller number of gates remain active, representing the most critical weights.

---

## Conclusion

This experiment demonstrates that self-pruning neural networks can effectively learn sparse representations during training. By tuning λ, it is possible to control the balance between model efficiency and accuracy, making this approach suitable for deployment in resource-constrained environments.
