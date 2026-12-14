# Credit Card Default Prediction: Logistic Regression vs MLP from Scratch

> Both models are written from scratch in NumPy (forward pass, binary cross-entropy, backpropagation, gradient descent) to compare a linear baseline with a non-linear neural network on an imbalanced credit dataset. No deep-learning framework is used.

---

## Setup

| Item | Value |
|---|---|
| Data | Default of Credit Card Clients (UCI), 30,000 clients, 23 features after dropping `ID` |
| Target | Default next month: 22.1% positive (imbalanced) |
| Split | Stratified 80/20 (24,000 train / 6,000 test), `random_state=42`, StandardScaler fit on train only |
| Cleaning | Undocumented codes mapped to "other": `EDUCATION` 0/5/6 → 4, `MARRIAGE` 0 → 3 |
| Primary metric | Macro F1 (accuracy is misleading at 22% positives) |

| Model | Architecture | Training |
|---|---|---|
| Logistic Regression (baseline) | 23 → 1, sigmoid | Full-batch GD, lr 0.1, 1,000 iterations |
| MLP | 23 → 64 → 32 → 1, ReLU hidden, sigmoid output | Full-batch GD, lr 0.01, 1,000 epochs |

Only `train_test_split`, `StandardScaler` and the metric functions come from scikit-learn.

---

## Results (test set, 6,000 clients, threshold 0.5)

| Metric | Logistic Regression | MLP |
|---|---:|---:|
| Accuracy | 0.8078 | 0.8072 |
| Macro precision | 0.7524 | 0.7366 |
| Macro recall | 0.6050 | 0.6177 |
| **Macro F1** | 0.6220 | **0.6375** |
| ROC-AUC | **0.7069** | 0.7050 |
| Recall on defaulters | 0.24 | 0.28 |
| Training time | 6.2 s | 88.6 s |

**Honest reading of the numbers**

- The MLP improves macro F1 by about 0.016, almost entirely from catching more defaulters (recall 0.24 → 0.28).
- ROC-AUC is essentially tied (0.707 vs 0.705), so the MLP does **not** rank clients better; it shifts where errors fall at the 0.5 threshold.
- The MLP's loss was still falling at epoch 1,000, so it is under-trained relative to its capacity; mini-batches, Adam or more epochs would be the next step.
- Both models miss most defaulters at a 0.5 cut-off. For a real decision, the threshold should be tuned on validation data against the cost of a missed default vs a false alarm.

**Exploratory data analysis**
<img width="1589" height="413" alt="EDA" src="https://github.com/user-attachments/assets/6e4bc04d-8db8-44ee-8f35-15d86bf5a71f" />

**Baseline vs MLP**
<img width="1189" height="590" alt="Model performance" src="https://github.com/user-attachments/assets/aec8e8f1-7d69-4218-99ab-536e9363100c" />

**Confusion matrices: Logistic Regression vs MLP**
<img width="1174" height="490" alt="Confusion matrices" src="https://github.com/user-attachments/assets/1b58c390-9034-4e4a-9f33-ac9896b63157" />

---

## Run it

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xlrd
jupyter notebook Credit_Default_Neural_Net_From_Scratch.ipynb
```

The notebook downloads the dataset directly from the UCI repository.

---

## Author

**Bhrugu Vyas**
Senior Quant Analytics Associate (AVP), Fraud Analytics — JPMorgan Chase | M.Tech AI/ML — BITS Pilani

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/bhruguvyas/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/bhruguvyas)
