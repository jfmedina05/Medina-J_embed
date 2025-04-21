# Medina-J_embed
### Project Checkpoint – April 21, 2025  
### Optimized Embedded Model Report  

**Lab Partners:** Jaiden Medina and Ramiro Toledo  
**Raspberry Pi ID Number:** 975800

---

## Model Development Summary

The initial Neural Network (NN) model provided had an accuracy of approximately **0.80**. Jaiden Medina and Ramiro Toledo optimized this model using the following techniques:

### Optimizations Performed
- Applied **Standard Scaler** to reduce noise in the data.
- Implemented a **sliding window** approach with a window size of **20** (same as base model).
- Increased the **training set size** from 60% (6,698 samples) to 80% (8,899 samples).
- **Architectural improvements:**
  - Increased **Conv1D layers** from 1 → 2.
  - Increased **MaxPooling1D layers** from 1 → 2 for deeper feature extraction.
  - Increased **Dropout Rate** from 0.2 → 0.3.
  - Increased training epochs from **15 → 50**.
  - Maintained the same **optimizer** (Adam) and **batch size** (32).
- Introduced **K-Fold Cross-Validation** to reduce overfitting by testing across multiple data splits.

---

## Model Performance

| Metric                       | Initial Model |  Optimized Model | Non-Optmized Model |
|------------------------------|---------------|------------------|--------------------|
| **Accuracy**                 | ~0.80         | 1.00             | 0.98-0.99          |
| **Model Size**               | 164 KB        | 284 KB           | 284 KB             |
| **TFLite Size**              | 40 KB         | 80 KB            | 284 KB             |
| **Inference Time (TFLite)**  | 0.1 s         | 0.01 s           | ~0.1s              |

---

## Additional Comments

- Two TFLite models were generated: **non-optimized (noOpt)** and **optimized**.
- The **non-optimized TFLite** model was more accurate—especially at distinguishing sitting vs. standing—but had a slower inference time.
- The **optimized TFLite** model was faster and smaller, with improved responsiveness for walking vs. falling scenarios.
- The optimized model exhibited overfitting, which was addressed using **K-Folds** and dropout adjustments.
- Despite having the same base architecture, optimizations during the TFLite conversion process led to different inference characteristics.
- Three test were conducted in making this ML Model. The numbers taken for the optimized model are from Test 3

---

## Checklist Summary
- [x] Pi ID#: 975800
- [x] Summary of Optimizations
- [x] Model Accuracy
- [x] Inference Time
