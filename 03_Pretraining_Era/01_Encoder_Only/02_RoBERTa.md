[< Go to Parent](README.md)

# RoBERTa (Robustly Optimized BERT)

## 1. Detailed Description

### Definition

**RoBERTa** is a replication study of BERT by Facebook AI (Meta). It posits that BERT was "undertrained" and demonstrates that simple training recipe optimizations can significantly improve performance without architectural changes.

### Key Changes (vs BERT)

1.  **Dynamic Masking**: Masking patterns are generated on-the-fly every time a sequence is fed to the model (vs BERT's static masking).
2.  **No NSP**: Removed the Next Sentence Prediction task, finding it slightly hurts performance.
3.  **More Data & Compute**: Trained on 160GB of text (vs BERT's 16GB) with much larger batch sizes (8k).

---

## 2. Operating Principle: Dynamic Masking

### Static Masking (BERT)

- Masking is performed **once** during data preprocessing.
- If training for 40 epochs, the model sees the _exact same_ mask pattern for the same sentence 40 times.

### Dynamic Masking (RoBERTa)

- Masking is performed **dynamically** when the data loader yields a batch.
- The model sees a **different** mask pattern for the same sentence in every epoch.
- **Benefit**: Acts as a form of Data Augmentation, allowing the model to learn more robust representations.

---

## 3. Optimization Recipe

| Feature            | BERT                      | RoBERTa                    |
| :----------------- | :------------------------ | :------------------------- |
| **Masking**        | Static (Once)             | **Dynamic (Every Step)**   |
| **NSP Task**       | Yes                       | **No**                     |
| **Batch Size**     | 256                       | **8,000**                  |
| **Vocabulary**     | Character-level BPE (30k) | **Byte-level BPE (50k)**   |
| **Training Steps** | 1M                        | 500k (with larger batches) |

### Visual Diagram

```mermaid
graph TD
    subgraph "BERT (Static)"
    Data[Raw Text] --> Preprocess[Masking Script]
    Preprocess --> MaskedData[Fixed Masked Data]
    MaskedData --> Epoch1[Epoch 1]
    MaskedData --> Epoch2[Epoch 2]
    end

    subgraph "RoBERTa (Dynamic)"
    Data2[Raw Text] --> Loader[Data Loader]
    Loader -- "Epoch 1" --> Mask1[Random Mask A]
    Loader -- "Epoch 2" --> Mask2[Random Mask B]
    Mask1 --> Train1[Training Step]
    Mask2 --> Train2[Training Step]
    end
```
