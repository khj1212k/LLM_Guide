[< Back to Root](../README.md)

# 03. Pre-training Era (The Big Divergence)

After the Transformer, the field split into three main architectures based on how the attention mask is used.

## 1. Encoder-only (Auto-Encoding)

- **Representative**: **BERT** (Bidirectional Encoder Representations from Transformers), RoBERTa.
- **Mechanism**: **Masked Language Modeling (MLM)**. Randomly mask 15% of words and predict them using bidirectional context.
- **Use Case**: NLU (Natural Language Understanding) tasks like Classification, Named Entity Recognition (NER), Sentiment Analysis.
- **Pros**: Deep bidirectional understanding.
- **Cons**: Cannot generate text fluently (not auto-regressive).

## 2. Decoder-only (Auto-Regressive)

- **Representative**: **GPT-1, GPT-2, LLaMA**.
- **Mechanism**: **Causal Language Modeling (CLM)**. Predict the next word based _only_ on previous words (left-to-right).
- **Use Case**: NLG (Natural Language Generation), Chatbots, Code Generation.
- **Pros**: Excellent at generation and zero-shot tasks (at scale).
- **Cons**: Unidirectional context limits understanding in some complex NLU tasks (though scale mitigates this).

## 3. Encoder-Decoder (Seq2Seq)

- **Representative**: **T5** (Text-to-Text Transfer Transformer), **BART**.
- **Mechanism**: Use bidirectional encoder to understand input, and auto-regressive decoder to generate output. **Span Corruption** (T5) efficiently pre-trains this.
- **Use Case**: Translation, Summarization, Rewriting.
- **Pros**: Best of both worlds for sequence transformation tasks.

---

## Comparison Table

| Architecture     | Example | Pre-training Objective | Best For                    |
| :--------------- | :------ | :--------------------- | :-------------------------- |
| **Encoder-only** | BERT    | Masked LM (MLM)        | Understanding / Embedding   |
| **Decoder-only** | GPT     | Causal LM (CLM)        | Generation / Completion     |
| **Enc-Dec**      | T5      | Span Corruption        | Translation / Summarization |
