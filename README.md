# Multilingual Sentiment Analysis for 13 Indian Languages

Fine-tuning **LLaMA 3.1-8B-Instruct** with **LoRA** to classify sentences as **Positive** or **Negative** in 13 Indian languages, using only 1,000 labelled examples and a free Kaggle GPU. A follow-up study then measures what the fine-tuning actually buys, compared with cheaper approaches under leakage-free cross-validation.

**Results**
- **Challenge submission (notebook 1): F1 0.95** on the held-out test set.
- **Follow-up comparison (notebook 2):** on 1,000 sentences of grouped 5-fold cross-validation, LoRA reaches **macro-F1 0.932**. The same LLaMA without fine-tuning gets **0.770**, and **0.903** with 8 retrieved examples in the prompt. A frozen multilingual embedding model with logistic regression scores **0.935** with a tiny fraction of the compute; its gap to LoRA is within noise.

| | |
|---|---|
| Task | Binary sentiment classification (Positive / Negative) |
| Languages | Assamese, Bodo, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu, Urdu |
| Data | 1,000 labelled training sentences (about 77 per language, balanced labels); 100 test sentences with hidden labels |
| Model | LLaMA 3.1-8B-Instruct, 4-bit, LoRA (rank 16) |
| Metric | F1 score |

## Why this is hard

LLaMA 3.1 officially supports Hindi but not most other Indian languages, and Bodo, Assamese and Odia are low-resource. The tokenizer makes this concrete. A sentence of similar length (about 120–140 characters) needs a median of **61 tokens in Hindi but 244 in Kannada and 275 in Odia**, so the model sees these languages in much smaller pieces. The project was part of an IIT Madras course challenge with fixed rules: use LLaMA 3.1-8B-Instruct, train only on the provided 1,000 sentences, and run everything in Kaggle notebooks.

## Notebook 1: the challenge submission

1. **Load the model in 4-bit.** At 16-bit precision the 8B model needs about 16 GB, more than the free T4 GPU. 4-bit quantisation (via [Unsloth](https://github.com/unslothai/unsloth)) makes it fit, with room to train.
2. **Turn each example into a chat.** A system prompt describes the task, the user turn holds the sentence, and the assistant turn holds the label, rendered with LLaMA 3.1's chat template.
3. **Add LoRA adapters.** Rank-16 matrices on all attention and MLP projection layers: about **42M trainable parameters (≈0.5% of the model)**.
4. **Train only on the answers.** The loss is computed on the assistant's label only.
5. **Fine-tune.** 60 steps with an effective batch of 16 (about one pass over the data), learning rate 2e-4, 8-bit AdamW.
6. **Predict.** The model generates a short reply at low temperature, and a regular expression extracts the label.

![Training loss](images/training_loss.png)

Training loss fell from 2.05 to about 0.06 within 60 steps. The test predictions reached **F1 0.95**.

## Notebook 2: what does fine-tuning actually buy?

After the challenge, I compared four approaches on the same folds of the 1,000 training sentences.

**Set-up**
- **Grouped folds.** The data is parallel: **538 of the 1,000 training sentences** are translations of a review that also appears in another language in the set. I found these groups with LaBSE: linked sentences always share their label, and all 42 linked pairs that contain numbers have matching numbers. Plain stratified folds would split 78% of these pairs between training and validation, so every fold keeps a translation group together (stratified by language × label).
- **Out-of-fold predictions** for all 1,000 sentences. Macro-F1 is the main metric, with 95% intervals from resampling translation groups.
- **Label-token scoring** for every LLaMA method. One forward pass reads the probabilities of the `Positive` and `Negative` tokens, with no text generation. It is deterministic, gives a probability for every sentence, and cannot fail to parse.
- **Notebook 1's method, with its bugs fixed:** the same prompt for training and prediction (notebook 1 used a shorter system prompt and a different chat template at prediction time), and one start-of-text token instead of two. Settings are otherwise unchanged; each fold trains one pass over its ~800 sentences, and test predictions average the five fold models.

**Results** (T4 GPU)

| Method | Trainable parameters | CV macro-F1 (95% CI) | Kaggle test F1, private / public | Training per fold | Prediction per 100 sentences | Peak GPU memory |
|---|---|---|---|---|---|---|
| multilingual-e5-large-instruct embeddings + logistic regression | 1,025 | **0.935** (0.919–0.951) | 0.865 / 0.929 | < 0.1 min (CPU) | 0.3 s | 1.3 GB |
| **LLaMA 3.1-8B + LoRA** | 41.9M | **0.932** (0.915–0.948) | **0.944 / 0.947** | 13.3 min | 38 s | 9.0 GB |
| BGE-M3 embeddings + logistic regression | 1,025 | 0.923 (0.903–0.941) | 0.872 / 0.931 | < 0.1 min (CPU) | 1.3 s | 2.6 GB |
| harrier-oss-v1-0.6b embeddings + logistic regression | 1,025 | 0.906 (0.885–0.925) | 0.757 / 0.906 | < 0.1 min (CPU) | 11.9 s | 3.4 GB |
| LLaMA few-shot, 8 retrieved examples | 0 | 0.903 (0.885–0.921) | 0.974 / 0.915 | – | 181 s | 7.2 GB |
| LLaMA zero-shot | 0 | 0.770 (0.744–0.796) | 0.766 / 0.806 | – | 42 s | 6.2 GB |
| LLaMA zero-shot, language name in prompt | 0 | 0.729 (0.700–0.758) | 0.694 / 0.746 | – | 43 s | 6.2 GB |

The cross-validation scores rest on 1,000 sentences. The Kaggle test has only 100, split into public and private parts, so one or two sentences change those scores noticeably. Kaggle does not say how it averages F1.

![Macro-F1 by language](images/f1_by_language.png)

![Accuracy vs compute](images/cost_vs_f1.png)

**Findings**
- **Fine-tuning is what makes LLaMA work here.** Zero-shot reaches 0.96 on Hindi but only 0.51 on Kannada, 0.55 on Tamil and 0.60 on Gujarati, the languages its tokenizer splits into about 3–4× more tokens. LoRA lifts every language except Bodo to 0.92–1.00.
- **Retrieved examples close most of the gap without training.** Few-shot with 8 similar training sentences in the prompt (4 per label) reaches 0.903. Its prompts have a median of 1,639 tokens, though, which makes it the slowest method to predict with: 181 s per 100 sentences, against 38 s for LoRA.
- **A small frozen embedding model matches LoRA in cross-validation.** multilingual-e5-large-instruct with logistic regression scores 0.935 against 0.932; the difference is 0.003 (95% CI −0.014 to 0.021). It does this with 1,025 trainable parameters, 1.3 GB of GPU memory and 0.3 s per 100 sentences. On the small Kaggle test LoRA scored higher (0.944 vs 0.865 private, 0.947 vs 0.929 public); with 100 test sentences I can't tell whether that gap is real.
- **Bodo is unsolved.** The five methods in the chart score 0.40–0.60 macro-F1 on Bodo, close to chance, and 31 of the best method's 65 errors are Bodo sentences. LaBSE could not link any Bodo sentence to its translation either. The models used here barely cover Bodo.
- **Naming the language made zero-shot worse:** 0.770 → 0.729, with Odia falling from 0.75 to 0.42.
- **Translation leakage was real but small for these classifiers.** Plain folds raised logistic regression by 0.003–0.011 and a nearest-neighbour lookup on BGE-M3 embeddings by 0.050. Only 5 of the 100 test sentences look like translations of a training sentence, so grouped folds match the test set.
- **The 100-sentence Kaggle test cannot rank these methods.** Few-shot has the best private score (0.974) but ranks below LoRA and the mE5 embeddings in cross-validation, and its private and public scores differ by six points. Cross-validation on 1,000 sentences is the comparison to trust.
- **The fixed LoRA run scores the same as notebook 1** on the Kaggle test (0.944 / 0.947 vs 0.950 / 0.951), within the noise of a 100-sentence test.

## Repository structure

```
sentiment-analysis-13-indian-languages/
├── notebooks/
│   ├── 01_llama_lora_challenge_submission.ipynb   # challenge submission, with outputs
│   └── 02_approach_comparison.ipynb               # follow-up comparison, with outputs
├── images/                                        # charts used in this README
├── requirements.txt                               # versions used for notebook 2
└── README.md
```

The data belonged to a private course challenge and is not included. Both notebooks are saved with their outputs so the results can be reviewed without re-running them. Both ran on a Kaggle T4 GPU; notebook 2 takes a little over 2 hours. Notebook 2 loads Unsloth's 4-bit copy of LLaMA 3.1-8B-Instruct (the same weights) and was run in two sessions, as its introduction explains.

## Limitations and next steps

- **The Kaggle test set is small.** Cross-validation on 1,000 sentences is the more reliable comparison.
- **Bodo needs a different approach,** such as a model or tokenizer that covers Bodo, or more Bodo data.
- **LaBSE could not link Bodo sentences,** so a Bodo translation of a review may sit in a different fold from its other translations.
- **Nothing was tuned in notebook 2:** one seed per fold, LoRA settings taken from notebook 1, and no tuning of the few-shot prompt or the number of examples.
- **Some labels may be debatable:** 8 sentences are misclassified by every main method, and some of them are mixed or purely factual (for example, a product's tank capacity).

## Credits

Notebook 1's training setup is adapted from Unsloth's LoRA fine-tuning example. Notebook 2 uses LaBSE, multilingual-e5-large-instruct, BGE-M3 and harrier-oss-v1-0.6b from Hugging Face.

## Tech stack

Python, PyTorch, Hugging Face Transformers, PEFT/LoRA, Unsloth, sentence-transformers, scikit-learn, TRL, pandas, matplotlib
