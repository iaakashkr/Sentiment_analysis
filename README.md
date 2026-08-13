# Sentiment Analysis App

A Streamlit app that classifies text sentiment using a multilingual BERT transformer — with live single-text prediction plus a benchmark of the model against a labelled tweet dataset.

## What it does

Two things in one app:

1. **Interactive prediction** — type or paste any text, get a sentiment label and confidence score
2. **Benchmark** — evaluates the pretrained model against a labelled Twitter dataset and reports accuracy plus a full per-class classification report

The second part is the more interesting half. Rather than assuming a pretrained model transfers to your domain, it measures how well `nlptown/bert-base-multilingual-uncased-sentiment` — trained on product reviews — actually performs on gaming tweets.

## Model

[`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment) via the Hugging Face `pipeline` API.

The model outputs a **1–5 star rating**, which is mapped down to three sentiment classes:

| Stars | Sentiment |
|---|---|
| 1–2 | negative |
| 3 | neutral |
| 4–5 | positive |

## Text preprocessing

Tweets are noisy, so each input is cleaned before classification:

- Emoji converted to text descriptions (`emoji.demojize`)
- URLs stripped
- `@mentions` removed
- Non-alphabetic characters removed
- Lowercased and trimmed

Duplicates are dropped and rows under 10 characters filtered out.

## Tech Stack

`Python` · `Streamlit` · `Hugging Face Transformers` · `PyTorch` · `scikit-learn` · `pandas` · `emoji`

## Running it

```bash
pip install streamlit transformers torch scikit-learn pandas emoji
streamlit run sentiment_analysis_app.py
```

### ⚠️ Before you run

The dataset path is currently hardcoded to a local machine:

```python
df = pd.read_csv("C:\\Users\\akash\\Downloads\\twitter_sample.csv")
```

Point this at your own CSV. Expected columns, in order: `id, game, sentiment, text`.

A cleaner fix is to read it from an environment variable or a Streamlit file-uploader widget so the app runs anywhere — that's the first thing on the list below.

## Known limitations

- **Hardcoded dataset path** — breaks on any other machine (see above)
- **Benchmark runs on every app start** — the full test set is classified before the UI renders, which makes startup slow. Should be cached with `@st.cache_data` or moved behind a button.
- **Star→sentiment mapping is a heuristic** — collapsing 5 classes into 3 loses information, and the "neutral" boundary is arbitrary
- **Domain mismatch** — the model was trained on product reviews, not tweets; the measured accuracy reflects that gap

## Possible extensions

- Cache or lazy-load the benchmark
- Fine-tune on the tweet dataset and compare against the zero-shot baseline
- Add confusion matrix visualisation to the UI
- Batch upload — classify a whole CSV and download results

---

*Built by [Akash Kumar](https://github.com/iaakashkr) — Data Scientist, Bengaluru*
