# LSTM Next-Word Predictor — Step-by-Step Streamlit App

This app visually walks through every step of your `lstm.ipynb` pipeline:

1. Raw `data` text
2. `Tokenizer` fitting (word → integer index)
3. Building `input_sequences` (n-gram prefixes)
4. `pad_sequences` padding
5. Splitting into `X` / `y`
6. `to_categorical` one-hot encoding of `y`
7. Building the `Embedding → LSTM → Dense` model
8. Training (`model.fit`) with a live loss/accuracy chart
9. Autoregressive text generation, word by word, with confidence scores

Each tab shows the exact code from your notebook plus live tables, shapes,
and metrics so you can see what every variable actually looks like at that
stage.

## How to run it on your machine

```bash
conda activate dw
cd lstm_app
pip install -r requirements.txt   # only needed once, if dw doesn't already have these
streamlit run app.py
```

This will open the app in your browser at `http://localhost:8501`.

## Notes

- Step 8 defaults to fewer epochs (slider, default 30) than the notebook's
  100, just so the live demo trains faster — drag the slider up to 100 if
  you want to match the notebook exactly.
- The text in Step 1 is editable, so you can experiment with your own text
  and watch how vocabulary size, sequence count, and predictions change.
- Step 9 shows the top-5 candidate words and their probabilities at each
  generation step, not just the final chosen word — useful for seeing how
  confident (or uncertain) the model is.
