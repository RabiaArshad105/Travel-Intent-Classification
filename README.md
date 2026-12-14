# Travel Intent Classifier (Multiclass Text Classification + Streamlit)

Dataset: https://huggingface.co/datasets/bitext/Bitext-travel-llm-chatbot-training-dataset
Input column: `instruction` | Target column: `intent` (33 classes; use `--target category` for 11)

## Run locally
```bash
pip install -r requirements-train.txt
python train.py            # downloads data, trains 3 models, saves models/ and reports/
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Run `python train.py`, then push EVERYTHING (incl. `models/` and `reports/`) to a GitHub repo.
2. Check `requirements.txt` has the scikit-learn version printed at the end of training.
3. share.streamlit.io -> New app -> pick repo, branch, main file `app.py` -> Deploy.
4. Paste the public URL into your submission.
5. # Streamlit application link
   Live Application
   https://travel-intent-classification-hgubxs9zx5onbiqd7wsr5u.streamlit.app/
# GitHub repository link
https://github.com/RabiaArshad105/Travel-Intent-Classification

## Files
- `preprocessing.py` shared text cleaning (used by training AND the app)
- `train.py` EDA, cleaning, TF-IDF, 3 models, CV, metrics, confusion matrices, saving
- `app.py` Streamlit interface
- `models/` model.joblib, vectorizer.joblib, metadata.json (created by train.py)
- `reports/` charts, metrics, classification reports (created by train.py)
