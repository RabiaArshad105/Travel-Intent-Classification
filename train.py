"""Train and evaluate multiclass travel-intent classifiers."""
from pathlib import Path
import json, re, warnings
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
import joblib

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parent
DATA_DIR, MODEL_DIR, RESULTS_DIR = ROOT/'data', ROOT/'models', ROOT/'results'
for folder in (DATA_DIR, MODEL_DIR, RESULTS_DIR): folder.mkdir(exist_ok=True)
DATASET_ID = 'bitext/Bitext-travel-llm-chatbot-training-dataset'


def clean_text(text):
    """Normalize text while retaining meaningful travel words and numbers."""
    text = str(text).lower().strip()
    text = re.sub(r'https?://\S+|www\.\S+', ' URL ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-z0-9\s_]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def main():
    print('Downloading/loading dataset from Hugging Face...')
    ds = load_dataset(DATASET_ID)
    split_name = 'train' if 'train' in ds else list(ds.keys())[0]
    df = ds[split_name].to_pandas()
    required = {'instruction', 'intent'}
    if not required.issubset(df.columns):
        raise ValueError(f'Expected columns {required}; found {list(df.columns)}')

    # Dataset audit before cleaning
    audit = {
        'dataset_id': DATASET_ID,
        'source_url': 'https://huggingface.co/datasets/bitext/Bitext-travel-llm-chatbot-training-dataset',
        'rows_initial': int(len(df)), 'columns': list(df.columns),
        'missing_values': {k:int(v) for k,v in df.isna().sum().items()},
        'duplicate_rows_initial': int(df.duplicated().sum()),
        'intent_classes_initial': int(df['intent'].nunique(dropna=True)),
        'category_classes_initial': int(df['category'].nunique(dropna=True)) if 'category' in df else None,
    }
    (RESULTS_DIR/'dataset_audit.json').write_text(json.dumps(audit, indent=2))
    df = df.dropna(subset=['instruction','intent']).copy()
    df['instruction'] = df['instruction'].astype(str).map(clean_text)
    df['intent'] = df['intent'].astype(str).str.strip()
    df = df[df['instruction'].str.len() > 0]
    # Exact duplicate utterances are removed to reduce train/test leakage.
    df = df.drop_duplicates(subset=['instruction','intent'])
    # If the same utterance has conflicting labels, remove it rather than leak ambiguity.
    conflicts = df.groupby('instruction')['intent'].nunique()
    conflicting_texts = conflicts[conflicts > 1].index
    df = df[~df['instruction'].isin(conflicting_texts)].copy()

    if df['intent'].nunique() < 3 or len(df) < 500:
        raise ValueError('Dataset does not meet multiclass project requirements after cleaning.')
    df.to_csv(DATA_DIR/'cleaned_travel_intents.csv', index=False)
    distribution = df['intent'].value_counts().rename_axis('intent').reset_index(name='samples')
    distribution.to_csv(RESULTS_DIR/'class_distribution.csv', index=False)
    plt.figure(figsize=(12,8))
    sns.barplot(data=distribution, y='intent', x='samples', color='#4472C4')
    plt.title('Travel Intent Class Distribution'); plt.xlabel('Number of samples'); plt.ylabel('Intent')
    plt.tight_layout(); plt.savefig(RESULTS_DIR/'class_distribution.png', dpi=180); plt.close()

    X_train, X_test, y_train, y_test = train_test_split(
        df['instruction'], df['intent'], test_size=0.20, random_state=42, stratify=df['intent'])
    vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=50000,
                                 sublinear_tf=True, min_df=2, max_df=0.98)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    models = {
        'Multinomial Naive Bayes': MultinomialNB(alpha=0.5),
        'Logistic Regression': LogisticRegression(max_iter=2000, C=4.0,
                                                    class_weight='balanced', solver='lbfgs')
    }
    rows, fitted = [], {}
    for name, model in models.items():
        print(f'Training {name}...')
        model.fit(X_train_vec, y_train)
        pred = model.predict(X_test_vec)
        scores = {
            'model': name,
            'accuracy': accuracy_score(y_test,pred),
            'precision_weighted': precision_score(y_test,pred,average='weighted',zero_division=0),
            'recall_weighted': recall_score(y_test,pred,average='weighted',zero_division=0),
            'f1_weighted': f1_score(y_test,pred,average='weighted',zero_division=0),
            'precision_macro': precision_score(y_test,pred,average='macro',zero_division=0),
            'recall_macro': recall_score(y_test,pred,average='macro',zero_division=0),
            'f1_macro': f1_score(y_test,pred,average='macro',zero_division=0),
        }
        rows.append(scores); fitted[name] = (model, pred)
        safe = 'naive_bayes' if name.startswith('Multinomial') else 'logistic_regression'
        (RESULTS_DIR/f'{safe}_classification_report.txt').write_text(
            classification_report(y_test,pred,zero_division=0))
        cm = confusion_matrix(y_test,pred,labels=model.classes_)
        plt.figure(figsize=(16,13))
        sns.heatmap(cm, cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
        plt.title(f'Confusion Matrix - {name}'); plt.xlabel('Predicted intent'); plt.ylabel('Actual intent')
        plt.xticks(rotation=90, fontsize=7); plt.yticks(fontsize=7)
        plt.tight_layout(); plt.savefig(RESULTS_DIR/f'{safe}_confusion_matrix.png',dpi=180); plt.close()
    results = pd.DataFrame(rows).sort_values('f1_weighted',ascending=False)
    results.to_csv(RESULTS_DIR/'model_comparison.csv',index=False)
    best_name = str(results.iloc[0]['model'])
    best_model = fitted[best_name][0]
    joblib.dump(vectorizer, MODEL_DIR/'tfidf_vectorizer.joblib')
    joblib.dump(best_model, MODEL_DIR/'best_classifier.joblib')
    joblib.dump({'vectorizer':vectorizer,'model':best_model}, MODEL_DIR/'travel_intent_pipeline.joblib')
    metadata = {'best_model':best_name,'classes':[str(c) for c in best_model.classes_],
                'training_samples':int(len(X_train)),'testing_samples':int(len(X_test)),
                'cleaned_samples':int(len(df)),'intent_classes':int(df.intent.nunique()),
                'random_state':42,'text_column':'instruction','target_column':'intent'}
    (MODEL_DIR/'model_metadata.json').write_text(json.dumps(metadata,indent=2))
    audit.update({'rows_after_cleaning':int(len(df)),'duplicate_or_conflicting_utterances_removed':int(audit['rows_initial']-len(df)),
                  'intent_classes_after_cleaning':int(df.intent.nunique()),'train_samples':int(len(X_train)),
                  'test_samples':int(len(X_test))})
    (RESULTS_DIR/'dataset_audit.json').write_text(json.dumps(audit,indent=2))
    print('\nMODEL COMPARISON\n',results.to_string(index=False))
    print(f'\nBest model: {best_name}. Saved model and TF-IDF vectorizer in {MODEL_DIR}')

if __name__ == '__main__': main()
