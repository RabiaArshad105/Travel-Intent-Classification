from pathlib import Path
import json, joblib, streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR, RESULTS_DIR = ROOT/'models', ROOT/'results'

st.set_page_config(page_title='Travel Intent AI', page_icon='✈️', layout='wide')
st.markdown('''<style>
.main {background-color:#f7f9fc;} .block-container {padding-top:2rem;max-width:1100px;}
.hero {padding:1.5rem 1.8rem;border-radius:16px;background:linear-gradient(110deg,#102a43,#247ba0);color:white;}
.hero h1 {color:white;margin-bottom:.25rem;} .hero p {color:#e8f4f8;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load(MODEL_DIR/'tfidf_vectorizer.joblib')
    model = joblib.load(MODEL_DIR/'best_classifier.joblib')
    metadata = json.loads((MODEL_DIR/'model_metadata.json').read_text())
    return vectorizer, model, metadata

st.markdown('<div class="hero"><h1>✈️ Travel Intent AI</h1><p>Multiclass NLP system that understands travel-related requests and predicts their intent.</p></div>',unsafe_allow_html=True)
if not (MODEL_DIR/'best_classifier.joblib').exists():
    st.error('The trained model is not available yet. Run `python train.py` in the project folder first.')
    st.stop()
vectorizer, model, metadata = load_artifacts()

c1,c2,c3 = st.columns(3)
c1.metric('Intent categories',metadata['intent_classes'])
c2.metric('Training examples',f"{metadata['training_samples']:,}")
c3.metric('Selected model',metadata['best_model'])
st.divider()
st.subheader('Try the classifier')
st.write('Enter a travel-related request below. The model will identify the most likely intent.')
examples = [
    'I want to check my baggage allowance',
    'Can I change the date of my flight?',
    'How can I cancel my booking?',
    'I need information about my flight status',
    'I want to request a refund for my ticket'
]
example = st.selectbox('Or choose an example', ['Write my own message']+examples)
text = st.text_area('Your travel message', value='' if example=='Write my own message' else example,
                    placeholder='For example: I need to change my flight reservation...', height=120)
if st.button('Predict travel intent',type='primary',use_container_width=True):
    if not text.strip(): st.warning('Please enter a message first.')
    else:
        features = vectorizer.transform([text])
        prediction = model.predict(features)[0]
        st.success('Prediction completed')
        st.markdown('### Predicted intent')
        st.markdown(f'## `{prediction}`')
        if hasattr(model,'predict_proba'):
            probabilities = model.predict_proba(features)[0]
            ranked = sorted(zip(model.classes_,probabilities),key=lambda x:x[1],reverse=True)[:5]
            st.markdown('### Confidence scores (top 5)')
            for label,score in ranked:
                st.write(f'**{label}** — {score:.1%}')
                st.progress(float(score))
        else:
            st.info('This classifier does not provide calibrated probability scores.')

with st.expander('About this project'):
    st.write('Dataset: Bitext Travel LLM Chatbot Training Dataset (Hugging Face).')
    st.write('Input: instruction | Target: intent | Text representation: TF-IDF (unigrams and bigrams).')
    st.write('The application loads saved artifacts. It does not retrain the model for each prediction.')
    st.write('Predicted confidence is the model probability, not a guarantee that the prediction is correct.')

if (RESULTS_DIR/'model_comparison.csv').exists():
    with st.expander('Model evaluation results'):
        import pandas as pd
        st.dataframe(pd.read_csv(RESULTS_DIR/'model_comparison.csv'),use_container_width=True)
        for f in ['class_distribution.png','naive_bayes_confusion_matrix.png','logistic_regression_confusion_matrix.png']:
            p=RESULTS_DIR/f
            if p.exists(): st.image(str(p),caption=f.replace('_',' ').replace('.png','').title(),use_container_width=True)
st.caption('NLP Semester Project • Travel Intent Classification • TF-IDF + Machine Learning')
