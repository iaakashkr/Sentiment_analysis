import pandas as pd
import re
import emoji
from transformers import pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import streamlit as st

# Load the dataset
df = pd.read_csv("C:\\Users\\akash\\Downloads\\twitter_sample.csv")
df.columns = ['id', 'game', 'sentiment', 'text']

# Remove duplicates and filter incomplete rows
df = df.drop_duplicates()
df = df[df['text'].str.len() > 10]

# Map sentiment values to lower case
df['sentiment'] = df['sentiment'].str.lower()

# Preprocess text
def clean_text(text):
    text = emoji.demojize(text)
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'@\w+', '', text)  # Remove mentions
    text = re.sub(r'[^A-Za-z\s]', '', text)  # Remove special characters
    text = text.lower().strip()
    return text

df['text'] = df['text'].apply(clean_text)

# Train-test split
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['text'], df['sentiment'], test_size=0.2, random_state=42)

# Load the sentiment analysis model
sentiment_model = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment")

# Function to classify texts
def classify_texts(texts):
    results = sentiment_model(texts, truncation=True, max_length=512)
    return [result['label'] for result in results]

# Classify the test set tweets in batches
test_predictions = classify_texts(test_texts.tolist())

# Update label mapping based on the model's output
label_mapping = {
    '1 star': 'negative',
    '2 stars': 'negative',
    '3 stars': 'neutral',
    '4 stars': 'positive',
    '5 stars': 'positive'
}

# Convert predictions to sentiment labels
test_predictions_mapped = [label_mapping.get(label, 'unknown') for label in test_predictions]

# Evaluate accuracy
accuracy = accuracy_score(test_labels, test_predictions_mapped)

# Define the unique classes for the classification report
unique_labels = list(label_mapping.values())
report = classification_report(test_labels, test_predictions_mapped, target_names=unique_labels, labels=unique_labels)

# Streamlit UI
st.title("Sentiment Analysis App")
st.write("Enter text for sentiment analysis:")

user_input = st.text_area("Input text here:")
if st.button("Analyze"):
    if user_input:
        cleaned_input = clean_text(user_input)  # Clean the user input
        result = sentiment_model(cleaned_input)
        sentiment = result[0]['label']
        score = result[0]['score']
        
        # Map the output to human-readable categories
        sentiment_mapped = label_mapping.get(sentiment, "unknown")
        
        # Display results
        st.write(f"Sentiment: {sentiment_mapped}, Score: {score:.4f}")
    else:
        st.write("Please enter some text.")

# Show overall accuracy and classification report
st.write(f"Overall Accuracy: {accuracy:.4f}")
st.text(report)
