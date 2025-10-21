# Upgraded Amazon Reviews Sentiment Analysis Pipeline

# =========================
# IMPORTS
# =========================
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# =========================
# LOAD DATA
# =========================
data = pd.read_csv('/content/Amazon reviews.csv')
data.dropna(inplace=True)

# =========================
# TEXT CLEANING
# =========================
stp_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_review(review):
    if isinstance(review, str):
        words = [lemmatizer.lemmatize(word.lower()) for word in review.split() if word.lower() not in stp_words]
        return " ".join(words)
    else:
        return ""

data['Review'] = data['Review'].apply(clean_review)

# =========================
# BINARY SENTIMENT
# =========================
data.loc[data['Sentiment'] <= 3, 'Sentiment'] = 0
data.loc[data['Sentiment'] > 3, 'Sentiment'] = 1
data['Sentiment'] = data['Sentiment'].astype(int)

# =========================
# WORD CLOUDS
# =========================
def plot_wordcloud(sentiment_value, title):
    reviews = data['Review'][data['Sentiment'] == sentiment_value]
    reviews = reviews[reviews.str.strip() != ""]
    consolidated = " ".join(reviews.astype(str))
    if len(consolidated) == 0:
        print(f"No words for {title}")
        return
    wordcloud = WordCloud(width=1600, height=800, max_font_size=110, background_color='white').generate(consolidated)
    plt.figure(figsize=(15,10))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title, fontsize=20)
    plt.show()

plot_wordcloud(0, "Negative Reviews WordCloud")
plot_wordcloud(1, "Positive Reviews WordCloud")

# =========================
# TF-IDF VECTORIZE
# =========================
cv = TfidfVectorizer(max_features=2500, ngram_range=(1,2))
X = cv.fit_transform(data['Review']).toarray()
y = data['Sentiment']

# =========================
# TRAIN-TEST SPLIT
# =========================
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# =========================
# LOGISTIC REGRESSION
# =========================
lr_model = LogisticRegression(class_weight='balanced', max_iter=500)
lr_model.fit(x_train, y_train)
pred_lr = lr_model.predict(x_test)

print("=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, pred_lr))
print(classification_report(y_test, pred_lr))

cm_lr = confusion_matrix(y_test, pred_lr)
plt.figure(figsize=(6,5))
plt.title("Logistic Regression Confusion Matrix")
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues')
plt.show()

# ROC-AUC
probs_lr = lr_model.predict_proba(x_test)[:,1]
fpr, tpr, thresholds = roc_curve(y_test, probs_lr)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f'LR (AUC = {roc_auc_score(y_test, probs_lr):.2f})')
plt.plot([0,1],[0,1],'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()

# =========================
# MULTINOMIAL NAIVE BAYES
# =========================
nb_model = MultinomialNB()
nb_model.fit(x_train, y_train)
pred_nb = nb_model.predict(x_test)

print("=== Naive Bayes ===")
print("Accuracy:", accuracy_score(y_test, pred_nb))
print(classification_report(y_test, pred_nb))

cm_nb = confusion_matrix(y_test, pred_nb)
plt.figure(figsize=(6,5))
plt.title("Naive Bayes Confusion Matrix")
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Greens')
plt.show()