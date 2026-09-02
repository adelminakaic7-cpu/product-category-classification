import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

def train():
    # 1. Učitavanje i čišćenje podataka
    data_path = 'data/products.csv'
    print(f"Učitavanje podataka sa lokacije: {data_path}...")
    df = pd.read_csv(data_path)
    
    # Standardizacija kolona
    df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()
    
    # Uklanjanje praznih redova
    df_clean = df.dropna(subset=['product_title', 'category_label']).copy()
    
    X = df_clean['product_title'].astype(str).str.strip()
    y = df_clean['category_label']
    
    # 2. Podjela podataka
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Izgradnja i treniranje modela
    print("Treniranje Logistic Regression modela sa TF-IDF...")
    model = make_pipeline(
        TfidfVectorizer(max_features=25000, ngram_range=(1, 2)),
        LogisticRegression(max_iter=1000)
    )
    model.fit(X_train, y_train)
    
    # 4. Evaluacija
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel uspješno istreniran! Tačnost na testnom skupu: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred))
    
    # 5. Spašavanje modela
    os.makedirs('models', exist_ok=True)
    model_path = 'models/product_classifier.pkl'
    joblib.dump(model, model_path)
    print(f"Model je sačuvan u: {model_path}")

if __name__ == '__main__':
    train()