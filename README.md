# Klasifikacija Proizvoda u Kategorije (Product Category Classification)

Ovaj projekat koristi mašinsko učenje za automatsku klasifikaciju tekstualnih naziva proizvoda u odgovarajuće kategorije. Rješenje kombinuje obradu prirodnog jezika (NLP) i logističku regresiju kako bi postiglo visoku tačnost i brzu predikciju.

---

## 🚀 Osnovne Karakteristike
* *Priprema i čišćenje podataka:* Standardizacija naziva kolona, uklanjanje praznih vrijednosti i obrada teksta.
* *NLP Vektorizacija:* Korištenje TF-IDF (Term Frequency-Inverse Document Frequency) tehnike sa unigramima i bigramima.
* *Klasifikacioni Model:* Logistic Regression model koji postiže *95.50% tačnosti* na testnim podacima.
* *Modularni Kod:* Podijeljen na istraživačke radne sveske (notebooks/) i izvršne skripte (src/).

---

## 📁 Struktura Projekta

```text
product-category-classification/
│
├── data/
│   └── products.csv             # Skup podataka o proizvodima
│
├── models/
│   └── product_classifier.pkl   # Sačuvani istrenirani model
│
├── notebooks/
│   └── 01_eda_and_modeling.ipynb # Sveska sa detaljnom analizom i eksperimentima
│
├── src/
│   ├── train_model.py          # Skripta za ponovno treniranje modela
│   └── predict_category.py      # Skripta za predikciju kategorije novih proizvoda
│
├── .gitignore                   # Ignores komande za Git
├── LICENSE                      # Licenca projekta
├── README.md                    # Dokumentacija projekta
└── requirements.txt             # Potrebne Python biblioteke


🛠️ Instalacija i Pokretanje
1. Kloniranje repozitorijuma

git clone https://github.com/adelminakaic7-cpu/product-category-classification.git
cd product-category-classification

2. Instalacija zavisnosti
Preporučuje se korištenje virtuelnog okruženja. Instalirajte sve potrebne pakete komandom:

pip install -r requirements.txt

3. 💻 Korištenje Skripti
Treniranje modela
Za ponovno treniranje modela na podacima iz data/products.csv i spašavanje novog .pkl fajla, pokrenite:

python src/train_model.py

Testiranje modela (Interaktivni režim)
Za pokretanje interaktivnog testiranja u terminalu pokrenite skriptu.

4. 📊 Rezultati Modela
Model ostvaruje ukupnu tačnost od 95.50%. Za detaljniji pregled distribucije klasa i matricu zabune (Confusion Matrix), pogledajte Jupyter svesku u notebooks/01_eda_and_modeling.ipynb.