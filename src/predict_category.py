import joblib

def predict(product_title):
    # 1. Učitavanje modela
    model_path = 'models/product_classifier.pkl'
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print("Greška: Model nije pronađen! Prvo pokrenite src/train_model.py")
        return

    # 2. Predikcija kategorije i vjerovatnoće
    prediction = model.predict([product_title])[0]
    probabilities = model.predict_proba([product_title])[0]
    confidence = max(probabilities) * 100

    # 3. Prikaz rezultata
    print("\n----------------------------------------")
    print(f"Naziv proizvoda:       {product_title}")
    print(f"Predviđena kategorija: {prediction}")
    print(f"Pouzdanost modela:     {confidence:.2f}%")
    print("----------------------------------------\n")

def main():
    print("==================================================")
    print(" INTERAKTIVNO TESTIRANJE KLASIFIKATORA PROIZVODA ")
    print("==================================================")
    print("Ukucajte naziv proizvoda za predikciju.")
    print("Za izlaz iz programa ukucajte 'izlaz'.\n")

    while True:
        # Pitanje korisniku za unos u terminalu
        unos = input("Unesite naziv proizvoda: ").strip()
        
        # Preskoči ako je unos prazan (samo pritisnut Enter)
        if not unos:
            continue
            
        # Prekini petlju ako korisnik ukuca 'izlaz'
        if unos.lower() == 'izlaz':
            print("Hvala na korištenju! Doviđenja.")
            break
            
        # Poziv funkcije za predikciju
        predict(unos)

if __name__ == '__main__':
    main()