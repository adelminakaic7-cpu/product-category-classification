import joblib
import sys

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
    print(f"\n--- Rezultat predikcije ---")
    print(f"Naziv proizvoda: {product_title}")
    print(f"Predviđena kategorija: {prediction}")
    print(f"Pouzdanost modela: {confidence:.2f}%\n")

if __name__ == '__main__':
    # Ako se proslijedi naziv preko komandne linije, koristi njega; u suprotnom pokreni primjere
    if len(sys.argv) > 1:
        input_title = " ".join(sys.argv[1:])
        predict(input_title)
    else:
        # Testni primjeri iz projektnog zadatka
        test_examples = [
            "Samsung Galaxy S21 Ultra 5G",
            "Bosch NoFrost Fridge Freezer White",
            "LG UltraGear Gaming Monitor 27 inch"
        ]
        
        print("Pokretanje testnih primjera...")
        for title in test_examples:
            predict(title)