from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    # 1. Préparation des données
    X_train, X_test, y_train, y_test, _, _ = prepare_data()

    # 2. Entraînement
    model = train_model(X_train, y_train)

    # 3. Évaluation
    evaluate_model(model, X_test, y_test)

    # 4. Sauvegarde
    save_model(model)

    # 5. Chargement
    load_model()

    print("Pipeline ML exécuté avec succès !")


if __name__ == "__main__":
    main()
