# recommendation_system.py

import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

CSV_FILE = "products.csv"


def ensure_sample_dataset(filename: str = CSV_FILE) -> None:
    """Genera un dataset de ejemplo si products.csv no existe en la carpeta."""
    if os.path.exists(filename):
        return

    rng = np.random.default_rng(42)
    n_samples = 60

    # Tres clases de ejemplo (A, B, C) con características numéricas diferenciadas
    class_a = np.column_stack([
        rng.uniform(1.0, 3.0, n_samples // 3),
        rng.uniform(1.0, 3.0, n_samples // 3),
        rng.uniform(1.0, 3.0, n_samples // 3),
    ])
    class_b = np.column_stack([
        rng.uniform(4.0, 6.5, n_samples // 3),
        rng.uniform(4.0, 6.5, n_samples // 3),
        rng.uniform(3.5, 6.0, n_samples // 3),
    ])
    class_c = np.column_stack([
        rng.uniform(7.0, 9.5, n_samples // 3),
        rng.uniform(6.5, 9.5, n_samples // 3),
        rng.uniform(7.0, 10.0, n_samples // 3),
    ])

    features = np.vstack([class_a, class_b, class_c])
    labels = (
        ["Producto_Basico"] * (n_samples // 3)
        + ["Producto_Intermedio"] * (n_samples // 3)
        + ["Producto_Avanzado"] * (n_samples // 3)
    )

    df = pd.DataFrame(features, columns=["feature1", "feature2", "feature3"])
    df["label"] = labels
    df.to_csv(filename, index=False)


def main() -> None:
    # 1. Cargar los datos (genera products.csv de ejemplo si aún no existe)
    ensure_sample_dataset(CSV_FILE)
    data = pd.read_csv(CSV_FILE)

    # 2. Preprocesamiento de datos: características y etiqueta
    features = data[["feature1", "feature2", "feature3"]]
    labels = data["label"]

    # 3. Dividir los datos en conjuntos de entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # 4. Crear y entrenar el modelo KNN
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)

    # 5. Realizar predicciones y evaluar el modelo
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy * 100:.2f}%")

    # 6. Función de recomendación
    def recommend(product_features):
        input_df = pd.DataFrame(
            [product_features], columns=["feature1", "feature2", "feature3"]
        )
        prediction = model.predict(input_df)
        return prediction[0]

    # 7. Ejemplo de uso
    example_product = [1.0, 2.0, 3.0]
    recommended_product = recommend(example_product)
    print(f"Recommended Product: {recommended_product}")


if __name__ == "__main__":
    main()