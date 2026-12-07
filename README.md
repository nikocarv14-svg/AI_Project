# AI_Project

Actividad formativa: explorar tendencias emergentes en IA usando **GitHub Copilot**.
Se construye un sistema de recomendación simple en Python con K-Nearest Neighbors.

## Proceso seguido

### 1. Cuenta de GitHub y plan gratuito
Ingresé a https://github.com/, accedí a mi cuenta y activé GitHub Copilot con el plan gratuito.

![Captura: GitHub Copilot activado](capturas/01_copilot.png)

### 2. Creación del repositorio
Con el botón **New** creé el repositorio `AI_Project`, elegí su visibilidad, agregué un README y lo creé con **Create repository**.

![Captura: repositorio creado](capturas/02_repositorio.png)

### 3. Clonado local en Visual Studio Code
```bash
git clone https://github.com/nikocarv14-svg/AI_Project.git
cd AI_Project
```

![Captura: clonado en terminal](capturas/03_clone.png)

### 4. Creación de `recommendation_system.py`
Creé el archivo en VS Code y usé GitHub Copilot para generar el código inicial a partir de comentarios.

![Captura: Copilot sugiriendo código](capturas/04_copilot_codigo.png)

### 5. Dataset y ejecución
Agregué `products.csv` con tres características y una etiqueta por producto. Instalé dependencias y ejecuté:
```bash
pip install numpy pandas scikit-learn
python recommendation_system.py
```

![Captura: resultado de la ejecución](capturas/05_ejecucion.png)

### 6. Commit y push
```bash
git add .
git commit -m "Add recommendation system example"
git push -u origin main
```

![Captura: push exitoso](capturas/06_push.png)

## Cómo funciona el código
1. Carga `products.csv` con pandas.
2. Separa características (`feature1`, `feature2`, `feature3`) y etiqueta (`label`).
3. Divide los datos en 80 % entrenamiento y 20 % prueba.
4. Entrena un clasificador KNN (k = 5) y mide su precisión.
5. La función `recommend()` predice la categoría de un producto nuevo.

## Reflexión
GitHub Copilot acelera la escritura de código repetitivo y propone estructuras completas a partir de comentarios, pero su salida debe revisarse y probarse. Es un ejemplo de la tendencia emergente de asistentes de IA para desarrollo de software.
