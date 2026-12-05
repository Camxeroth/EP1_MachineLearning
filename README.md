<div align="center">

# Aprendizaje Supervisado: Fundamentos, Modelado y Evaluación

### Evaluación práctica del primer parcial · Machine Learning I
**Carrera de Ingeniería en Ciencia de Datos e Inteligencia Artificial**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

</div>

---

## Resumen ejecutivo

Este repositorio documenta el desarrollo de cinco problemas de aprendizaje supervisado: propagación hacia adelante en un perceptrón multicapa, auditoría de código de regresión lineal, regresión no lineal regularizada, clasificación multiclase comparativa y escalado de datos.

El caso central es la **predicción del rendimiento académico**. En el conjunto de prueba, un **SVR con kernel RBF** alcanzó R² = 0.808, y en la reformulación multiclase un **SVC** obtuvo accuracy = 0.950 y AUC macro = 0.989.

## Alcance

| # | Módulo | Contenido |
|--:|:--|:--|
| 1 | Redes neuronales | *Forward propagation* en un MLP 2-4-1 (ReLU y sigmoide), salida ŷ ≈ 0.97 |
| 2 | Regresión lineal múltiple | Depuración de código, interpretación de R² y diagnóstico de sobreajuste |
| 3 | Regresión no lineal | SVR-RBF con búsqueda de hiperparámetros |
| 4 | Clasificación multiclase | SVC frente a Árbol de Decisión |
| 5 | Preprocesamiento | Min-Max, Z-Score y Robust Scaling |

## Datos

Conjunto **sintético** de 80 registros, generado con semilla 42.

| Variable | Rol | Rango de generación |
|:--|:--|:--|
| `horas_estudio` | Predictor | 2 – 25 |
| `asistencia` | Predictor | 55 – 100 % |
| `promedio_previo` | Predictor | 6.0 – 9.8 |
| `horas_sueno` | Predictor | 4.5 – 9 |
| `nota_final` | Objetivo | 0 – 10 |

**Proceso generador**

$$y = 0.2 + 0.55\,P + 3.2\left(1 - e^{-h/8}\right) + 0.022\,(A - 55) - 0.09\,(S - 7.5)^2 + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0,\, 0.25^2)$$

donde $P$ es el promedio previo, $h$ las horas de estudio, $A$ la asistencia y $S$ las horas de sueño. El resultado se recorta al intervalo [0, 10].

## Metodología

```mermaid
flowchart LR
    A[Datos sintéticos] --> B[Partición 75/25]
    B --> C[Pipeline y escalado]
    C --> D[GridSearchCV, 5 pliegues]
    D --> E[Evaluación en prueba]
```

- **Prevención de fuga de información:** el escalado se integra en el `Pipeline` y `nota_final` se excluye de los predictores en clasificación.
- **Reproducibilidad:** semilla fija en la generación, partición y validación.
- **Estratificación:** aplicada en la tarea multiclase; ambos modelos comparten la misma partición.

## Resultados

### Regresión: SVR (RBF)

Hiperparámetros seleccionados: `C=100`, `gamma=0.01`, `epsilon=0.2`.

| Conjunto | RMSE | MAE | R² |
|:--|--:|--:|--:|
| Entrenamiento | 0.2181 | 0.1833 | 0.9598 |
| Prueba | 0.3094 | 0.2348 | 0.8077 |

La brecha de aproximadamente 0.15 en R² indica cierto sobreajuste.

### Clasificación multiclase

| Clase | Criterio | Registros |
|:--|:--|--:|
| Bajo | nota ≤ 6.99 | 30 |
| Medio | 7.00 – 7.99 | 30 |
| Alto | nota ≥ 8.00 | 20 |

| Métrica (prueba, n = 20) | SVC (RBF) | Árbol de Decisión |
|:--|--:|--:|
| Accuracy | **0.950** | 0.800 |
| Precisión macro | **0.958** | 0.831 |
| Recall macro | **0.958** | 0.796 |
| F1 macro | **0.956** | 0.809 |
| F1 ponderado | **0.956** | 0.802 |
| Kappa de Cohen | **0.924** | 0.691 |
| AUC macro (OvR) | **0.989** | 0.831 |

| Modelo | Configuración seleccionada | F1 macro (CV) |
|:--|:--|--:|
| SVC | `C=10`, `gamma=0.1` | 0.849 |
| Árbol | `entropy`, `max_depth=4`, `min_samples_leaf=1` | 0.716 |

En el árbol, las variables de mayor importancia fueron `promedio_previo` (0.440) y `horas_estudio` (0.306).

### Escalado de datos

| Técnica | Transformación | Característica |
|:--|:--|:--|
| Min-Max | $(x - x_{min}) / (x_{max} - x_{min})$ | Acota al intervalo [0, 1] |
| Z-Score | $(x - \mu) / \sigma$ | Media 0 y desviación 1 |
| Robust | $(x - \tilde{x}) / (Q_3 - Q_1)$ | Menor sensibilidad a valores atípicos |

## Limitaciones

- Los datos son sintéticos; los resultados no son extrapolables a estudiantes reales.
- El conjunto de prueba tiene 20 observaciones: un solo error altera la accuracy en 5 puntos.
- No se incluyen intervalos de confianza ni pruebas de significancia.

## Líneas de trabajo futuro

- Ampliar la muestra e incorporar datos reales.
- Aplicar validación cruzada repetida.
- Comparar con Kernel Ridge, Random Forest y MLP regularizado.
- Podar el árbol mediante `ccp_alpha`.

## Contenido del repositorio

| Archivo | Descripción |
|:--|:--|
| `Morocho_Camilo_EP_ml1.pdf` | Desarrollo de la evaluación: respuestas, código y resultados |

## Autor

**Camilo Enrique Morocho Vinueza**
