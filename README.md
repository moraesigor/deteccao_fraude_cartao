# 🔎 Detecção de Fraude em Cartão de Crédito

Projeto do Desafio DIO: treinar e comparar modelos de Machine Learning para detectar fraudes em transações reais de cartão de crédito. É um problema em que **só 0,17% das transações são fraude**, e por isso **a acurácia engana**.

📓 **Notebook:** [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb), pronto para rodar no Google Colab

## 📦 Base de dados

[creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv): 284.807 transações de clientes europeus, carregadas direto pelo link com `pd.read_csv`.

| Coluna | Significado |
|---|---|
| `Time` | segundos desde a primeira transação |
| `V1`…`V28` | variáveis anonimizadas por PCA (privacidade) |
| `Amount` | valor da transação |
| `Class` | **1 = fraude**, 0 = normal |

## 🛠️ Tecnologias

Python · pandas · NumPy · scikit-learn · XGBoost · SHAP · Matplotlib · Seaborn

## 🧭 Etapas

1. **Explorar:** proporção de fraudes com `value_counts(normalize=True)` e prova de que um "modelo" que nunca aponta fraude já passa de 99% de acurácia.
2. **Preparar:** `np.log1p` no valor, `StandardScaler` ajustado só no treino e divisão treino/teste com `stratify`.
3. **Treinar:** Regressão Logística (baseline), Random Forest com `class_weight='balanced'` e XGBoost com `scale_pos_weight`.
4. **Avaliar:** relatório de classificação, matriz de confusão, curva ROC e curva **Precisão-Recall**.
5. **Ajustar:** `Pipeline` (padronização + modelo), `GridSearchCV` escolhendo pelo **recall** e limiar de decisão reduzido de **0,5 para 0,3**.
6. **Explicar:** importância das variáveis e **SHAP**, no geral e por transação.

## 🎯 Como escolhi as métricas

| Métrica | Pergunta que responde | Por que importa |
|---|---|---|
| **Recall (fraude)** | Das fraudes reais, quantas o modelo encontrou? | Fraude não detectada = prejuízo direto |
| **Precisão (fraude)** | Das marcadas como fraude, quantas eram fraude? | Alarme falso = cliente bloqueado à toa |
| **F1 (fraude)** | Equilíbrio entre as duas | Resume o desempenho na classe rara |
| **PR AUC** | Área sob a curva Precisão-Recall | Mais honesta que a ROC AUC em base desbalanceada |

A **acurácia foi descartada como critério**: com 99,83% de transações normais, ela fica alta mesmo para um modelo inútil.

## 📊 Resultados

| Modelo                          |   Limiar |   Recall (fraude) |   Precisão (fraude) |   F1 (fraude) |   PR AUC |
|:--------------------------------|---------:|------------------:|--------------------:|--------------:|---------:|
| Regressão Logística             |      0.5 |             0.653 |               0.831 |         0.731 |    0.739 |
| Regressão Logística             |      0.3 |             0.694 |               0.756 |         0.723 |    0.739 |
| Random Forest                   |      0.5 |             0.776 |               0.938 |         0.849 |    0.853 |
| Random Forest                   |      0.3 |             0.837 |               0.863 |         0.85  |    0.853 |
| XGBoost                         |      0.5 |             0.837 |               0.872 |         0.854 |    0.876 |
| XGBoost                         |      0.3 |             0.847 |               0.856 |         0.851 |    0.876 |
| Logística ajustada (GridSearch) |      0.5 |             0.878 |               0.462 |         0.606 |    0.741 |
| Logística ajustada (GridSearch) |      0.3 |             0.888 |               0.248 |         0.388 |    0.741 |


## 🧠 Decisões do modelo

- **Tratar o desbalanceamento dentro do modelo** (`class_weight` e `scale_pos_weight`) antes de partir para reamostragem. É mais simples e não descarta nem inventa dados.
- **`Pipeline` + `GridSearchCV`:** o scaler é reajustado dentro de cada dobra da validação cruzada, sem vazamento de dados do teste.
- **Pesos intermediários na busca (1:10 e 1:50) em vez de `'balanced'` (~1:580):** escolhendo só pelo recall, o peso extremo pegaria quase todas as fraudes, mas bloquearia milhares de clientes legítimos.
- **Limiar 0,3:** troca um pouco de precisão por mais fraudes encontradas. O limiar ideal é uma decisão de negócio: o custo de uma fraude perdida contra o custo de um falso alarme.
- **SHAP:** permite justificar por que cada transação foi marcada como fraude, o que é essencial num sistema que bloqueia clientes.


