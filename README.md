# Detecção de Fraude com Machine Learning

Este projeto executa um fluxo simples de detecção de fraude em transações com cartão de crédito usando Python e scikit-learn.

## O que o código faz

O script [fraude.py](fraude.py) realiza as seguintes ações:

1. Carrega o dataset público de transações de cartão de crédito a partir de uma URL.
2. Exibe as primeiras linhas da base para inspeção inicial.
3. Mostra a distribuição da coluna `Class` (normal vs fraude), em proporção.
4. Separa as variáveis em:
   - `X`: atributos de entrada.
   - `y`: variável alvo (`Class`).
5. Divide os dados em treino e teste com:
   - `test_size=0.2`.
   - `stratify=y` para preservar o desbalanceamento entre classes.
   - `random_state=42` para reprodutibilidade.
6. Monta um pipeline de modelagem com:
   - `StandardScaler` para padronização dos dados.
   - `LogisticRegression` com `class_weight="balanced"` para lidar melhor com classes desbalanceadas.
7. Treina o modelo com os dados de treino.
8. Faz previsões no conjunto de teste.
9. Calcula e imprime as métricas principais:
   - Precisão (Precision).
   - Recall.
   - F1-score.
10. Exibe o relatório de classificação completo (`classification_report`).

## Como executar

No terminal, dentro da pasta do projeto:

```bash
python fraude.py
```

## Bibliotecas utilizadas

- pandas
- scikit-learn

## Objetivo

Fornecer um baseline funcional para detecção de fraude, com foco em métricas importantes para problema desbalanceado.