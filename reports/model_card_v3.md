# Model card: v3

- Создана (UTC): 2026-12-08T07:25:21+00:00
- Код (git): a81295d+dirty
- Признаки: word+char TF-IDF + one-hot categories + numeric ['price_log', 'review_words', 'exclamation_count', 'caps_ratio']
- Выбранная модель: logreg
- Порог решения: 0.2505 (maximise F1 on validation set)
- Строк в данных: 1092444, подвыборка: нет (полные данные)
- Лог обучения: logs\train_v3_20261208_083927.log

## Кандидаты (validation, порог подобран по валидации)

| Модель | Val PR-AUC | Val F1 | Порог |
|---|---|---|---|
| baseline_majority | 0.8208 | 0.9016 | 0.500 |
| logreg | 0.9958 | 0.9728 | 0.251 |
| linear_svc | 0.9957 | 0.9727 | -0.346 |
| complement_nb | 0.9935 | 0.9656 | 0.208 |
| decision_tree | 0.9175 | 0.9016 | 0.000 |

## Тест (выбранная модель)

- С порогом по валидации: PR-AUC 0.9958, F1 0.9732, precision 0.9710, recall 0.9755
- С порогом по умолчанию: PR-AUC 0.9958, F1 0.9674

## Сравнение с v1

- v1 (logreg): test PR-AUC 0.9956, F1 0.9659
- v2 (logreg): test PR-AUC 0.9958, F1 0.9733
- v3 (logreg): test PR-AUC 0.9958, F1 0.9732
