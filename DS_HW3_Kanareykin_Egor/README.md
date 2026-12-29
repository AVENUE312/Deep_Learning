# ДЗ 3. Анализ временных рядов и RNN

Прогноз среднесуточной нагрузки электросети PJM East на день вперёд: 301 признак, Forward и Backward Selection, Ridge, LightGBM и LSTM.

**Автор:** Егор Канарейкин

## Результат на тесте (854 дня, 04.2016 – 08.2018)

| Модель | MAE, МВт | RMSE, МВт | MAPE, % | R² |
|---|---|---|---|---|
| Среднее трёх моделей | 1320,8 | 1741,3 | 4,195 | 0,8717 |
| LSTM, 43 признака | 1331,2 | 1756,5 | 4,222 | 0,8695 |
| Ridge, 43 признака | 1345,0 | 1769,2 | 4,274 | 0,8676 |
| LightGBM, 301 признак | 1381,6 | 1826,8 | 4,402 | 0,8588 |
| «Завтра как сегодня» | 1870,6 | 2468,8 | 5,996 | 0,7421 |

Все три модели точнее наивного прогноза. Различия между LSTM, Ridge и LightGBM статистически не доказаны.

## Файлы

- `RNN_TimeSeries_HW3.ipynb`: код с результатами и выводами
- `Report_HW3.pdf`, `Report_HW3.docx`: отчёт
- `data/PJME_hourly.csv`: данные, [Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
- `results/`: таблицы и рисунки, которые создаёт ноутбук

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter notebook RNN_TimeSeries_HW3.ipynb
```

Дальше Run All. Полный прогон занимает около часа на двух ядрах процессора, GPU не нужен. Для быстрой проверки кода замените в первой ячейке строку с `FAST` на `FAST = True`: метрики тогда будут другими, потому что переборы сокращены.

Сиды зафиксированы: `SEED = 42`, для LSTM 0, 1 и 2.

Результаты в ноутбуке получены на Python 3.13: numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1, lightgbm 4.7.0, PyWavelets 1.10.0, matplotlib 3.11.2, torch 2.16.0.
