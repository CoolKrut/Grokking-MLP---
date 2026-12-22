# Проект A2: Grokking в MLP и Фурье-структура весов

Воспроизведение и проверка статьи A. Gromov, *Grokking modular arithmetic* ([arXiv:2301.02679](https://arxiv.org/abs/2301.02679); код авторов [`d-doshi/Grokking`](https://github.com/d-doshi/Grokking)) в формате курса «Глубинное обучение» (MLRC/TMLR).

---

## 1. Структура репозитория

| Папка / файл | Содержимое |
| --- | --- |
| [`grokking_prereg/`](grokking_prereg/) | Чекпоинт 1 (не изменён): принятый `pre_registration.md`, лог и графики запуска «как есть» |
| [`src/`](src/) | Весь модельный код (3 файла): `model.py`, `metrics.py`, `train.py` |
| [`configs/`](configs/) | 3 YAML-конфига: `core.yaml` (ядро), `flaws.yaml` (H1–H3), `improvement.yaml` ($U = V$) |
| [`run.py`](run.py) | Запуск любого конфига с записью JSON и логов MLflow |
| [`make_results.py`](make_results.py) | Сборка всех 5 таблиц (`.csv/.md/.tex`) и 6 графиков (`.png/.pdf`) из `results/raw/` |
| [`results/`](results/) | Сырые JSON 159 запусков (`raw/`), 5 таблиц (`tables/`), 6 графиков (`figures/`) и база MLflow (`mlruns/`) |
| [`report/`](report/) | Итоговый отчёт PDF ([`Grokking_MLP_Report.pdf`](report/Grokking_MLP_Report.pdf)) и `report.tex` |
| [`DECISIONS.md`](DECISIONS.md) | Журнал решений и отклонений от `pre_registration.md` (`D-01`…`D-04`) |

---

## 2. Установка окружения и проверки

Проверено на Python 3.13 (macOS Apple M3 Pro, MPS/CPU); `run.py` также работает на Linux / Google Colab T4 (`--device auto` сам выбирает `cuda` → `mps` → `cpu`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Проверка конфигов без запуска обучения
.venv/bin/python run.py --config configs/core.yaml --dry-run
```

Просмотр логов всех 159 запусков в **MLflow**:
```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///results/mlruns/mlflow.db
```

---

## 3. Воспроизведение таблиц, графиков и отчёта

Сырые JSON всех 159 запусков сохранены в `results/raw/`, поэтому пересобрать все таблицы и графики можно одной командой за ~5 секунд:

```bash
.venv/bin/python make_results.py
```

Для полного повторного обучения с нуля (на Colab T4 укажите `--device cuda --workers 1`):

| Серия и таблицы отчёта | Команда запуска | Запусков | Факт (M3 Pro) | Оценка (T4) |
| --- | --- | :---: | :---: | :---: |
| **Ядро** (Табл. 1, Рис. 1–3) | `.venv/bin/python run.py --config configs/core.yaml --device auto --workers 1` | 45 | 16.1 мин | ~9 мин |
| **Недочёты H1–H3** (Табл. 2–4, Рис. 4–5) | `.venv/bin/python run.py --config configs/flaws.yaml --device auto --workers 1` | 51 | 21.4 мин | ~12 мин |
| **Улучшение $U = V$** (Табл. 5, Рис. 6) | `.venv/bin/python run.py --config configs/improvement.yaml --device auto --workers 1` | 63 | 14.1 мин | ~7 мин |
| **Итого** | Все 3 конфига (3 полных сида) | **159** | **~51.6 мин** | **~28 мин** |

Сборка PDF-отчёта (`report/Grokking_MLP_Report.pdf`):
```bash
cd report && latexmk -pdf -interaction=nonstopmode -jobname=Grokking_MLP_Report report.tex
```

---

## 4. Коротко об итогах

1. **Ядро статьи:** на всех 3 сидах чистый GD без регуляризации достигает `100%` точности на тесте, фазы (Fig. 3), 1-гармоническое сжатие (`100.00%`), малые ширины (Fig. 4b, 5/5) и окно роста `IPR` (Fig. 5, 3/3) полностью прошли критерии pre-registration. Не пройден один строгий порог: задержка $t_{\text{grok}}/t_{\text{mem}}$ в формулах статьи составила `1.26 < 1.5` (в реализации кода — `1.90 ≥ 1.5`).
2. **Расхождения статьи и кода (H1):** в статье `IPR` считается через `fft` (потолок `0.5`), а в ноутбуке авторов — через `rfft` (потолок `1.0`), что объясняет `0.75` на чекпоинте 1. В параметризации статьи настройки `AdamW` из кода (`lr=1e-3, wd=1`) ломают обучение (`test = 0.61%`), а для GD нужен шаг `lr = 1e5`.
3. **Устойчивость и несимметричные операции (H2, H3):** рост масштаба инициализации $s \in \{0.25, 1.0, 4.0\}$ замедляет гроккинг в 4.1 раза (`313 → 1280`), а по ширине $N$ минимум времени гроккинга приходится на `256` (`353` эпохи) с резким ростом при `1024` (`4953`). Несимметричные `(n-m)` и `(n+3m)` учатся с той же скоростью, и для `(n+3m)` все сильные нейроны ложатся точно на кривую $3\omega \bmod 97$.
4. **Улучшение $U = V$:** на стандартном сплите связывание снижает порог данных с `0.25` до `0.15` (`test_acc_strict = 99.58%`) и ускоряет гроккинг при `α = 0.25` в 30.7 раза. Однако проверка на симметризованном сплите показала, что весь выигрыш даёт удвоение покрытия уникальных пар. На контрольном вычитании `(n-m)` сеть $U = V$ не различает знак разности и выдаёт `50.7%` на новых парах.
