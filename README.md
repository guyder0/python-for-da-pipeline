# table of contents

- [о чем проект](#о-чем-проект)
- [запуск](#запуск)
- [архитектура airflow](#архитектура-airflow)
- [контейнер collector](#контейнер-collector)
- [контейнер postgres](#контейнер-postgres)
- [контейнер mlflow](#контейнер-mlflow)

## о чем проект

классификация обзоров из топ 15 игр стим на положительный/отрицательный; в данный момент решается с помощью tf-idf + catboost; в коде есть наработки на ru-bert, но процессе написания я понял что на cpu это невозможно тренировать, а нормально докер на cuda поднять это невыносимая морока (in my opinion)

## запуск

```
docker compose up
```

каждые 5 минут будет стартовать пайплайн; полезные команды после запуска (если не менять ничего в .env):

```bash
curl -sS 'http://localhost:8000/collect_json?top=3&n=1' | jq
```

чтобы получить несколько свежих отзывов стим (их можно использовать для теста модели например)

```bash
curl -sS http://localhost:8002/invocations \
  -H 'Content-Type: application/json' \
  -d '{"inputs": ["Отличная игра, рекомендую!"]}' | jq
```

когда первый пайплайн пройдет так можно общаться с задеплойенной моделью;

если не менять ничего из .env, то к разным ui можно обращаться следующим образом:

```
localhost:8001 - ui mlflow
localhost:8003 - ui airflow
```

если надо поменять параметры в .env; из полезного:

- COLLECTOR_HTTP_PORT=8000 порт по которому можно будет стучаться в collector; например так (если оставить порт 8000)
- MLFLOW_HTTP_PORT=8001 по этому порту можно выйти в ui mlflow
- MLFLOW_API_HTTP_PORT=8002 по этому порту можно будет затем обращаться к модели (когда хоть один пайплайн завершится), например
- AIRFLOW_HTTP_PORT=8003 по этому порту ui airflow
- AIRFLOW_ADMIN_USER="admin" и AIRFLOW_ADMIN_PASSWORD="ufEzfbDTchtwyePP" это логинится в ui airflow

## архитектура airflow

контейтер airflow запускает следующий пайплайн:

- обращение к endpoint-у /collect http сервера в контейнере collector: он собирает последние 500 положительных и отрицательных отзывов из топ 15 игр стим (по кол-ву обзоров) и грузит их в контейнер postgres в бд datawarehouse; при этом для каждой игры проверяет чтоб грузить только отзывы которые он еще не сохранял
- обращение к endpoint-у /experiments/catboost сервера в контейнере mlflow: там запускается эксперимент обучения tf-idf + catboost на 10 trial с optuna; лучшая моделька получит алиас last, модельки называются reviews_tfidf_catboost
- к тому же контейнеру стучимся на endpoint /replace_best который смотрит какие результаты у модельки с алиасом best, и если last лучше best то заменяет её и поднимает у себя средствами mlflow http сервер модельки

## контейнер collector

2 эндпоинта:

```python
@app.post("/collect")
async def collect(top: int = 15, n: int = 500):
    ...
```

собирает из топ top игр по n положительных и отрицательных отзывов и сохраняет их в бд (для каждой игры еще смотрит на то какой самый новый отзыв уже сохранен, и отзывы старее не сохраняет, чтоб не генерировать дублей)

```python
@app.get("/collect_json")
@app.post("/collect_json")
async def collect_json(top: int = 3, n: int = 1):
    ...
```

то же самое что и /collect, но игнорирует бд и просто json возвращает по такому же принципу обзоры, вообще написан чтоб можно было если что протестировать best модель руками

## контейнер postgres

просто postgres с 3 бд:

- datawarehouse с таблицей reviews: там складируются данные  для обучения моделей
- mlflow
- airflow соотвественно для mlflow и airflow бдшки

## контейнер mlflow

эндпоинты:

```python
@app.post("/experiment/catboost")
def experiment_catboost(n_trials: int = 10):
    ...
```

запуск catboost экспериментов

```python
@app.post("/experiment/rubert")
def experiment_rubert(n_trials: int = 5, max_length: int = 128):
    ...
```

запуск rubert экспериментов, но не используется (хотя вообще работает, просто на cpu займет вечность)

```python
@app.post("/replace_best")
async def replace_best():
    ...
```

заменяет модель с алиасом best на last, если last круче по сохраненным в истории метрикам, а также поднимает её как сервер (либо перезапускает сервер если модель поменялась)

```python
@app.post("/invocations")
async def invocations(request: Request):
    ...
```

пробрасывает эндпоинт /invocations к модели (т.к. я сделал так, чтоб моделька слушала localhost внутри докера, чтоб не плодить кучу портов, пускай всё внешнее идет через тот же порт)
