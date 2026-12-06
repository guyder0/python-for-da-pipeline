wip

# table of contents

- [overview](#overview)
- 

## overview

```
docker compose up
```

create containers:

- postres: database for data warehouse, mlflow and airflow logs
- mlflow, airflow: no comments
- collector: server (fastapi) with /collect endpoint, which collect data by `https://hn.algolia.com/api` api
- model: server (fastapi) with /predict endpoint

## architecture
