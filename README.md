# table of contents

- [запуск](#запуск)
- [архитектура](#архитектура)

## запуск

```
docker compose up
```

## архитектура

```bash
curl -sS http://localhost:8002/invocations \
  -H 'Content-Type: application/json' \
  -d '{"inputs": ["Отличная игра, рекомендую!"]}' | jq
```
