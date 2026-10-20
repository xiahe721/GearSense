# Migrations

Alembic owns the production schema. Run from `platform/backend`:

```bash
alembic upgrade head
```

Local development keeps SQLite convenient by creating missing tables on startup.
Production startup runs `alembic upgrade head` before serving requests.
