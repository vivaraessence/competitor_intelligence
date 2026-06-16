# Competitor Intelligence PostgreSQL App

## What to upload to GitHub / Hostinger
Upload all files in this folder:

- app.py
- requirements.txt
- Dockerfile
- docker-compose.yml
- .dockerignore
- README.md
- .env.example

Do not upload venv, __pycache__, or local .env files.

## Run with Docker Compose

```bash
docker compose up -d --build
```

Open:

```text
http://YOUR_SERVER_IP:8501
```

## Stop

```bash
docker compose down
```

## Logs

```bash
docker compose logs -f app
```

## Backup PostgreSQL

```bash
docker exec competitor_intel_postgres pg_dump -U appuser competitor_intel > competitor_intel_backup.sql
```
