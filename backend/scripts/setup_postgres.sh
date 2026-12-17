#!/usr/bin/env bash
# One-time local setup: pgvector, a dedicated role, the dev and test databases.
# Needs sudo. Safe to re-run. Usage: ./scripts/setup_postgres.sh
set -euo pipefail

ENV_FILE="$(cd "$(dirname "$0")/.." && pwd)/.env"
URL=$(grep -m1 '^DATABASE_URL=' "$ENV_FILE" | cut -d= -f2-)
PASSWORD=$(sed -E 's#^[^:]+://[^:]+:([^@]+)@.*#\1#' <<<"$URL")
PORT=$(sed -E 's#.*@[^:/]+:([0-9]+)/.*#\1#' <<<"$URL")
VERSION=$(pg_lsclusters --no-header | awk -v p="$PORT" '$3 == p {print $1}')
[ -n "$VERSION" ] || { echo "No PostgreSQL cluster on port $PORT" >&2; exit 1; }

sudo apt-get install -y "postgresql-$VERSION-pgvector"

psql_admin() { sudo -u postgres psql -p "$PORT" -v ON_ERROR_STOP=1 -q "$@"; }

# The password goes over stdin so it never appears in the process list.
psql_admin <<SQL
SELECT 'CREATE ROLE enterprise_rag LOGIN'
 WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'enterprise_rag') \gexec
ALTER ROLE enterprise_rag PASSWORD '$PASSWORD';
SQL

for db in enterprise_rag enterprise_rag_test; do
  psql_admin <<SQL
SELECT 'CREATE DATABASE $db OWNER enterprise_rag'
 WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = '$db') \gexec
SQL
  psql_admin -d "$db" -c 'CREATE EXTENSION IF NOT EXISTS vector'
done
echo "PostgreSQL is ready on port $PORT."
