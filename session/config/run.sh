#!/usr/bin/env bash
set -e
# Do not let dependent services treat this container as ready while a migration
# is still running (the container healthcheck waits for this marker).
rm -f /tmp/session-migrations-complete

echo "Running Alembic migrations..."
/opt/app/.venv/bin/alembic -c /opt/app/alembic.ini upgrade head
: > /tmp/session-migrations-complete
echo "Migrations complete. Starting server..."
exec /opt/app/.venv/bin/python -m package.app.main
