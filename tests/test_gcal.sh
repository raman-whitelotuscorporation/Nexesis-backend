#!/bin/bash
# Test Google Calendar OAuth auth URL and plugin_connections status.
# Run from project root: bash tests/test_gcal.sh

JWT=$(curl -s -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"sunilbkunkekar@gmail.com","password":"Apple@19"}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin).get('access_token',''))")

if [ -z "$JWT" ]; then echo "ERROR: Could not get JWT"; exit 1; fi

echo "=== Google Cal auth URL ==="
curl -s -o /dev/null -w "%{redirect_url}" \
  "http://localhost:8006/api/integrations-svc/google_cal/auth?token=$JWT"

echo ""
echo ""
echo "=== plugin_connections for google_cal ==="
docker exec postgres psql -U postgres -d nexesis -c \
  "SELECT plugin_name, is_active FROM plugin_connections WHERE user_id='d7130f25-5ba9-4e25-8be6-fc9054c1f292' AND plugin_name='google_cal';"

echo ""
echo "=== oauth_tokens for google_cal ==="
docker exec postgres psql -U postgres -d nexesis -c \
  "SELECT provider, LEFT(access_token_enc,20) as access_enc, refresh_token_enc IS NOT NULL as has_refresh, expires_at FROM oauth_tokens WHERE user_id='d7130f25-5ba9-4e25-8be6-fc9054c1f292' AND provider='google_cal';"

echo ""
echo "=== /status (per-user) ==="
curl -s "http://localhost:8006/api/integrations-svc/status" \
  -H "X-User-Id: d7130f25-5ba9-4e25-8be6-fc9054c1f292" \
  -H "X-Internal-Secret: change-me-internal-secret"
echo ""
