#!/bin/bash
# Nexesis — MCP Server Test Script
# Spec: "Use MCP Inspector to list and call tools directly"
# Usage: ./plugin/test_mcp.sh

set -e

MCP_URL="${MCP_URL:-http://localhost:8006/mcp}"

echo "================================================"
echo " Nexesis — MCP Server Test"
echo " Endpoint: $MCP_URL"
echo "================================================"
echo ""

# ── 1. Health check ───────────────────────────────────────────────────────────
echo "[ 1/5 ] Health check..."
curl -sf "$MCP_URL/health" | python3 -m json.tool || {
  echo "ERROR: MCP server not reachable at $MCP_URL"
  echo "Start the integrations service first: docker compose up integrations"
  exit 1
}
echo ""

# ── 2. Initialize ─────────────────────────────────────────────────────────────
echo "[ 2/5 ] Initialize..."
curl -sf -X POST "$MCP_URL" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","clientInfo":{"name":"test","version":"1.0"}}}' \
  | python3 -m json.tool
echo ""

# ── 3. List tools ─────────────────────────────────────────────────────────────
echo "[ 3/5 ] List tools..."
TOOLS=$(curl -sf -X POST "$MCP_URL" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}')
echo "$TOOLS" | python3 -m json.tool
TOOL_COUNT=$(echo "$TOOLS" | python3 -c "import sys,json; d=json.load(sys.stdin); print(len(d['result']['tools']))")
echo "  → $TOOL_COUNT tools discovered"
echo ""

# ── 4. Call a READ tool (no auth required) ────────────────────────────────────
echo "[ 4/5 ] Call get_current_datetime (READ, no auth)..."
curl -sf -X POST "$MCP_URL" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_current_datetime","arguments":{}}}' \
  | python3 -m json.tool
echo ""

# ── 5. Call calculate ─────────────────────────────────────────────────────────
echo "[ 5/5 ] Call calculate..."
curl -sf -X POST "$MCP_URL" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"calculate","arguments":{"expression":"15 * 8 + 12"}}}' \
  | python3 -m json.tool
echo ""

echo "================================================"
echo " Basic MCP tests passed."
echo ""
echo " To run full inspection with MCP Inspector:"
echo "   npx @modelcontextprotocol/inspector@latest"
echo "   → Enter URL: $MCP_URL"
echo ""
echo " To test with ngrok tunnel (no public endpoint needed):"
echo "   ngrok http 8006"
echo "   → Use the https URL as your MCP server URL"
echo "================================================"
