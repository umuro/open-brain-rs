#!/usr/bin/env bash
# Undo scripts/cutover-local-embed.sh: run the Gemini image on 3737 against the
# untouched `open_brain` collection again. PREPARED, NOT RUN.
#
#  1. export memories that exist only in open_brain_local (stored after cutover)
#  2. put the :gemini-backup image back as the compose image and start it
#  3. with --restore-new, store those memories again through /store
#     (this sends their text to Gemini; without the flag they stay in the JSON file)
# open_brain_local is left in place; drop it by hand when sure.
#
# Usage: scripts/undo-local-embed.sh --yes [--restore-new]
set -euo pipefail
MAIN_DIR=${MAIN_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
NEW_COLL=${QDRANT_COLLECTION_LOCAL:-open_brain_local}
OUT=${OUT:-./new-since-cutover.json}
QREST=http://localhost:6333

[ "${1:-}" = "--yes" ] || { echo "refusing without --yes"; exit 64; }
RESTORE=${2:-}
say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
docker image inspect open-brain-rs-open-brain:gemini-backup >/dev/null
grep -q "^GEMINI_API_KEY=." "$MAIN_DIR/.env" 2>/dev/null || { echo "MAIN_DIR=$MAIN_DIR has no .env with GEMINI_API_KEY; set MAIN_DIR to the live checkout"; exit 1; }

say "1 export memories only in $NEW_COLL -> $OUT"
python3 - "$QREST" "$NEW_COLL" "$OUT" <<'EOF'
import json, sys, urllib.request
base, new, out = sys.argv[1:]
def ids(coll, payload):
    res, off = {}, None
    while True:
        b = {"limit": 500, "with_payload": payload, "with_vector": False}
        if off is not None: b["offset"] = off
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            f"{base}/collections/{coll}/points/scroll", json.dumps(b).encode(),
            {"content-type": "application/json"})))["result"]
        res.update({p["id"]: p.get("payload") for p in r["points"]})
        off = r.get("next_page_offset")
        if off is None: return res
old, nw = ids("open_brain", False), ids(new, True)
extra = [{"id": k, **v} for k, v in nw.items() if k not in old]
json.dump(extra, open(out, "w"), indent=1)
print(len(extra), "memories only in", new)
EOF

say "2 start the Gemini image"
docker rm -f open-brain-rs-open-brain-1 >/dev/null 2>&1 || true
docker tag open-brain-rs-open-brain:gemini-backup open-brain-rs-open-brain:latest
docker compose -p open-brain-rs -f "$MAIN_DIR/docker-compose.yml" up -d --no-build open-brain
for _ in $(seq 60); do curl -sf http://localhost:3737/health >/dev/null && break; sleep 2; done
curl -sf http://localhost:3737/health >/dev/null

if [ "$RESTORE" = "--restore-new" ]; then
  say "3 store new memories again (via Gemini)"
  python3 - "$OUT" <<'EOF'
import json, sys, urllib.request
for m in json.load(open(sys.argv[1])):
    body = {k: m.get(k) for k in ("content", "topics", "people", "source", "importance")}
    body["type"] = m.get("type")
    urllib.request.urlopen(urllib.request.Request("http://localhost:3737/store",
        json.dumps(body).encode(), {"content-type": "application/json"}))
print("re-stored")
EOF
fi
say "done: 3737 back on Gemini + open_brain"
