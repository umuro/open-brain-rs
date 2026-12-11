#!/usr/bin/env bash
# Switch the running Open Brain (port 3737) from Gemini to the local embedder.
# PREPARED, NOT RUN. Needs Umur's yes. Undo: scripts/undo-local-embed.sh.
#
# What it does, in order (stops at the first failure):
#  1. preflight: live server healthy, model cached, branch image builds
#  2. fresh Qdrant snapshot of `open_brain`, downloaded and checksum-checked
#  3. tag the running image as :gemini-backup (undo uses it)
#  4. stop open-brain (Qdrant keeps running; brain is down for the re-embed, ~3-8 min)
#  5. re-embed every memory from `open_brain` into a NEW collection `open_brain_local`
#     (the old collection is only read)
#  6. start open-brain from the branch image with the local override; check count + recall
#
# Usage: scripts/cutover-local-embed.sh [--yes]
set -euo pipefail

BRANCH_DIR=$(cd "$(dirname "$0")/.." && pwd)
MAIN_DIR=${MAIN_DIR:-$BRANCH_DIR}   # checkout whose docker-compose.yml + .env run today
MODEL=${LOCAL_EMBED_MODEL:-NomicEmbedTextV15}
NEW_COLL=${QDRANT_COLLECTION_LOCAL:-open_brain_local}
CACHE=${FASTEMBED_HOST_CACHE:-$HOME/.cache/open-brain-fastembed}
SNAPDIR=${SNAPDIR:?set SNAPDIR to a private directory for the safety snapshot}
QREST=http://localhost:6333
QGRPC=http://localhost:6334
COMPOSE=(docker compose -p open-brain-rs -f "$MAIN_DIR/docker-compose.yml" -f "$BRANCH_DIR/docker-compose.local-embed.yml")
export LOCAL_EMBED_MODEL=$MODEL QDRANT_COLLECTION_LOCAL=$NEW_COLL FASTEMBED_HOST_CACHE=$CACHE

[ "${1:-}" = "--yes" ] || { echo "refusing without --yes (this changes the live Open Brain)"; exit 64; }
say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
count() { curl -sf -X POST "$QREST/collections/$1/points/count" -H 'content-type: application/json' -d '{"exact":true}' |
  python3 -c 'import json,sys;print(json.load(sys.stdin)["result"]["count"])'; }

say "1 preflight"
curl -sf http://localhost:3737/health >/dev/null
OLD_COUNT=$(count open_brain)
curl -sf "$QREST/collections/$NEW_COLL" >/dev/null && { echo "collection $NEW_COLL already exists; drop it first"; exit 1; }
[ -d "$CACHE" ] && [ -n "$(ls -A "$CACHE")" ] || { echo "model cache $CACHE empty"; exit 1; }
(cd "$BRANCH_DIR" && cargo build --release --bin reindex)
docker build -t open-brain-rs-open-brain:local-embed "$BRANCH_DIR"

say "2 snapshot ($OLD_COUNT points)"
mkdir -p "$SNAPDIR"
SNAP=$(curl -sf -X POST "$QREST/collections/open_brain/snapshots?wait=true")
NAME=$(python3 -c 'import json,sys;print(json.load(sys.stdin)["result"]["name"])' <<<"$SNAP")
SUM=$(python3 -c 'import json,sys;print(json.load(sys.stdin)["result"]["checksum"])' <<<"$SNAP")
curl -sf -o "$SNAPDIR/$NAME" "$QREST/collections/open_brain/snapshots/$NAME"
echo "$SUM  $SNAPDIR/$NAME" | sha256sum -c -

say "3 keep the Gemini image for undo"
docker tag "$(docker inspect -f '{{.Image}}' open-brain-rs-open-brain-1)" open-brain-rs-open-brain:gemini-backup

say "4 stop open-brain"
docker stop open-brain-rs-open-brain-1 >/dev/null

say "5 re-embed into $NEW_COLL with $MODEL"
if ! env -i PATH="$PATH" HOME="$HOME" EMBED_PROVIDER=local LOCAL_EMBED_MODEL="$MODEL" \
    FASTEMBED_CACHE_DIR="$CACHE" EMBED_THREADS=16 SOURCE_QDRANT_URL=$QGRPC \
    QDRANT_URL=$QGRPC QDRANT_COLLECTION="$NEW_COLL" "$BRANCH_DIR/target/release/reindex"; then
  say "re-embed failed; starting the old server again"
  docker start open-brain-rs-open-brain-1 >/dev/null
  exit 1
fi

say "6 start local-embed server"
docker rm open-brain-rs-open-brain-1 >/dev/null
"${COMPOSE[@]}" up -d --no-build open-brain
for _ in $(seq 60); do curl -sf http://localhost:3737/health >/dev/null && break; sleep 2; done
NEW_COUNT=$(count "$NEW_COLL")
[ "$NEW_COUNT" = "$OLD_COUNT" ] || { echo "count mismatch old=$OLD_COUNT new=$NEW_COUNT; run undo"; exit 1; }
curl -sf -X POST http://localhost:3737/recall -H 'content-type: application/json' \
  -d '{"query":"closure capture rules in Rust","limit":3}' | python3 -c 'import json,sys;r=json.load(sys.stdin);assert isinstance(r,list) and r,r;print("recall ok:",r[0]["content"][:80])'
say "done: 3737 serves $NEW_COLL ($NEW_COUNT points, $MODEL); old collection open_brain untouched"
