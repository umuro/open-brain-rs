#!/usr/bin/env bash
# Proves the local embedder works with no network at all.
# Runs the ignored test `local_model_embeds_offline` inside a network namespace
# that has only a loopback interface. Two controls make the result mean something:
# the same probe reaches huggingface.co outside, and fails inside the namespace.
#
# Namespace: `unshare -rn` when the kernel allows unprivileged user namespaces;
# otherwise `docker run --network none` on an image with the host's glibc
# (Ubuntu 24.04 AppArmor blocks unprivileged user namespaces by default).
#
# Usage: scripts/offline-proof.sh [MODEL]   (model files must already be cached)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:-${LOCAL_EMBED_MODEL:-NomicEmbedTextV15}}
CACHE=${FASTEMBED_CACHE_DIR:-$HOME/.cache/open-brain-fastembed}
IMAGE=${PROOF_IMAGE:-ubuntu:24.04}

TEST_BIN=$(cargo test --release --no-run --bin open-brain --message-format=json 2>/dev/null |
  python3 -I -c 'import json,sys
for l in sys.stdin:
    m=json.loads(l)
    if m.get("reason")=="compiler-artifact" and m.get("executable") and m["target"]["name"]=="open-brain" and m["profile"]["test"]:
        print(m["executable"])' | tail -1)
[ -x "$TEST_BIN" ] || { echo "test binary not found" >&2; exit 2; }

if unshare -rn true 2>/dev/null; then
  NS="unshare -rn"
  in_ns() { unshare -rn env "$@"; }
else
  NS="docker run --network none ($IMAGE)"
  in_ns() {
    docker run --rm --network none --user "$(id -u):$(id -g)" \
      -v "$TEST_BIN:/proof/test:ro" -v "$CACHE:/proof/models:ro" "$IMAGE" env "$@"
  }
  TEST_PATH=/proof/test CACHE_PATH=/proof/models
fi
TEST_PATH=${TEST_PATH:-$TEST_BIN} CACHE_PATH=${CACHE_PATH:-$CACHE}
echo "namespace: $NS"

probe='exec 3<>/dev/tcp/huggingface.co/443 && echo connected'
echo "== control 1: outside, huggingface.co:443 is reachable"
timeout 10 bash -c "$probe" || { echo "FAIL: no network outside; control void" >&2; exit 2; }
echo "== control 2: the namespace starts, and the same probe fails inside it"
in_ns PROBE="$probe" bash -c 'echo started; ls /sys/class/net; bash -c "$PROBE" 2>&1 || echo "not reachable"' |
  tee /dev/stderr | grep -q '^not reachable$' || { echo "FAIL: network inside, or namespace did not start" >&2; exit 1; }

echo "== embed with $MODEL inside the namespace"
in_ns LOCAL_EMBED_MODEL="$MODEL" FASTEMBED_CACHE_DIR="$CACHE_PATH" \
  "$TEST_PATH" --ignored --exact embed::tests::local_model_embeds_offline
