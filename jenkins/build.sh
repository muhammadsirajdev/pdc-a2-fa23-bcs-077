#!/usr/bin/env bash
# Jenkins "Execute shell" step for pdc-a2-fa23-bcs-077 (FA23-BCS-077).
# New data batch pushed -> upload to Kaggle -> retrain on GPU T4 x2 -> gate on accuracy -> build/push/deploy.
# Credentials (Jenkins Credentials, bound as env vars): KAGGLE_API_TOKEN, DOCKERHUB_USER, DOCKERHUB_TOKEN
set -euo pipefail

KUSER=sirajkazim
BATCH_DS=$KUSER/fa23-bcs-077-batches
CKPT_DS=$KUSER/fa23-bcs-077-checkpoint
KERNEL=$KUSER/fa23-bcs-077-train
IMAGE=sirajkazim/fa23-bcs-077-food101
CONTAINER=food101
PORT=8000
APP_URL=${APP_URL:-http://localhost:$PORT}
KAGGLE_TIMEOUT_MIN=40       # limit for the Kaggle run once it is running
KAGGLE_QUEUE_MAX_MIN=35     # if Kaggle has not started the run by then: no new model -> "model rejected"
WORK="${WORKSPACE:-$PWD}/.build"

banner() { echo; echo "==================== $* ===================="; }

# wait until a Kaggle dataset has a version > $2 and status "ready"
wait_dataset_ready() {
  local ds=$1 old=$2 deadline=$(( $(date +%s) + 900 )) st
  while :; do
    st=$(kaggle datasets status "$ds" --format json 2>/dev/null | tail -1 || true)
    echo "  $(date +%T) $ds: $st"
    if [ "$(echo "$st" | jq -r '.status // empty' 2>/dev/null)" = "ready" ] && \
       [ "$(echo "$st" | jq -r '.current_version_number // 0' 2>/dev/null)" -gt "$old" ]; then return 0; fi
    [ "$(date +%s)" -lt "$deadline" ] || { echo "dataset $ds not ready after 15 min"; return 1; }
    sleep 15
  done
}
ds_version() { kaggle datasets status "$1" --format json 2>/dev/null | tail -1 | jq -r '.current_version_number // 0'; }

# -------------------------------------------------------------------------------------------- (1) new batch?
banner "1/6 Find the batch file added or changed by the latest commit"
git log -1 --format='commit %h  %an  %s'
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '^data/[^/]+\.csv$' | tail -1 || true)
if [ -z "$BATCH_FILE" ]; then
  echo "No new or changed data/*.csv in the latest commit -> nothing to retrain. Done."
  exit 0
fi
BATCH=$(basename "$BATCH_FILE" .csv)
HEADER=$(head -1 "$BATCH_FILE" | tr -d '\r\357\273\277')
[ "$HEADER" = "image_id,label" ] || { echo "bad header in $BATCH_FILE: '$HEADER' (expected image_id,label)"; exit 1; }
echo "batch: $BATCH_FILE  ($(( $(grep -c . "$BATCH_FILE") - 1 )) rows)"

banner "1/6 Upload $BATCH as a new version of $BATCH_DS"
rm -rf "$WORK"; mkdir -p "$WORK/batch" "$WORK/out" "$WORK/ckpt"
cp "$BATCH_FILE" "$WORK/batch/"
printf '{"build": %s, "batch": "%s"}\n' "$BUILD_NUMBER" "$BATCH" > "$WORK/batch/run.json"
printf '{"title": "fa23-bcs-077-batches", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$BATCH_DS" > "$WORK/batch/dataset-metadata.json"
OLD=$(ds_version "$BATCH_DS")
kaggle datasets version -p "$WORK/batch" -m "Jenkins build $BUILD_NUMBER: $BATCH"
wait_dataset_ready "$BATCH_DS" "$OLD"

# -------------------------------------------------------------------------------------------- (2) retrain
banner "2/6 Start retraining on Kaggle (GPU T4 x2)"
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# -------------------------------------------------------------------------------------------- (3) poll
banner "3/6 Wait for the Kaggle run (timeout ${KAGGLE_TIMEOUT_MIN} min of running, after up to ${KAGGLE_QUEUE_MAX_MIN} min in Kaggle's GPU queue)"
# The 40-minute limit applies to the run itself. Time spent waiting in Kaggle's shared GPU queue is
# counted separately: a congested queue is not a failure of the run. If Kaggle has not started the run
# after KAGGLE_QUEUE_MAX_MIN, no new model exists, so nothing can be better than the running one: the
# build changes nothing and reports "model rejected" (keeps the whole build inside a 60-minute window).
START=$(date +%s); DEADLINE=$(( START + (KAGGLE_QUEUE_MAX_MIN + KAGGLE_TIMEOUT_MIN) * 60 )); SEEN_ACTIVE=0; RUN_START=""
while :; do
  ST=$(kaggle kernels status "$KERNEL" 2>&1 | tail -1 || true)
  echo "  $(date +%T) [$(( ($(date +%s) - START) / 60 )) min] $ST"
  case "${ST,,}" in
    *"cannot access"*|*"not found"*|*"permission"*|*"404"*)       # notebook missing or API error
      MISSING=$(( ${MISSING:-0} + 1 ))
      [ "$MISSING" -lt 6 ] || { echo "Kaggle notebook $KERNEL is not accessible (deleted?) -- failing the build"; exit 1; } ;;
    *queued*) SEEN_ACTIVE=1; MISSING=0
      [ $(( $(date +%s) - START )) -lt $(( KAGGLE_QUEUE_MAX_MIN * 60 )) ] || \
        { echo "Kaggle did not start the run within ${KAGGLE_QUEUE_MAX_MIN} min (no free GPU in Kaggle's queue)."
          echo "No new model was produced, so the running model stays: nothing is deployed."
          echo "model rejected"; exit 0; } ;;
    *running*) SEEN_ACTIVE=1; MISSING=0
      if [ -z "$RUN_START" ]; then
        RUN_START=$(date +%s); DEADLINE=$(( RUN_START + KAGGLE_TIMEOUT_MIN * 60 ))
        echo "  Kaggle run started after $(( (RUN_START - START) / 60 )) min in the queue; ${KAGGLE_TIMEOUT_MIN}-min timeout starts now"
      fi ;;
    *complete*) if [ $SEEN_ACTIVE = 1 ] || [ $(( $(date +%s) - START )) -gt 120 ]; then break; fi ;;
    *error*|*cancel*)
      echo "Kaggle run failed -- last lines of the kernel log:"
      kaggle kernels output "$KERNEL" -p "$WORK/out" -o -q >/dev/null 2>&1 || true
      tail -c 3000 "$WORK"/out/*.log 2>/dev/null || true
      exit 1 ;;
  esac
  [ "$(date +%s)" -lt "$DEADLINE" ] || { echo "Kaggle run did not finish in ${KAGGLE_TIMEOUT_MIN} min"; exit 1; }
  sleep 30
done
echo "Kaggle run finished: $(( ($(date +%s) - ${RUN_START:-$START}) / 60 )) min running, $(( ($(date +%s) - START) / 60 )) min in total"

# -------------------------------------------------------------------------------------------- (4) download
banner "4/6 Download model.pt and metrics.json"
kaggle kernels output "$KERNEL" -p "$WORK/out" -o
[ -s "$WORK/out/model.pt" ] && [ -s "$WORK/out/metrics.json" ] || { echo "model.pt / metrics.json missing in kernel output"; exit 1; }
cat "$WORK/out/metrics.json"; echo
grep -hE 'GPU count|epoch [0-9]+/|test top-1|RETRAIN' "$WORK"/out/*.log 2>/dev/null | sed 's/\\n/\n/g' | tail -12 || true
[ "$(jq -r .trained_on_batch "$WORK/out/metrics.json")" = "$BATCH" ] && \
[ "$(jq -r .model_version "$WORK/out/metrics.json")" = "build-$BUILD_NUMBER" ] || \
  { echo "kernel output does not belong to this build (stale output?)"; exit 1; }

# -------------------------------------------------------------------------------------------- (5) gate
banner "5/6 Gate: new accuracy vs. the running app"
NEW=$(jq -r .accuracy "$WORK/out/metrics.json")
CUR=$(curl -s --max-time 10 "$APP_URL/accuracy" | jq -r '.accuracy // empty' 2>/dev/null || true)
[ -n "$CUR" ] || { echo "app at $APP_URL is not answering -> current accuracy = 0"; CUR=0; }
echo "new accuracy = $NEW   running app accuracy = $CUR"
if ! python3 -c "import sys; sys.exit(0 if float('$NEW') > float('$CUR') else 1)"; then
  echo "new model is not better ($NEW <= $CUR); nothing is deployed"
  echo "model rejected"
  exit 0
fi

# -------------------------------------------------------------------------------------------- (6) deploy
banner "6/6 Deploy: checkpoint, docker build/push, replace container"
cp "$WORK/out/model.pt" "$WORK/out/metrics.json" "$WORK/ckpt/"
printf '{"title": "fa23-bcs-077-checkpoint", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$CKPT_DS" > "$WORK/ckpt/dataset-metadata.json"
OLD=$(ds_version "$CKPT_DS")
kaggle datasets version -p "$WORK/ckpt" -m "Jenkins build $BUILD_NUMBER: $BATCH acc=$NEW"
wait_dataset_ready "$CKPT_DS" "$OLD"

mkdir -p app/model && cp "$WORK/out/model.pt" "$WORK/out/metrics.json" app/model/
docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push "$IMAGE:build-$BUILD_NUMBER"
docker push "$IMAGE:latest"
docker logout >/dev/null

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker run -d --restart always --name "$CONTAINER" -p "$PORT:8000" "$IMAGE:latest"
for i in $(seq 1 60); do curl -sf --max-time 3 "$APP_URL/health" >/dev/null && break; sleep 2; done
echo "app now reports: $(curl -s --max-time 10 "$APP_URL/accuracy")"
echo "model deployed"
