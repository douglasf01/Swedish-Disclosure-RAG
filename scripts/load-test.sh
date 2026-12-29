#!/usr/bin/env bash
# Load-test the web service on Cloud Run with a stand-in for the language model, so that
# the service is measured and no tokens are spent (see evals/load.py).
#
# Builds the image from the working tree and deploys it as two test services, one per
# design. They require login and have the live service's size, service account, bucket
# and trade table. Runs the ramp and the spike against each from this machine, writes
# results/load-cloud-*.json, and deletes the services and the image again, also when a
# step fails. The live service is not touched.
# Usage: scripts/load-test.sh <project-id> [region]
# DESIGNS and PATTERNS narrow a run, for example DESIGNS=single:1.8 PATTERNS=ramp.
set -euo pipefail

PROJECT="${1:?usage: scripts/load-test.sh <project-id> [region]}"
REGION="${2:-europe-north1}"
PYTHON="${PYTHON:-uv run python}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/disclosures/load:$(date +%Y%m%d-%H%M%S)"
run() { gcloud run "$@" --project "$PROJECT" --region "$REGION"; }

cleanup() {
  for design in single multi; do
    run services delete "disclosures-load-${design}" --quiet 2>/dev/null || true
  done
  gcloud artifacts docker images delete "$IMAGE" --project "$PROJECT" --delete-tags --quiet \
    2>/dev/null || true
}
trap cleanup EXIT

gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
docker build -t disclosures-load-base .
docker build -f evals/Dockerfile.load --build-arg BASE=disclosures-load-base -t "$IMAGE" evals
docker push "$IMAGE"

# The live service's service account and settings, without its daily question limit.
ACCOUNT=$(run services describe disclosures-api \
  --format 'value(spec.template.spec.serviceAccountName)')
SETTINGS=$(run services describe disclosures-api --format json | python3 -c '
import json, sys
env = json.load(sys.stdin)["spec"]["template"]["spec"]["containers"][0]["env"]
print(",".join("%s=%s" % (e["name"], e["value"]) for e in env if e["name"] != "DAILY_QUESTION_CAP"))')

# The stand-in waits this long per model call, which gives each design the answer time
# it has with the real model.
for pair in ${DESIGNS:-single:1.8 multi:1.4}; do
  design="${pair%%:*}"
  seconds="${pair##*:}"
  name="disclosures-load-${design}"
  run deploy "$name" --image "$IMAGE" --no-allow-unauthenticated --service-account "$ACCOUNT" \
    --concurrency 8 --cpu 1 --memory 4Gi --min-instances 1 --max-instances 1 --timeout 120 \
    --cpu-boost --cpu-throttling \
    --set-env-vars "${SETTINGS},ARCHITECTURE=${design},STAND_IN_SECONDS=${seconds}"
  url=$(run services describe "$name" --format 'value(status.url)')
  LOAD_TOKEN=$(gcloud auth print-identity-token)
  export LOAD_TOKEN
  # The first question builds the assistant, so it is asked before the clock starts.
  curl -sf -o /dev/null -H "Authorization: Bearer ${LOAD_TOKEN}" \
    -H 'content-type: application/json' -d '{"question": "Vad var omsättningen?"}' "${url}/ask"
  for pattern in ${PATTERNS:-ramp spike}; do
    $PYTHON -m evals.load --url "$url" --pattern "$pattern" --name "cloud-${pattern}-${design}"
  done
done
