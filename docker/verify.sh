#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
if [ -n "$(docker compose ps -aq)" ]; then
    echo 'Run docker compose down before checking fresh healthcheck timings.' >&2
    exit 1
fi

event_log=$(mktemp)
# Capture startup transitions live so this check does not depend on event history.
docker events --filter type=container --filter event=start \
    --filter 'event=health_status: healthy' --format '{{json .}}' > "$event_log" &
events_pid=$!
trap 'kill "$events_pid" 2>/dev/null || true; wait "$events_pid" 2>/dev/null || true; rm -f "$event_log"' EXIT

docker compose up -d --wait --wait-timeout 120
containers=$(docker compose ps -q redis api consumer dashboard)

# Compose can see healthy state before the event listener receives the transition.
for attempt in 1 2 3 4 5; do
    healthy=0
    for container in $containers; do
        if grep -F "$container" "$event_log" | grep -q '"Action":"health_status: healthy"'; then
            healthy=$((healthy + 1))
        fi
    done
    [ "$healthy" -eq 4 ] && break
    sleep 1
done
{
    # Docker emits one container ID per line.
    # shellcheck disable=SC2086
    docker inspect --format '{{json .}}' $containers
    cat "$event_log"
} | docker compose exec -T api python -c "$(cat docker/check_packaging.py)"

for service in redis api consumer dashboard; do
    docker compose exec -T "$service" sh -ec '
        test "$(id -u)" -ne 0
        for tool in cc gcc g++ clang make cmake node npm pytest ruff; do
            if command -v "$tool" >/dev/null 2>&1; then
                echo "Unexpected build/test tool: $tool" >&2
                exit 1
            fi
        done
    '
done
docker compose exec -T dashboard sh -ec '
    test -f /opt/blip/site/index.html
    test -f /opt/blip/site/blip-mark.png
    unexpected=$(find /opt/blip/site -type f ! -path /opt/blip/site/index.html \
        ! -path /opt/blip/site/blip-mark.png ! -path "/opt/blip/site/assets/*.js" \
        ! -path "/opt/blip/site/assets/*.css")
    test -z "$unexpected"
'
echo 'Runtime users, tools, and static bundle inventory passed.'
