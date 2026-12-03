#!/bin/sh
set -eu
export BLIP_API_BASE_URL="${BLIP_API_BASE_URL:-http://api:8000}"
envsubst '${BLIP_API_BASE_URL}' < /etc/blip/nginx.conf.template > /tmp/blip-nginx.conf
exec nginx -c /tmp/blip-nginx.conf -g 'daemon off;'
