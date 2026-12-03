FROM node:24.16.0-bookworm-slim AS build
WORKDIR /src/dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/index.html dashboard/vite.config.js ./
COPY dashboard/src/ ./src/
COPY dashboard/public/ ./public/
COPY docker/dashboard-proxy.mjs /src/docker/dashboard-proxy.mjs
ARG BLIP_API_BASE_URL=http://api:8000
RUN BLIP_API_BASE_URL="$BLIP_API_BASE_URL" npm run build \
    && node /src/docker/dashboard-proxy.mjs > /src/allowed-api.conf

FROM build AS tests
COPY dashboard/tests/ ./tests/
COPY api/data/evaluation.json /src/api/data/evaluation.json
CMD ["npm", "test"]

FROM nginxinc/nginx-unprivileged:1.31.2-alpine AS runtime
COPY --from=build /src/dashboard/dist/ /opt/blip/site/
COPY --from=build /src/allowed-api.conf /etc/blip/allowed-api.conf
COPY docker/nginx.conf.template docker/nginx-entrypoint.sh /etc/blip/
EXPOSE 8080
ENTRYPOINT ["sh", "/etc/blip/nginx-entrypoint.sh"]
