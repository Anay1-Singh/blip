FROM python:3.11.15-slim-bookworm AS build
ENV PATH="/opt/venv/bin:$PATH" PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
COPY docker/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0" \
    && pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY pyproject.toml README.md ./
COPY api/ ./api/
COPY baselines/ ./baselines/
COPY drift/ ./drift/
COPY models/ ./models/
COPY simulator/ ./simulator/
COPY streaming/ ./streaming/
RUN pip install --no-cache-dir --no-deps . && pip check

FROM build AS tests
RUN pip install --no-cache-dir "pytest==9.2.0" "ruff==0.17.6" "httpx2==2.17.0"
COPY tests/ ./tests/
COPY docker/api_entrypoint.py docker/healthcheck.py ./docker/
# Windows build contexts can mark all copied files executable.
RUN find api baselines drift models simulator streaming tests docker -type f -name '*.py' -exec chmod a-x {} +
CMD ["sh", "-ec", "pytest -q && ruff check api baselines drift models simulator streaming tests docker"]

FROM python:3.11.15-slim-bookworm AS runtime
ENV PATH="/opt/venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN groupadd --gid 10001 blip && useradd --uid 10001 --gid 10001 --no-create-home blip \
    && install -d -o 10001 -g 10001 /var/lib/blip/labels
WORKDIR /opt/blip
COPY --from=build /opt/venv /opt/venv
COPY docker/api_entrypoint.py docker/healthcheck.py ./
COPY docker/artifacts/run-15.pt docker/artifacts/drift-profile.npz ./artifacts/
USER 10001:10001
RUN python -c "from pathlib import Path; from api.app import RUN_15_SHA256; from models.checkpoint import verified_checkpoint; verified_checkpoint(Path('artifacts/run-15.pt'), RUN_15_SHA256)"
ENTRYPOINT ["python"]
CMD ["/opt/blip/api_entrypoint.py"]
