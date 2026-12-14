FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy

WORKDIR /app

# The sources are copied before uv sync because it installs the project itself.
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY models/ ./models/

RUN uv sync --frozen --no-dev && rm -rf /root/.cache/uv

ENV PATH=/app/.venv/bin:$PATH \
    TRIAGEMATE_MODEL=/app/models/triagemate.joblib

# The app user only reads /app; root keeps ownership so the code stays unchanged at runtime.
RUN useradd --system --no-create-home --shell /usr/sbin/nologin app \
    && chmod -R a+rX /app

USER app

EXPOSE 8000

CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--no-control-socket", "triagemate.adapters.web:create_app()"]
