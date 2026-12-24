# syntax=docker/dockerfile:1
# Dockerfile multi-étapes : une base commune, trois images de service.
#
#   core     -> mti-core     Python 3.11 + dépendances légères (base des autres)
#   api      -> mti-api      MediaPipe + pipeline d'analyse (FastAPI, port 8000)
#   web      -> mti-web      interface React compilée, servie par nginx (port 8501)
#   trainer  -> mti-trainer  jeu de données, entraînement, recette, tests
#
# Le code est copié en dernier dans chaque image : modifier le code ne
# réinstalle pas les dépendances.

ARG PYTHON_VERSION=3.11

# ---------------------------------------------------------------- core
FROM python:${PYTHON_VERSION}-slim AS core
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN useradd --create-home --uid 1000 coach
WORKDIR /app
COPY requirements/core.txt requirements/
RUN pip install -r requirements/core.txt

# ---------------------------------------------------------------- dépendances de l'analyse
FROM core AS api-deps
# libGL / glib pour OpenCV, polices DejaVu pour les accents de la surimpression
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*
COPY requirements/api.txt requirements/
RUN pip install -r requirements/api.txt
# Modèle « rapide » : sinon MediaPipe le télécharge au premier usage, ce que l'utilisateur non root ne peut pas faire
RUN python -c "from mediapipe.python.solutions.download_utils import download_oss_model as d; d('mediapipe/modules/pose_landmark/pose_landmark_lite.tflite')"

# ---------------------------------------------------------------- api
FROM api-deps AS api
COPY coach/ coach/
COPY config/ config/
COPY services/__init__.py services/
COPY services/api/ services/api/
RUN mkdir -p models outputs && chown -R coach:coach /app
USER coach
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "services.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------- web
FROM node:24-alpine AS web-build
WORKDIR /web
COPY services/web/package.json services/web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY services/web/ ./
RUN npm run typecheck && npm run build

FROM nginxinc/nginx-unprivileged:1.29-alpine AS web
COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=web-build /web/dist /usr/share/nginx/html
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
  CMD wget -qO /dev/null http://127.0.0.1:8501/ || exit 1

# ---------------------------------------------------------------- trainer
FROM api-deps AS trainer
COPY requirements/trainer.txt requirements/
RUN pip install -r requirements/trainer.txt
COPY coach/ coach/
COPY config/ config/
COPY services/ services/
COPY tests/ tests/
COPY pytest.ini ./
RUN mkdir -p models outputs reports data/raw data/processed && chown -R coach:coach /app
USER coach
ENTRYPOINT ["python", "-m", "services.trainer"]
CMD ["--help"]
