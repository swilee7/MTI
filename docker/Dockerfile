# syntax=docker/dockerfile:1
# Dockerfile multi-étapes : une base commune, trois images de service.
#
#   core     -> mti-core     Python 3.11 + dépendances légères (base des autres)
#   api      -> mti-api      MediaPipe + pipeline d'analyse (FastAPI, port 8000)
#   web      -> mti-web      interface Streamlit (port 8501), sans MediaPipe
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
FROM core AS web
COPY requirements/web.txt requirements/
RUN pip install -r requirements/web.txt
COPY services/__init__.py services/
COPY services/web/ services/web/
COPY .streamlit/ .streamlit/
RUN chown -R coach:coach /app
USER coach
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"
# Dans le conteneur, Streamlit écoute sur toutes les interfaces : c'est le
# docker-compose qui limite la publication du port à 127.0.0.1 (ENF-07).
CMD ["streamlit", "run", "services/web/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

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
