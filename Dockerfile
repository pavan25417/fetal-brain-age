# Stage 1: build the website with Vite
FROM node:22-slim AS web
WORKDIR /web
COPY package.json package-lock.json vite.config.js index.html main.js style.css ./
COPY public ./public
COPY architecture_diagram.png dataflow_diagram.png ./
RUN npm ci && npm run build

# Stage 2: Python API that also serves the built website
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
# Hugging Face Spaces run containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 \
    FRONTEND_DIR=/home/user/app/dist
WORKDIR /home/user/app
COPY --chown=user backend/requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user backend/app.py backend/inference.py ./backend/
COPY --chown=user --from=web /web/dist ./dist
WORKDIR /home/user/app/backend
ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
