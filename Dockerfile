FROM python:3.12-slim
WORKDIR /app
ENV HOME=/home/student HF_HOME=/home/student/.cache/huggingface OMP_NUM_THREADS=2
RUN useradd -m -u 1000 student && apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY --chown=student:student . .
USER student
RUN python -c "from router import load; load()"
ENV HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["gunicorn","-b","0.0.0.0:7860","--workers","1","--threads","2","--timeout","240","app:app"]
