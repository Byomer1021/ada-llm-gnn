# Hugging Face Space (Docker SDK; Streamlit is no longer a built-in Space SDK).
# Assembled and uploaded by scripts/deploy_space.py; this folder's files go to the Space root.
FROM python:3.12-slim

# OpenMP for IfcOpenShell's geometry kernel
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    ADA_DEMO=1 \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

EXPOSE 8501
# XSRF protection off: the Space page shows the app in an iframe, where uploads otherwise fail with 403
CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", \
     "--server.maxUploadSize=50", "--server.enableXsrfProtection=false", "--server.enableCORS=false", \
     "--browser.gatherUsageStats=false"]
