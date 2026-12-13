FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /opt/spendpulse
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home appuser
COPY SpendPulse-main/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY SpendPulse-main/app.py .
COPY SpendPulse-main/spendpulse ./spendpulse
COPY SpendPulse-main/.streamlit/config.toml ./.streamlit/config.toml
COPY SpendPulse-main/data/*.csv ./data/
COPY SpendPulse-main/models/portfolio.joblib ./models/
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health',timeout=3)"
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.headless=true"]
