FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY frontend frontend
COPY tiles.zip .
RUN python -c "import zipfile,os; z=zipfile.ZipFile('tiles.zip'); os.makedirs('data/tiles',exist_ok=True); [open('data/tiles/'+os.path.basename(n),'wb').write(z.read(n)) for n in z.namelist() if not n.endswith('/')]" && rm tiles.zip
ENV PYTHONPATH=/app/backend
CMD exec uvicorn app:app --app-dir backend --host 0.0.0.0 --port ${PORT:-8080}
