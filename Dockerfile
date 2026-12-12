FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Inside the container the server must listen on all interfaces; docker-compose
# publishes the port on 127.0.0.1 only, so it is NOT exposed to your network.
ENV HOST=0.0.0.0 PORT=5000
EXPOSE 5000

CMD ["python", "webapp/app.py"]
