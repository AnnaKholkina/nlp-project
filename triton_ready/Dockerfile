# Используем официальный Triton образ с Python backend
FROM nvcr.io/nvidia/tritonserver:24.11-py3

# Устанавливаем Python зависимости
RUN pip install --no-cache-dir \
    transformers \
    numpy 

# Копируем model_repository в контейнер
COPY model_repository /models

# Открываем порты для Triton
# 8000 - HTTP, 8001 - gRPC, 8002 - Metrics
EXPOSE 8000 8001 8002

# Запуск Triton Server
CMD ["tritonserver", \
     "--model-repository=/models", \
     "--strict-model-config=false", \
     "--log-verbose=0", \
     "--model-control-mode=explicit", \
     "--load-model=*"]
