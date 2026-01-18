# -------------------------------------------------------
# ETAPA BASE: Imagen oficial de Pixi
# -------------------------------------------------------
FROM ghcr.io/prefix-dev/pixi:latest
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV TZ=Europe/Madrid

# Establecemos el directorio de trabajo dentro del contenedor
WORKDIR /app

# -------------------------------------------------------
# ETAPA DE DEPENDENCIAS (Caché inteligente)
# -------------------------------------------------------
# 1. Copiamos solo los archivos de definición de entorno.
# Hacemos esto ANTES de copiar el código fuente.
# ¿Por qué? Si cambias una línea en bot.py pero no las dependencias,
# Docker reutilizará esta capa y no reinstalará todo de nuevo.
COPY ../../pixi.toml ../../pixi.lock*

# 2. Instalamos SOLO el entorno "bot".
# El flag --frozen asegura que se usen versiones exactas del pixi.lock.
# Si no tienes lockfile aún, el "||" permite que haga el install normal.
RUN pixi install -e bot --frozen || pixi install -e bot

# -------------------------------------------------------
# ETAPA DE CÓDIGO
# -------------------------------------------------------
# 3. Ahora sí, copiamos el código fuente (bot.py, etc.)
COPY . .

# -------------------------------------------------------
# EJECUCIÓN
# -------------------------------------------------------
# 4. Definimos el comando de arranque.
# "pixi run -e bot" activa el entorno, carga las variables
# y ejecuta el comando python dentro de ese contexto aislado.
CMD ["pixi", "run", "-e", "bot", "python", "bot.py"]