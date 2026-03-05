from datetime import datetime
import os
import json
import redis
import logging
import yaml
import schemas
from pydantic import ValidationError

logger = logging.getLogger(__name__)

class RedisService:
    def __init__(self):
        self.host = os.getenv('REDIS_HOST', 'localhost')
        self.port = int(os.getenv('REDIS_PORT', 6379))
        self.client = redis.Redis(
            host=self.host, 
            port=self.port, 
            db=0, 
            decode_responses=True
        )
class PermissionService:
    def __init__(self, redis_client : redis.Redis, config_path="config/permissions.yaml"):
        self.client = redis_client
        self.CONFIG_PATH = config_path
        self.CACHE_TTL = 300
        self.load_cache()
        
    def load_cache(self) -> None:
        logger.info("Cargando configuración de permisos desde el fichero...")
        with open(self.CONFIG_PATH, 'r') as f:
            config = yaml.safe_load(f)
        try:
            self._cache = schemas.SecurityConfig(**config)
            self._last_updated = datetime.now()
            self.client.set("config:permissions", json.dumps(config))
        except ValidationError as e:
            logger.error(f"Error en fichero de configuración:\n{e.json(indent=2)}")
            return
    

    def _get_polity(self) -> schemas.SecurityConfig:
        now = datetime.now()
        if self._cache and (now - self._last_updated).total_seconds() < self.CACHE_TTL:
            return self._cache

    def get_role(self, id: schemas.TelegramID) -> schemas.Rol:
        role = self.user_roles.get(id)
        if not role:
            raise ValueError(f"El usuario con ID {id} no tiene un rol asignado.")
        return role

    def check_permission(self, id: schemas.TelegramID, command : schemas.Command) -> bool:
        inherited_role = self.get_role(id)
        while inherited_role:
            if command in self.role_defs.get(inherited_role, {}).get('can_execute', []):
                return True
            inherited_role = self.role_defs.get(inherited_role, {}).get('inherits_from')
        return False
class LoggingService:
    def __init__(self, redis_client : redis.Redis, max_log_size=100):
        self.client = redis_client
        self.MAX_LOG_SIZE = max_log_size

    def log_activity(self, id : schemas.TelegramID, username: str, command: schemas.Command, text: str="") -> None:
        event = {
            "timestamp": datetime.now().isoformat(),
            "TelegramID": id,
            "username": username,
            "action": command,
            "content": text,
        }
        key = f"audit:user:{id}"
        pipeline = self.client.pipeline()
        pipeline.lpush(key, json.dumps(event))
        pipeline.ltrim(key, 0, self.MAX_LOG_SIZE - 1)
        pipeline.execute()

class StateService:
    def __init__(self, redis_client : redis.Redis):
        self.client = redis_client

    def set_user_state(self, id : schemas.TelegramID, state: schemas.State) -> None:
        key = f"state:user:{id}"
        self.client.set(key, state, ex=3600)

    def get_user_state(self, id : schemas.TelegramID) -> schemas.State:
        key = f"state:user:{id}"
        return self.client.get(key) or "IDLE"