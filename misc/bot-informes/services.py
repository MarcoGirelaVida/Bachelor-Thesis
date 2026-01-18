import os
import json
import redis
import logging

logger = logging.getLogger(__name__)

class RedisService:
    def __init__(self, max_log_size=100):
        self.max_log_size = max_log_size

        self.host = os.getenv('REDIS_HOST', 'localhost')
        self.port = int(os.getenv('REDIS_PORT', 6379))
        self.client = redis.Redis(
            host=self.host, 
            port=self.port, 
            db=0, 
            decode_responses=True
        )
        self.logger = redis.Redis(
            host=self.host, 
            port=self.port, 
            db=1, 
            decode_responses=True
        )

    def log_activity(self, user_id, username, command, text=""):
        """
        Guarda un log de auditoría estructurado en una lista de Redis.
        """
        event = {
            "timestamp": redis.client.datetime.datetime.utcnow().isoformat(),
            "user_id": user_id,
            "username": username,
            "action": command,
            "content": text,
        }
        key = f"audit:user:{user_id}"
        pipeline = self.logger.pipeline()
        pipeline.lpush(key, json.dumps(event))
        pipeline.ltrim(key, 0, self.max_log_size - 1)
        pipeline.execute()

    # ESTADOS DE USUARIO
    def set_user_state(self, user_id, state):
        key = f"state:user:{user_id}"
        self.client.set(key, state, ex=3600)

    def get_user_state(self, user_id):
        key = f"state:user:{user_id}"
        return self.client.get(key) or "IDLE"
    
    # PERMISOS DE USUARIO
    def add_user_permission(self, user_id, group):
        key = f"user:{user_id}:group"
        self.client.set(key, group)

    def remove_user_permission(self, user_id, group):
        key = f"user:{user_id}:group"
        current_group = self.client.get(key)
        if current_group == group:
            self.client.delete(key)

    def get_user_permissions(self, user_id):
        key = f"user:{user_id}:group"
        group = self.client.get(key)
        if group:
            return group
        else:
            raise ValueError("El usuario no tiene un grupo asignado.")


    # PERMISOS DE INTERACCIONES
    def user_has_permission(self, user_id, interaction):
        user_group = self.get_user_permissions(user_id)
        allowed_groups = self.get_interaction_permissions(interaction)
        return user_group in allowed_groups

    def add_interaction_permission(self, interaction, groups):
        key = f"permissions:interaction:{interaction}"
        self.client.sadd(key, *groups)

    def get_interaction_permissions(self, interaction):
        key = f"permissions:interaction:{interaction}"
        return self.client.smembers(key)
    
    def remove_interaction_permission(self, interaction, groups):
        key = f"permissions:interaction:{interaction}"
        self.client.srem(key, *groups)