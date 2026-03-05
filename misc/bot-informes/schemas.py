from pydantic import BaseModel, Field, field_validator, ValidationError
from typing import List, Dict, Optional, Annotated

TelegramID = Annotated[int, Field(gt=0, description="ID único de usuario o chat de Telegram")]
Command = Annotated[str, Field(regex=r'^[a-z_]+$', description="Comando o acción en minúsculas, sin espacios")]
Rol = Annotated[str, Field(regex=r'^[A-Z_]+$', description="Nombre del rol en mayúsculas, sin espacios")]
State = Annotated[str, Field(regex=r'^[A-Z_]+$', description="Estado del usuario en mayúsculas, sin espacios")]

class RoleDefinition(BaseModel):
    # Lista de comandos, por defecto vacía si no se pone nada
    can_execute: List[Command] = Field(default_factory=list)
    # Herencia opcional
    inherits_from: Optional[Rol] = None

    # Evitar que un rol herede de sí mismo
    @field_validator('inherits_from')
    def check_recursion(cls, v, info):
        if v is not None and v == info.data.get('name'):
            raise ValueError("Un rol no puede heredar de sí mismo.")
        return v

class SecurityConfig(BaseModel):
    users: Dict[TelegramID, Rol]
    roles: Dict[Rol, RoleDefinition]

    # si asignas "ADMIN" a alguien, el rol debe existir en 'roles'
    @field_validator('users')
    def validate_roles_exist(cls, users_dict, info):
        roles_dict = info.data.get('roles', {})
        for user_id, role_name in users_dict.items():
            if role_name not in roles_dict:
                raise ValueError(f"El rol '{role_name}' asignado al usuario {user_id} no está definido en 'roles'.")
        return users_dict