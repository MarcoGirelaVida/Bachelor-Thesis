import os
import logging
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, ContextTypes, CommandHandler, MessageHandler, filters

import services

load_dotenv()

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)


class BotInformes:
    def __init__(self):
        self.db_service = services.RedisService()
        self.GROUPS = {
            'ADMIN': [123456789, 987654321],
            'USER': [] 
        }
        self.INTERACCIONES = {
            'start': ('ADMIN', 'USER'),
            'help': ('ADMIN', 'USER'),
            'subirInforme': ('ADMIN',),
            'Informe': ('ADMIN', 'USER'),
            'mensaje': ('ADMIN', 'USER')
        }

        TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
        if not TOKEN:
            raise ValueError("El token del bot de Telegram no está configurado en las variables de entorno.")
        self.application = ApplicationBuilder().token(TOKEN).build()

    async def middleware(self, update: Update, context: ContextTypes.DEFAULT_TYPE, next):
        user = update.effective_user
        if user:
            user_id = user.id
            username = user.username or user.full_name
            permisos = 
            interaccion = update.message.text.split()[0] if update.message and update.message.text and update.message.text.startswith('/') else 'mensaje'
            content = update.message.text if update.message and update.message.text else ''
            if interaccion in self.INTERACCIONES:
                required_permiso = self.INTERACCIONES[interaccion]
                if permisos not in required_permiso:
                    await context.bot.send_message(
                        chat_id=update.effective_chat.id, 
                        text="No tienes permisos para ejecutar este comando."
                    )
                    return
            else:
                await context.bot.send_message(
                    chat_id=update.effective_chat.id, 
                    text="Interacción no reconocida."
                )
                return
            self.db_service.log_activity(user_id, username, interaccion, content)
        await next() 
    
    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await self.command('start', update, context)
        )
        await context.bot.send_message(
            chat_id=update.effective_chat.id, 
            text="¡Hola Juanlu! En este bot puedes consultar información a tiempo real sobre el TFG de Marco Girela Vida"
        )

    async def echo(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        mensaje_recibido = update.message.text
        await context.bot.send_message(
            chat_id=update.effective_chat.id, 
            text=f"Dijiste: {mensaje_recibido}"
        )

if __name__ == '__main__':
    application = ApplicationBuilder().token(TOKEN).build()

    start_handler = CommandHandler('start', start)
    application.add_handler(start_handler)

    # Si el usuario envía texto (y no es un comando), se ejecuta la función echo
    echo_handler = MessageHandler(filters.TEXT & (~filters.COMMAND), echo)
    application.add_handler(echo_handler)

    # 6. Iniciamos el bot
    print("El bot se está ejecutando...")
    application.run_polling()
