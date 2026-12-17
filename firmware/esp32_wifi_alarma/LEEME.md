# Alarma Wi-Fi (ESP32 + LED verde + LED rojo + buzzer)

El ESP32 le pregunta cada 2 segundos al servidor de RAC si hay una alerta (`GET /admin/api/alarma`).
No necesita la PC conectada: alcanza con un cargador USB y Wi-Fi.

| Qué ve | Qué significa |
|---|---|
| Verde fijo | Conectado, todo en orden |
| Rojo + pitidos | Alerta: sin casco o sin chaleco suena hasta que se lo pone (tope 5 min); caída, SOS... 20 s |
| Verde titilando | Sin Wi-Fi o el servidor no responde (mirar el monitor serie) |
| Pulsador (GPIO21 a GND) | Calla el buzzer de la alerta actual; el rojo sigue prendido |

Una alerta que alguien ya revisó en el panel deja de prender la alarma.

## 1. Servidor

Generar un token y agregarlo al `.env` del servidor (dev primero):

```bash
python -c "import secrets; print(secrets.token_urlsafe(24))"
# en el .env:
ALARMA_TOKEN=<lo que salió>
```

Reiniciar el contenedor para que lo tome. Probar desde Git Bash:

```bash
curl -H "Authorization: Bearer <token>" https://<servidor>/admin/api/alarma
# {"estado":"ok"}
```

## 2. Arduino IDE

1. Archivo → Preferencias → "Gestor de URLs adicionales de tarjetas":
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
2. Herramientas → Placa → Gestor de tarjetas → instalar **esp32** de Espressif.
3. Si Windows no ve la placa: driver **CP210x** de Silicon Labs.
4. Abrir `esp32_wifi_alarma.ino` y completar `WIFI_SSID`, `WIFI_PASS`, `SERVIDOR` y `TOKEN`.
5. Herramientas → Placa: **ESP32 Dev Module**; Puerto: el COM que aparece al enchufarla.
6. Subir (→). Si se queda en "Connecting....", mantener apretado el botón **BOOT** hasta que empiece.
7. Herramientas → Monitor serie a **115200**.

## 3. Pines

Por defecto: LED verde GPIO 18, LED rojo GPIO 19, buzzer GPIO 23 (como `firmware/esp32_alarm`).
Al arrancar prende verde, rojo y buzzer de a uno y el monitor serie dice qué pin prueba:
si se prende otra cosa o nada, cambiar `PIN_LED_VERDE`, `PIN_LED_ROJO` o `PIN_BUZZER` arriba del sketch.

Cada LED va con su resistencia (220-330 Ω) a GND; el buzzer, entre el pin y GND.
