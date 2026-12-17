/*
 * Alarma Wi-Fi de RAC Vision (ESP32 + LED verde + LED rojo + buzzer)
 *
 * Cada pocos segundos le pregunta al servidor de RAC si hay una alerta nueva
 * (GET /admin/api/alarma con el token de ALARMA_TOKEN) y la muestra:
 *   - LED verde fijo:      todo en orden, conectado al servidor
 *   - LED rojo + pitidos:  alguien sin casco, sin chaleco, hombre caído, SOS...
 *     (suena mientras dure la alerta: sin casco, hasta que se lo pone)
 *   - LED verde titilando: sin Wi-Fi o sin respuesta del servidor
 *
 * No hace falta la PC: funciona con cualquier fuente USB y la red Wi-Fi.
 * Pulsador (GPIO21 a GND): calla el buzzer de la alerta actual; el rojo queda prendido.
 * Al arrancar prende verde, rojo y buzzer de a uno para comprobar los pines
 * (el monitor serie dice cuál es cuál).
 *
 * Placa en Arduino IDE: "ESP32 Dev Module". Sin librerías extra.
 */
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include "driver/gpio.h"

// ─── Lo que hay que completar ──────────────────────────────────────────────
const char* WIFI_SSID  = "NOMBRE_DE_TU_WIFI";
const char* WIFI_PASS  = "CLAVE_DE_TU_WIFI";
// Servidor de RAC + ruta. Producción: https://racvision.org/admin/api/alarma
const char* SERVIDOR   = "https://racvision.org/admin/api/alarma";
// El mismo valor que ALARMA_TOKEN en el .env del servidor
const char* TOKEN      = "PEGAR_ACA_EL_TOKEN";

// ─── Pines (los mismos que firmware/esp32_alarm) ───────────────────────────
const int PIN_LED_VERDE = 18;
const int PIN_LED_ROJO  = 19;
const int PIN_BUZZER    = 23;
const int PIN_BOTON     = 21;   // pulsador entre GPIO21 y GND: silencia el buzzer de la alerta actual
// true si los LEDs van directo al pin, sin resistencia: el pin entrega poca corriente
// (unos 5 mA) y el LED no se quema. Con resistencia de 220-330 ohm, dejarlo en false.
const bool LEDS_SIN_RESISTENCIA = false;

// ─── Ajustes ───────────────────────────────────────────────────────────────
const unsigned long CONSULTA_MS   = 2000;   // cada cuánto pregunta al servidor
const unsigned long PITIDOS_MS    = 0;      // 0 = suena toda la alerta; si no, ms por alerta nueva
const int           TONO_HZ       = 2700;   // sirve para buzzer activo y pasivo

bool alerta = false;
bool conectado = false;
String ultimaAlerta = "";
unsigned long sonarHasta = 0;
unsigned long ultimaConsulta = 0;
bool silenciada = false;   // alguien apretó el pulsador: calla esta alerta (una nueva vuelve a sonar)

void probarPines() {
  Serial.printf("Prueba: LED verde (GPIO %d)\n", PIN_LED_VERDE);
  digitalWrite(PIN_LED_VERDE, HIGH); delay(700); digitalWrite(PIN_LED_VERDE, LOW);
  Serial.printf("Prueba: LED rojo (GPIO %d)\n", PIN_LED_ROJO);
  digitalWrite(PIN_LED_ROJO, HIGH); delay(700); digitalWrite(PIN_LED_ROJO, LOW);
  Serial.printf("Prueba: buzzer (GPIO %d)\n", PIN_BUZZER);
  tone(PIN_BUZZER, TONO_HZ); delay(300); noTone(PIN_BUZZER);
}

void conectarWifi() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.printf("Conectando a %s", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  for (int i = 0; i < 30 && WiFi.status() != WL_CONNECTED; i++) {
    digitalWrite(PIN_LED_VERDE, i % 2);   // titila mientras conecta
    delay(500);
    Serial.print(".");
  }
  Serial.println(WiFi.status() == WL_CONNECTED ? " listo, IP " + WiFi.localIP().toString() : " no conectó");
}

// Saca "clave":"valor" de la respuesta sin librerías de JSON
String campo(const String& json, const char* clave) {
  String buscar = String("\"") + clave + "\":";
  int i = json.indexOf(buscar);
  if (i < 0) return "";
  i += buscar.length();
  while (i < (int)json.length() && json[i] == ' ') i++;
  if (json[i] == '"') {
    int fin = json.indexOf('"', i + 1);
    return json.substring(i + 1, fin);
  }
  int fin = i;
  while (fin < (int)json.length() && json[fin] != ',' && json[fin] != '}') fin++;
  return json.substring(i, fin);
}

void consultar() {
  if (WiFi.status() != WL_CONNECTED) { conectado = false; conectarWifi(); return; }
  WiFiClientSecure seguro;
  seguro.setInsecure();   // no valida el certificado (más simple); el token igual viaja cifrado
  WiFiClient simple;
  HTTPClient http;
  bool https = String(SERVIDOR).startsWith("https");
  if (https) http.begin(seguro, SERVIDOR); else http.begin(simple, SERVIDOR);
  http.addHeader("Authorization", String("Bearer ") + TOKEN);
  http.setTimeout(5000);
  int codigo = http.GET();
  if (codigo != 200) {
    conectado = false;
    Serial.printf("El servidor respondió %d (401 = token mal, 503 = falta ALARMA_TOKEN)\n", codigo);
    http.end();
    return;
  }
  String cuerpo = http.getString();
  http.end();
  conectado = true;
  if (campo(cuerpo, "estado") == "alerta") {
    String id = campo(cuerpo, "id");
    if (id != ultimaAlerta) {   // alerta nueva: suena; la misma alerta no vuelve a sonar
      ultimaAlerta = id;
      silenciada = false;
      sonarHasta = millis() + PITIDOS_MS;
      Serial.println("ALERTA: " + campo(cuerpo, "etiqueta") + " en " + campo(cuerpo, "camara"));
    }
    alerta = true;
  } else {
    if (alerta) Serial.println("Todo en orden");
    alerta = false;
  }
}

void mostrar() {
  unsigned long ahora = millis();
  if (!conectado) {   // sin servidor: verde titilando, rojo apagado
    digitalWrite(PIN_LED_ROJO, LOW);
    digitalWrite(PIN_LED_VERDE, (ahora / 500) % 2);
    noTone(PIN_BUZZER);
    return;
  }
  digitalWrite(PIN_LED_VERDE, alerta ? LOW : HIGH);
  digitalWrite(PIN_LED_ROJO, alerta ? HIGH : LOW);
  // pitidos cortos (200 ms sí, 200 ms no) mientras dura la alerta
  static bool sonando = false;
  bool debe = alerta && !silenciada && (PITIDOS_MS == 0 || ahora < sonarHasta) && (ahora / 200) % 2 == 0;
  if (debe != sonando) {
    sonando = debe;
    if (debe) tone(PIN_BUZZER, TONO_HZ); else noTone(PIN_BUZZER);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_VERDE, OUTPUT);
  pinMode(PIN_LED_ROJO, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_BOTON, INPUT_PULLUP);
  if (LEDS_SIN_RESISTENCIA) {
    gpio_set_drive_capability((gpio_num_t)PIN_LED_VERDE, GPIO_DRIVE_CAP_0);
    gpio_set_drive_capability((gpio_num_t)PIN_LED_ROJO, GPIO_DRIVE_CAP_0);
  }
  delay(300);
  Serial.println("\nAlarma Wi-Fi RAC Vision");
  probarPines();
  conectarWifi();
}

void loop() {
  if (millis() - ultimaConsulta >= CONSULTA_MS) {
    ultimaConsulta = millis();
    consultar();
  }
  if (alerta && !silenciada && digitalRead(PIN_BOTON) == LOW) {
    silenciada = true;   // el LED rojo sigue prendido mientras dure la alerta
    Serial.println("Buzzer silenciado con el pulsador");
  }
  mostrar();
  delay(20);
}
