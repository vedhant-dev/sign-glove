
#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include <U8g2lib.h>
#include <math.h>
#include <stdio.h>
#include "model_weights.h"

#define MODE_LOG 0
#define SDA_PIN 21
#define SCL_PIN 22
#define FLEX_PINKY_CHANNEL 0
#define FLEX_INDEX_CHANNEL 1
#define NUM_FEATURES 4
#define NUM_CLASSES 9
#define SAMPLE_MS 50
#define MPU_ADDR 0x68
#define BUZZER_PIN 25
#define STABLE_TIME 1000
#define BUZZER_DURATION 200

Adafruit_ADS1115 ads;

U8G2_SH1106_128X64_NONAME_F_HW_I2C u8g2(
    U8G2_R0,
    U8X8_PIN_NONE
);

float feat[NUM_FEATURES] = {0, 0, 0, 0};
bool filtReady = false;
int currentLabel = -1;
int lastPredictedClass = -1;
int stableClass = -1;

unsigned long lastSample = 0;
unsigned long stableStartTime = 0;
unsigned long buzzerStartTime = 0;

bool buzzerActive = false;
bool stableBeepDone = false;

void displayMessage(const char *line1, const char *line2 = "") {
    u8g2.clearBuffer();
    u8g2.setFont(u8g2_font_6x12_tf);
    u8g2.drawStr(0, 16, line1);
    u8g2.drawStr(0, 34, line2);
    u8g2.sendBuffer();
}

void displayPrediction(int predictedClass) {
    u8g2.clearBuffer();
    u8g2.setFont(u8g2_font_6x12_tf);
    u8g2.drawStr(0, 12, "SIGN GLOVE");
    u8g2.drawHLine(0, 16, 128);

    const char *label = NN_LABELS[predictedClass];
    u8g2.setFont(u8g2_font_helvB12_tf);

    int textWidth = u8g2.getStrWidth(label);
    int x = (128 - textWidth) / 2;
    u8g2.drawStr(x, 39, label);

    char classText[24];
    snprintf(
        classText,
        sizeof(classText),
        "Class: %d / %d",
        predictedClass,
        NUM_CLASSES - 1
    );

    u8g2.setFont(u8g2_font_6x12_tf);
    u8g2.drawStr(0, 58, classText);
    u8g2.sendBuffer();
}

bool mpuWrite(uint8_t reg, uint8_t value) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(reg);
    Wire.write(value);
    return Wire.endTransmission() == 0;
}

bool mpuReadAccel(float &ax, float &ay, float &az) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x3B);

    if (Wire.endTransmission(false) != 0) {
        return false;
    }

    if (Wire.requestFrom(MPU_ADDR, (uint8_t)6) != 6) {
        return false;
    }

    int16_t rawAx = (int16_t)((Wire.read() << 8) | Wire.read());
    int16_t rawAy = (int16_t)((Wire.read() << 8) | Wire.read());
    int16_t rawAz = (int16_t)((Wire.read() << 8) | Wire.read());

    ax = rawAx / 8192.0f;
    ay = rawAy / 8192.0f;
    az = rawAz / 8192.0f;

    return true;
}

bool mpuInit() {
    if (!mpuWrite(0x6B, 0x00)) {
        return false;
    }

    delay(100);

    if (!mpuWrite(0x1C, 0x08)) {
        return false;
    }

    if (!mpuWrite(0x1A, 0x03)) {
        return false;
    }

    return true;
}

bool readFeatures() {
    float raw[NUM_FEATURES];

    raw[0] = (float)ads.readADC_SingleEnded(FLEX_PINKY_CHANNEL);
    raw[1] = (float)ads.readADC_SingleEnded(FLEX_INDEX_CHANNEL);

    float ax, ay, az;

    if (!mpuReadAccel(ax, ay, az)) {
        return false;
    }

    raw[2] = atan2f(ay, az) * 180.0f / PI;

    raw[3] = atan2f(
        -ax,
        sqrtf(ay * ay + az * az)
    ) * 180.0f / PI;

    const float alpha = 0.4f;

    for (int i = 0; i < NUM_FEATURES; i++) {
        if (filtReady) {
            feat[i] += alpha * (raw[i] - feat[i]);
        } else {
            feat[i] = raw[i];
        }
    }

    filtReady = true;
    return true;
}

void readLabelCommand() {
    if (!Serial.available()) {
        return;
    }

    String command = Serial.readStringUntil('\n');
    command.trim();

    if (command.length() == 0) {
        return;
    }

    int requestedLabel = command.toInt();

    if (requestedLabel >= 0 && requestedLabel < NUM_CLASSES) {
        currentLabel = requestedLabel;
    }
}

int predictSign() {
    float x[N_IN];
    float a1[N_H1];
    float a2[N_H2];
    float output[N_OUT];

    for (int i = 0; i < N_IN; i++) {
        float standardDeviation = NN_STD[i];

        if (fabsf(standardDeviation) < 1e-8f) {
            standardDeviation = 1.0f;
        }

        x[i] = (feat[i] - NN_MEAN[i]) / standardDeviation;
    }

    // Hidden layer 1: ReLU
    for (int i = 0; i < N_H1; i++) {
        float sum = NN_B1[i];

        for (int j = 0; j < N_IN; j++) {
            sum += NN_W1[i * N_IN + j] * x[j];
        }

        a1[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    // Hidden layer 2: ReLU
    for (int i = 0; i < N_H2; i++) {
        float sum = NN_B2[i];

        for (int j = 0; j < N_H1; j++) {
            sum += NN_W2[i * N_H1 + j] * a1[j];
        }

        a2[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    // Output layer
    int predictedClass = 0;
    float maxLogit = -1.0e30f;

    for (int i = 0; i < N_OUT; i++) {
        float sum = NN_B3[i];

        for (int j = 0; j < N_H2; j++) {
            sum += NN_W3[i * N_H2 + j] * a2[j];
        }

        output[i] = sum;

        if (sum > maxLogit) {
            maxLogit = sum;
            predictedClass = i;
        }
    }

    return predictedClass;
}

void setup() {
    Serial.begin(115200);
    Serial.setTimeout(50);

    pinMode(BUZZER_PIN, OUTPUT);
    digitalWrite(BUZZER_PIN, LOW);

    Wire.begin(SDA_PIN, SCL_PIN);
    delay(300);

    u8g2.begin();
    u8g2.setBusClock(100000);

    displayMessage("SIGN GLOVE", "Initializing...");
    delay(300);

    if (!ads.begin()) {
        Serial.println("ERROR: ADS1115 not detected!");
        displayMessage("ERROR:", "ADS1115 not detected");

        while (true) {
            delay(1000);
        }
    }

    ads.setGain(GAIN_TWOTHIRDS);

    if (!mpuInit()) {
        Serial.println("ERROR: MPU6050 not detected!");
        displayMessage("ERROR:", "MPU6050 not detected");

        while (true) {
            delay(1000);
        }
    }

    analogReadResolution(12);
    delay(500);

#if MODE_LOG == 1

    Serial.println("DATA COLLECTION MODE");
    Serial.println("pinky,index,roll,pitch,label");

    displayMessage("DATA COLLECTION", "Sensors ready");

#else

    Serial.println("SIGN GLOVE RECOGNITION MODE");
    Serial.println("Waiting for sensor readings...");

    displayMessage("RECOGNITION MODE", "Sensors ready");

#endif

    delay(1000);
}

void loop() {
    unsigned long now = millis();

    if (now - lastSample < SAMPLE_MS) {
        return;
    }

    lastSample = now;

    if (!readFeatures()) {
        displayMessage("SENSOR ERROR", "Check MPU6050");
        return;
    }

#if MODE_LOG == 1

    readLabelCommand();

    if (currentLabel >= 0 && currentLabel < NUM_CLASSES) {
        Serial.print(feat[0], 2);
        Serial.print(",");

        Serial.print(feat[1], 2);
        Serial.print(",");

        Serial.print(feat[2], 2);
        Serial.print(",");

        Serial.print(feat[3], 2);
        Serial.print(",");

        Serial.println(currentLabel);
    }

#else

    int predictedClass = predictSign();
    unsigned long currentTime = millis();

    // Reset the stability timer when the prediction changes
    if (predictedClass != stableClass) {
        stableClass = predictedClass;
        stableStartTime = currentTime;
        stableBeepDone = false;
    }

    // Update OLED when the predicted sign changes
    if (predictedClass != lastPredictedClass) {
        Serial.print("Prediction: ");
        Serial.println(NN_LABELS[predictedClass]);

        displayPrediction(predictedClass);
        lastPredictedClass = predictedClass;
    }

    // Beep once after a stable prediction
    if (!stableBeepDone &&
        currentTime - stableStartTime >= STABLE_TIME) {

        digitalWrite(BUZZER_PIN, HIGH);
        buzzerStartTime = currentTime;
        buzzerActive = true;
        stableBeepDone = true;
    }

    // Turn off the buzzer after the specified duration
    if (buzzerActive &&
        currentTime - buzzerStartTime >= BUZZER_DURATION) {

        digitalWrite(BUZZER_PIN, LOW);
        buzzerActive = false;
    }

#endif
}
