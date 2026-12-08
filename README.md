# sign-glove
ESP32 sign-language glove that recognizes 9 signs from two flex sensors and an MPU6050 using an on-device neural network, with OLED display and buzzer feedback.
# Sign Glove

Single-hand sign recognition glove (Sensors & Transducers course project).
An ESP32 reads two flex sensors (pinky, index) and an MPU6050, classifies the pose
with a 4-64-64-9 neural network running on the ESP32, shows the sign on an OLED and
beeps once when a sign has been held steady.

| Role        | Part                                   |
|-------------|----------------------------------------|
| MCU         | ESP32                                  |
| Sensors     | 2x flex (via ADS1115), MPU6050         |
| Actuator    | Buzzer (GPIO25)                        |
| Display     | SH1106 128x64 OLED (U8g2)              |

**Classes (9):** RELAXED, HELLO, ME, HELP, YES, NO, THANK YOU, PLEASE, STOP

**Features (4):** pinky flex, index flex, roll, pitch (angles from the accelerometer)

## Repo layout
```
firmware/sign_glove/
  sign_glove.ino       firmware (MODE_LOG 1 = log data, 0 = recognise)
  model_weights.h      trained weights (generated)
tools/
  log_data.py          label + record data over serial
  train_and_export.py  train the NumPy MLP and write model_weights.h
data/                  glove_data.csv goes here (git-ignored)
docs/wiring.md         pinout and sensor settings
```

## Workflow
1. Set `#define MODE_LOG 1` in `sign_glove.ino`, flash.
2. Record data (hold each sign while it logs):
   ```bash
   pip install -r requirements.txt
   python tools/log_data.py --port COM5 --seconds 20
   ```
3. Train and export:
   ```bash
   python tools/train_and_export.py --data data/glove_data.csv
   ```
4. Set `#define MODE_LOG 0`, flash again. The OLED shows the sign; the buzzer beeps after it has been stable for 1 s.

## Libraries (Arduino)
`Adafruit ADS1X15`, `U8g2`.

## License
MIT
