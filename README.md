# Clash Royale AI Bot (LTC & Scrcpy Engine)

Полностью автономный ИИ-бот для игры в Clash Royale, использующий обучение с подкреплением (Reinforcement Learning).

## Особенности
- **Архитектура:** MobileNetV3 (Vision) + LTC (Liquid Time-Constant) нейросеть (Brain).
- **Движок:** Scrcpy Turbo (RAW capture через ADB) для высокого FPS.
- **Оптимизация:** Автоматический выбор CUDA (NVIDIA GPU) или CPU.
- **Интеллектуальная навигация:** Авто-распознавание меню и кнопок "В бой"/"Играть снова".
- **Система сохранения:** Автоматическое сохранение прогресса и чекпоинты.

## Требования
- Python 3.10+ (проверено на 3.13)
- ADB (Android Debug Bridge)
- [Scrcpy](https://github.com/Genymobile/scrcpy) бинарный файл
- Телефон с включенной отладкой по USB

## Установка
1. Клонируйте репозиторий:
   ```bash
   git clone https://github.com/wwmaxik/clash_royale_bot.git
   cd clash_royale_bot
   ```
2. Установите зависимости:
   ```bash
   pip install -r requirements.txt --break-system-packages
   ```

## Настройка
Откройте `bot.py` и отредактируйте секцию настроек:
- `ADB_DEVICE_SERIAL`: серийный номер вашего устройства (узнать через `adb devices`).
- `SCRCPY_PATH`: полный путь к исполняемому файлу scrcpy.
- `OPPONENT_KING_TOWER`: координаты [y1, x1, y2, x2] полоски здоровья врага.

## Запуск
```bash
python3 bot.py
```

## Управление
- `Ctrl+C`: Сохранить прогресс и выйти.
- Окно мониторинга: показывает, что видит ИИ в реальном времени.
