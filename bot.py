import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from ncps.torch import LTC
from ncps.wirings import AutoNCP
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import subprocess
import time
import threading
import os
from collections import deque

# --- ЦВЕТА ---
G, Y, R, C, W = "\033[92m", "\033[93m", "\033[91m", "\033[96m", "\033[0m"

# --- НАСТРОЙКИ ---
ADB_DEVICE_SERIAL = "192.168.1.220:42359"
# ПУТЬ К ТВОЕМУ SCRCPY (исправь если папка другая)
SCRCPY_PATH = "/home/wwmaxik/Загрузки/scrcpy-linux-x86_64-v3.3.4/scrcpy"
MODEL_PATH = "clash_bot_v4_5_highres"

OPPONENT_KING_TOWER = [75, 410, 105, 670] 
MY_KING_TOWER = [1730, 410, 1780, 670] 
# -----------------

class ClashRoyaleLTCFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        mobilenet = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.backbone = mobilenet.features
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone[-3:].parameters():
            param.requires_grad = True
        self.pool = nn.AdaptiveAvgPool2d(1)
        vision_out_dim = 576
        wiring = AutoNCP(units=128, output_size=features_dim)
        self.ltc = LTC(vision_out_dim, wiring, batch_first=True)

    def forward(self, observations):
        batch_size = observations.shape[0]
        x = self.backbone(observations)
        x = self.pool(x).view(batch_size, -1)
        x = x.unsqueeze(1) 
        x, _ = self.ltc(x)
        return x[:, -1, :]

class ScrcpyManager:
    """Запускает системный scrcpy и захватывает кадры через окно."""
    def __init__(self):
        self.last_frame = None
        self.frame_buffer = deque(maxlen=5)
        self.running = True
        self.lock = threading.Lock()

    def start(self):
        print(f"{C}[SYSTEM] Запуск scrcpy с фиксом для Xiaomi...{W}")
        # Запускаем scrcpy как отдельный процесс
        # Флаги подобраны для стабильности на Android 15
        cmd = [
            SCRCPY_PATH,
            "-s", ADB_DEVICE_SERIAL,
            "-m", "1024",           # Ограничиваем размер для скорости
            "--video-codec", "h264",
            "--video-encoder", "OMX.google.h264.encoder", # Фикс Xiaomi
            "--no-audio",
            "--max-fps", "30",
            "--window-title", "BOT_VIEW"
        ]
        self.process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # Поток для "захвата" окна scrcpy мы не будем делать, 
        # вместо этого используем старый добрый ADB, но только в Reset.
        # А для игры попробуем ОЧЕНЬ быстрый способ - raw видеострим.
        threading.Thread(target=self._capture_loop, daemon=True).start()

    def _capture_loop(self):
        # Если scrcpy не взлетит, этот поток будет делать быстрые скриншоты
        while self.running:
            try:
                # В Linux exec-out screencap без -p выдает RAW данные - это ОЧЕНЬ быстро
                pipe = subprocess.Popen(
                    ['adb', '-s', ADB_DEVICE_SERIAL, 'exec-out', 'screencap'],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
                )
                header = pipe.stdout.read(12)
                if not header: continue
                w, h, f = np.frombuffer(header, dtype=np.uint32)
                data = pipe.stdout.read(w * h * 4)
                if not data: continue
                
                img = np.frombuffer(data, dtype=np.uint8).reshape((h, w, 4))
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                
                with self.lock:
                    self.last_frame = img
                    small = cv2.resize(img, (128, 128))
                    self.frame_buffer.append(small)
            except: time.sleep(0.01)

    def tap(self, x_pct, y_pct):
        if self.last_frame is not None:
            h, w, _ = self.last_frame.shape
            rx, ry = int(x_pct * w / 100) , int(y_pct * h / 100)
            subprocess.run(['adb', '-s', ADB_DEVICE_SERIAL, 'shell', 'input', 'tap', str(rx), str(ry)], 
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

class ClashRoyaleEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.scrcpy = ScrcpyManager()
        self.scrcpy.start()
        self.action_space = spaces.MultiDiscrete([5, 100, 100])
        self.observation_space = spaces.Box(low=0, high=255, shape=(3, 128, 128), dtype=np.uint8)
        self.prev_opp_hp = 0
        self.prev_my_hp = 0

    def _find_yellow_button(self):
        if self.scrcpy.last_frame is None: return None
        h, w, _ = self.scrcpy.last_frame.shape
        roi = self.scrcpy.last_frame[int(h*0.7):int(h*0.95), :]
        mask = cv2.inRange(roi, np.array([0, 180, 200]), np.array([80, 255, 255]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) > 5000:
                x, y, wb, hb = cv2.boundingRect(cnt)
                return (x + wb//2) * 100 / w, (int(h*0.7) + y + hb//2) * 100 / h
        return None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        print(f"{Y}[ENV] Сброс... Ожидание боя...{W}")
        while self.scrcpy.last_frame is None: time.sleep(0.1)
        while True:
            btn = self._find_yellow_button()
            if btn:
                self.scrcpy.tap(*btn)
                time.sleep(4)
                break
            h, w, _ = self.scrcpy.last_frame.shape
            elixir = self.scrcpy.last_frame[int(h*0.95), int(w*0.5)]
            if elixir[2] > 150 and elixir[0] > 150: break
            time.sleep(1)
        self.prev_opp_hp = self._calculate_hp(OPPONENT_KING_TOWER)
        self.prev_my_hp = self._calculate_hp(MY_KING_TOWER)
        return self._get_obs(), {}

    def _calculate_hp(self, region):
        if self.scrcpy.last_frame is None: return 0
        y1, x1, y2, x2 = region
        roi = self.scrcpy.last_frame[y1:y2, x1:x2]
        return np.mean(roi) if roi.size > 0 else 0

    def _get_obs(self):
        if not self.scrcpy.frame_buffer: return np.zeros((3, 128, 128), dtype=np.uint8)
        return np.transpose(self.scrcpy.frame_buffer[-1], (2, 0, 1))

    def step(self, action):
        card, x, y = action
        btn = self._find_yellow_button()
        if btn:
            self.scrcpy.tap(*btn)
            return self._get_obs(), 10.0, True, False, {}

        if card == 4:
            time.sleep(0.1) # Ускорили ожидание
            reward = 0.005
        else:
            self.scrcpy.tap([25, 45, 65, 85][card], 92)
            time.sleep(0.01)
            self.scrcpy.tap(x, y)
            time.sleep(0.1) # Ускорили высадку
            reward = -0.01

        obs = self._get_obs()
        curr_opp_hp = self._calculate_hp(OPPONENT_KING_TOWER)
        opp_dmg = float(self.prev_opp_hp - curr_opp_hp)
        curr_my_hp = self._calculate_hp(MY_KING_TOWER)
        my_loss = float(self.prev_my_hp - curr_my_hp)
        reward += (opp_dmg * 0.5) - (my_loss * 0.3)
        self.prev_opp_hp = curr_opp_hp
        self.prev_my_hp = curr_my_hp
        
        return obs, reward, False, False, {}

def main():
    print(f"{C}=== Clash Royale AI v5.0 (Scrcpy Engine) ==={W}")
    env = ClashRoyaleEnv()
    policy_kwargs = dict(features_extractor_class=ClashRoyaleLTCFeatureExtractor, features_extractor_kwargs=dict(features_dim=64))

    if os.path.exists(f"{MODEL_PATH}.zip"):
        model = PPO.load(MODEL_PATH, env=env, device="cuda")
    else:
        model = PPO("CnnPolicy", env, policy_kwargs=policy_kwargs, verbose=1, batch_size=32, n_steps=128, device="cuda")

    try:
        model.learn(total_timesteps=1000000)
    except KeyboardInterrupt:
        model.save(MODEL_PATH)
    finally:
        env.scrcpy.running = False
        if hasattr(env.scrcpy, 'process'):
            env.scrcpy.process.terminate()

if __name__ == "__main__":
    main()
