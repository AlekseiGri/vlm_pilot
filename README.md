# vlm_pilot — end-to-end VLM pilot for an L298N-based robot

The robot grabs a camera frame → sends it to the PC → a vision-language model
(**Qwen2.5-VL** in **Ollama**) "looks" and returns a simple command
(`FORWARD` / `LEFT` / `RIGHT` / `SEARCH` / `STOP`) → the robot drives.

Inspired by the article: https://habr.com/ru/articles/984290/
Demo task: **find and chase an object** (a white ball by default).

## Architecture

```
[ Raspberry Pi 4 — robot ]                         [ Windows PC — "brain" ]
  CSI camera ──► vlm_pilot node (rclpy)               server.py (FastAPI)
                  • grabs a frame ~1.5 Hz              • receives JPEG (base64)
                  • JPEG + HTTP POST ──── Wi-Fi ──────► • Ollama: qwen2.5vl:3b
                  • {"action": ...} ◄──────────────────  returns a command
                  • TwistStamped → /diff_drive_controller/cmd_vel
                       │
                       ▼
                 diff_drive_controller ──► L298N ──► motors
```

Why HTTP instead of ROS-over-Wi-Fi: the host runs Windows, so all of ROS 2 stays
on the Pi, and the PC only runs Python + Ollama. Fewer points of failure.

---

## Part A. PC (Windows) — the "brain"

1. **Install Ollama:** https://ollama.com/download (native on Windows, sees NVIDIA).

2. **Pull the model** (PowerShell / cmd):
   ```
   ollama pull qwen2.5vl:3b
   ```
   You have an RTX 3050 (4 GB) — we use 3B. If it is too heavy/slow, an alternative:
   `ollama pull moondream` and run with `set OLLAMA_MODEL=moondream`.

3. **Copy the `pc_brain/` folder** to the PC and install dependencies:
   ```
   pip install -r requirements.txt
   ```

4. **Start the server:**
   ```
   python server.py
   ```
   It will report whether the model was found and start listening on `http://0.0.0.0:8000`.
   (Optionally change the target: `set TARGET_DESCRIPTION=a red cup` before launch.)

5. **Find the PC's IP** on the Wi-Fi network: `ipconfig` → the IPv4 line of the Wi-Fi
   adapter (e.g. `192.168.40.50`). The robot will need it.

6. **Allow port 8000** in the Windows firewall (one time, in PowerShell as admin):
   ```
   netsh advfirewall firewall add rule name="vlm_pilot" dir=in action=allow protocol=TCP localport=8000
   ```

Check from the PC's browser: open `http://localhost:8000/health` — it should return JSON `ok`.

---

## Part B. The robot (Raspberry Pi)

1. **Install the camera support** (one time). For your CSI camera,
   `python3-picamera2` is enough — it also pulls in `simplejpeg` for frame
   encoding, opencv is NOT needed:
   ```bash
   sudo apt update
   sudo apt install -y python3-picamera2
   ```
   Test the camera: `python3 -c "from picamera2 import Picamera2; print(Picamera2.global_camera_info())"`

   Install `python3-opencv` only if you want to use a **USB camera**
   as a fallback (it is not required for CSI).

2. **Set the PC's IP** in [config/pilot.yaml](config/pilot.yaml):
   ```yaml
   server_url: "http://<PC_IP>:8000/infer"
   ```

3. **Build the workspace:**
   ```bash
   cd ~/ros2_ws
   colcon build --packages-select vlm_pilot
   source install/setup.bash
   ```

4. **Start the robot hardware** (in one terminal) — as usual:
   ```bash
   ros2 launch l298n_bringup bringup.launch.py
   ```

5. **Start the pilot** (in a second terminal):
   ```bash
   source ~/ros2_ws/install/setup.bash
   ros2 launch vlm_pilot pilot.launch.py
   ```

In the pilot logs you will see lines like `VLM: FORWARD | ball ahead`.

---

## Safety and debugging

- **STOP by default:** if the server is unreachable, times out, or returns an
  unclear answer, the node publishes zero velocity. The robot will not "run away"
  if the connection is lost.
- **Start with small velocities** (`pilot.yaml` already has gentle values).
- **Wheels not turning?** Check the topic:
  ```bash
  ros2 topic echo /diff_drive_controller/cmd_vel
  ```
  and that the controllers are active: `ros2 control list_controllers`.
- **Test without the robot:** on the PC open `http://localhost:8000/health`; to
  test the model itself, send an image to `/infer` (see `test_infer.py`).
- **Too slow?** Lower `rate_hz`, reduce `image_width/height`, or use
  `moondream`. On an RTX 3050 (4 GB) ~1 frame/sec is a normal mode for the demo.
- **Behavior logic** is configured by the PROMPT in `pc_brain/server.py`
  (the `SYSTEM_PROMPT` variable) — this is the autopilot's "brain".

## Parameters (config/pilot.yaml)

| parameter | meaning |
|---|---|
| `server_url` | address of the "brain" on the PC |
| `rate_hz` | how often to poll the VLM |
| `forward_speed` / `turn_speed` / `search_speed` | command velocities |
| `image_width/height`, `jpeg_quality` | frame size/quality |
| `cmd_vel_topic` | command topic (same as the PS4 joystick) |
