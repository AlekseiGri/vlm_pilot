#!/usr/bin/env python3
"""
vlm_pilot.pilot_node
====================

A "virtual driver" node for an L298N-based robot.

Idea (end-to-end via a VLM, inspired by habr.com/ru/articles/984290):
  1. Grab a frame from the CSI camera (Picamera2) or a USB camera (OpenCV).
  2. Encode it to JPEG and send an HTTP POST to the "brain" — a server on the PC
     (server.py), which runs the image through a vision-language model
     (Qwen2.5-VL in Ollama) and returns a SIMPLE command:
     FORWARD / LEFT / RIGHT / SEARCH / STOP.
  3. Turn the command into a velocity and publish TwistStamped to
     /diff_drive_controller/cmd_vel — exactly where the PS4 joystick writes.

Safety: if the server is unreachable / times out / returns an invalid answer,
we publish STOP.
"""

import base64
import threading
import time

import requests

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped


# ---------------------------------------------------------------------------
# Encode an RGB frame (numpy) into JPEG. opencv is NOT required:
# for the CSI camera, simplejpeg is enough (installed together with
# python3-picamera2).
# ---------------------------------------------------------------------------
def _make_rgb_jpeg_encoder(logger):
    # 1) simplejpeg — lightweight, ships with picamera2.
    try:
        import simplejpeg
        logger.info("JPEG codec: simplejpeg")
        return lambda rgb, q: simplejpeg.encode_jpeg(rgb, quality=int(q),
                                                     colorspace="RGB")
    except Exception:  # noqa: BLE001
        pass
    # 2) Pillow — almost always present on the system.
    try:
        import io
        from PIL import Image
        logger.info("JPEG codec: Pillow")

        def _enc(rgb, q):
            buf = io.BytesIO()
            Image.fromarray(rgb, "RGB").save(buf, format="JPEG", quality=int(q))
            return buf.getvalue()
        return _enc
    except Exception:  # noqa: BLE001
        pass
    # 3) opencv — if it is already installed.
    try:
        import cv2
        logger.info("JPEG codec: opencv")

        def _enc(rgb, q):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, b = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
            return b.tobytes() if ok else None
        return _enc
    except Exception:  # noqa: BLE001
        pass
    raise RuntimeError(
        "No JPEG codec available. Install python3-picamera2 (provides simplejpeg) "
        "or python3-pil."
    )


# ---------------------------------------------------------------------------
# Frame capture: Picamera2 (CSI, the default) or OpenCV (optional USB fallback).
# ---------------------------------------------------------------------------
class FrameGrabber:
    def __init__(self, logger, width, height, video_source, backend="auto"):
        self.logger = logger
        self.width = width
        self.height = height
        self._backend = None
        self._picam = None
        self._cap = None
        self._encode_rgb = _make_rgb_jpeg_encoder(logger)

        # 1) Picamera2 — for the Raspberry Pi CSI camera (skipped when backend=opencv).
        if backend in ("auto", "picamera2"):
            try:
                from picamera2 import Picamera2
                self._picam = Picamera2()
                cfg = self._picam.create_video_configuration(
                    main={"size": (width, height), "format": "RGB888"}
                )
                self._picam.configure(cfg)
                self._picam.start()
                time.sleep(1.0)  # sensor warm-up
                self._backend = "picamera2"
                logger.info(f"Camera: Picamera2 (CSI) {width}x{height}")
                return
            except Exception as exc:  # noqa: BLE001
                if backend == "picamera2":
                    raise RuntimeError("Picamera2 was requested but is unavailable: %s" % exc)
                logger.warn(f"Picamera2 unavailable ({exc}) — falling back to OpenCV/USB")

        # 2) USB camera / V4L2 via OpenCV (requires python3-opencv).
        try:
            import cv2
            self._cv2 = cv2
            # Explicit V4L2 backend: otherwise OpenCV first tries GStreamer for a long time.
            self._cap = cv2.VideoCapture(video_source, cv2.CAP_V4L2)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if not self._cap.isOpened():
                raise RuntimeError("VideoCapture did not open")
            self._backend = "opencv"
            logger.info(f"Camera: OpenCV VideoCapture({video_source})")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Failed to open the camera. CSI: sudo apt install -y python3-picamera2. "
                "USB: additionally sudo apt install -y python3-opencv. Details: %s" % exc
            )

    def grab_jpeg(self, quality):
        """Return bytes with a JPEG frame, or None."""
        if self._backend == "picamera2":
            rgb = self._picam.capture_array()  # RGB888
        else:
            ok, bgr = self._cap.read()
            if not ok:
                return None
            rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        return self._encode_rgb(rgb, quality)

    def close(self):
        try:
            if self._picam is not None:
                self._picam.stop()
            if self._cap is not None:
                self._cap.release()
        except Exception:  # noqa: BLE001
            pass


class PilotNode(Node):
    def __init__(self):
        super().__init__("vlm_pilot")

        # --- parameters (can be overridden in launch / yaml) ---
        self.declare_parameter("server_url", "http://192.168.40.1:8000/infer")
        self.declare_parameter("rate_hz", 1.5)
        self.declare_parameter("request_timeout", 30.0)
        self.declare_parameter("publish_rate_hz", 10.0)
        self.declare_parameter("pulse_sec", 1.0)  # 0 = command lives until the next decision; >0 = small step
        self.declare_parameter("cmd_vel_topic", "/diff_drive_controller/cmd_vel")

        self.declare_parameter("image_width", 640)
        self.declare_parameter("image_height", 480)
        self.declare_parameter("jpeg_quality", 75)
        self.declare_parameter("video_source", 0)      # /dev/videoN index for USB
        self.declare_parameter("camera_backend", "auto")  # auto | opencv | picamera2

        # command velocities (m/s and rad/s)
        self.declare_parameter("forward_speed", 0.15)
        self.declare_parameter("turn_forward_speed", 0.05)  # slight forward motion while turning
        self.declare_parameter("turn_speed", 0.6)
        self.declare_parameter("search_speed", 0.5)         # rotation while searching

        gp = self.get_parameter
        self.server_url = gp("server_url").value
        self.timeout = float(gp("request_timeout").value)
        self.jpeg_quality = int(gp("jpeg_quality").value)
        self.fwd = float(gp("forward_speed").value)
        self.turn_fwd = float(gp("turn_forward_speed").value)
        self.turn = float(gp("turn_speed").value)
        self.search = float(gp("search_speed").value)
        self.pulse_sec = float(gp("pulse_sec").value)
        rate = float(gp("rate_hz").value)

        self._pub = self.create_publisher(
            TwistStamped, gp("cmd_vel_topic").value, 10
        )

        self.get_logger().info(f"VLM pilot starting. Server: {self.server_url}")
        self.grabber = FrameGrabber(
            self.get_logger(),
            int(gp("image_width").value),
            int(gp("image_height").value),
            gp("video_source").value,
            gp("camera_backend").value,
        )

        self._session = requests.Session()
        self._lock = threading.Lock()
        self._action = "STOP"
        self._action_time = 0.0
        self._running = True

        # Fast timer: continuously publishes the CURRENT command so that
        # diff_drive_controller does not cut the wheels off on cmd_vel_timeout (0.5 s)
        # while the slow VLM (3-4 s) is thinking about the next decision.
        pub_rate = float(gp("publish_rate_hz").value)
        self.create_timer(1.0 / max(pub_rate, 1.0), self._publish_current)

        # Slow VLM loop in a separate thread — inference does not block publishing.
        self._infer_period = 1.0 / max(rate, 0.1)
        self._thread = threading.Thread(target=self._infer_loop, daemon=True)
        self._thread.start()

    # ---- background loop: frame -> server -> update the current command ----
    def _infer_loop(self):
        while self._running:
            t0 = time.time()
            jpeg = self.grabber.grab_jpeg(self.jpeg_quality)
            t_grab = time.time() - t0
            if jpeg is None:
                self.get_logger().warn("No frame captured, STOP")
                self._set_action("STOP")
            else:
                self._set_action(self._ask_brain(jpeg, t_grab))
            # do not poll the server more often than rate_hz
            dt = time.time() - t0
            if dt < self._infer_period:
                time.sleep(self._infer_period - dt)

    def _set_action(self, action):
        with self._lock:
            self._action = action
            self._action_time = time.time()

    def _ask_brain(self, jpeg_bytes, t_grab=0.0):
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        t0 = time.time()
        try:
            resp = self._session.post(
                self.server_url,
                json={"image_b64": b64},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            req_ms = (time.time() - t0) * 1000.0
            data = resp.json()
            action = str(data.get("action", "STOP")).upper().strip()
            reason = data.get("reason", "")
            srv_ms = data.get("ollama_ms", -1)
            net_ms = req_ms - srv_ms if srv_ms >= 0 else -1
            if action not in ("FORWARD", "LEFT", "RIGHT", "SEARCH", "STOP"):
                self.get_logger().warn(f"Unrecognized command '{action}' -> STOP")
                action = "STOP"
            # Timings: frame capture | full request (of which ollama / network) | size
            self.get_logger().info(
                f"VLM: {action:<7} | frame {t_grab*1000:.0f}ms | "
                f"request {req_ms:.0f}ms (ollama {srv_ms}ms, network {net_ms:.0f}ms) | "
                f"jpeg {len(jpeg_bytes)//1024}KB | {reason}")
            return action
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"Server unreachable ({exc}) -> STOP")
            return "STOP"

    def _publish_current(self):
        with self._lock:
            action = self._action
            age = time.time() - self._action_time
        # Pulse mode: the command lives for pulse_sec, then STOP until the next
        # VLM decision. With slow inference the robot moves in safe small steps
        # instead of turning/driving non-stop for the whole 15-28 s between frames.
        if self.pulse_sec > 0.0 and action != "STOP" and age > self.pulse_sec:
            action = "STOP"
        lin, ang = self._action_to_twist(action)
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = lin
        msg.twist.angular.z = ang
        self._pub.publish(msg)

    def _action_to_twist(self, action):
        if action == "FORWARD":
            return self.fwd, 0.0
        if action == "LEFT":
            return self.turn_fwd, +self.turn
        if action == "RIGHT":
            return self.turn_fwd, -self.turn
        if action == "SEARCH":
            return 0.0, +self.search
        return 0.0, 0.0  # STOP

    def destroy_node(self):
        self._running = False
        try:
            if self._thread.is_alive():
                self._thread.join(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            self._set_action("STOP")
            self._publish_current()  # final STOP
        except Exception:  # noqa: BLE001
            pass
        self.grabber.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PilotNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
