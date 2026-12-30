"""Outbound-only camera connector. Run one process per physical camera."""

import argparse
import getpass
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def api(base, token, path, body=b""):
    parsed = urllib.parse.urlsplit(base)
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    ):
        raise SystemExit("Use HTTPS for the server or HTTP on localhost.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
        raise SystemExit("Invalid server address.")
    request = urllib.request.Request(base.rstrip("/") + "/" + path, data=body, headers={
        "Authorization": "Bearer " + token,
        "Content-Type": "image/jpeg" if body else "application/octet-stream",
    })
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=100 if body else 8) as res:
        return json.load(res)


def pair(file, base):
    if file.exists():
        raise SystemExit("Use a new configuration file for each camera.")
    source = getpass.getpass("Local RTSP URL or USB camera index (hidden): ").strip()
    if source.isdecimal():
        source = int(source)
        kind = "usb"
    elif urllib.parse.urlsplit(source).scheme == "rtsp" and urllib.parse.urlsplit(source).hostname:
        kind = "rtsp"
    else:
        raise SystemExit("Expected an rtsp:// URL or a numeric USB index.")
    code = getpass.getpass("One-time pairing code: ").strip()
    response = api(base, code, "pair")
    if response["source"] != kind:
        raise SystemExit("Wrong camera type. Generate a new pairing code.")
    with os.fdopen(os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        json.dump({"base": base, "token": response["token"], "source": source}, out)
    print("Paired. Protect the local file. Run the connector to start capture.")


class Camera:
    def __init__(self, source):
        self.source = source
        self.lock = threading.Condition()
        self.frame = None
        self.timestamp = 0.0
        self.stop = threading.Event()

    def read(self):
        import cv2
        while not self.stop.is_set():
            device = None
            try:
                if isinstance(self.source, int):
                    device = cv2.VideoCapture(self.source)
                else:
                    device = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
                    ])
                while device.isOpened() and not self.stop.is_set():
                    ok, frame = device.read()
                    if not ok:
                        break
                    with self.lock:
                        self.frame, self.timestamp = frame, time.monotonic()
                        self.lock.notify_all()
            except cv2.error:
                pass
            finally:
                with self.lock:
                    self.frame = None
                if device is not None:
                    device.release()
            self.stop.wait(3)

    def ready(self):
        with self.lock:
            return self.frame is not None and time.monotonic() - self.timestamp < 5

    def capture(self):
        import cv2
        start = time.monotonic()
        with self.lock:
            if not self.lock.wait_for(lambda: self.timestamp > start and self.frame is not None, 6):
                return None
            frame = self.frame
        for quality in (94, 85, 70):
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok and jpeg.size <= 5 * 1024 * 1024:
                return jpeg.tobytes()
        print("Frame exceeds the 5 MiB limit. Lower the camera resolution.", flush=True)
        return None


def run(base, token, source):
    # Keep FFmpeg diagnostics containing camera URLs out of service logs.
    os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
    os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    import cv2  # noqa: F401
    camera = Camera(source)
    reader = threading.Thread(target=camera.read, daemon=True)
    reader.start()
    previous = None
    try:
        while True:
            try:
                ready = camera.ready()
                result = api(base, token, "heartbeat?ready=" + str(ready).lower())
                if previous != ready:
                    print("Camera online" if ready else "Waiting for camera", flush=True)
                    previous = ready
                if result["ticket"]:
                    frame = camera.capture()
                    if frame:
                        reply = api(base, token, "frames/" + result["ticket"], frame)
                        print(reply["status"], flush=True)
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise SystemExit("Camera access revoked. Pair again.")
                print("Server response", exc.code, flush=True)
            except (OSError, ValueError):
                print("Server unavailable. Retrying.", flush=True)
            time.sleep(2)
    finally:
        camera.stop.set()
        reader.join(timeout=6)


def main():
    parser = argparse.ArgumentParser(description="Vision Studio Edge camera connector")
    parser.add_argument("config", type=Path)
    parser.add_argument("--pair", metavar="CAMERA_ENDPOINT")
    args = parser.parse_args()
    try:
        if args.pair:
            pair(args.config, args.pair)
        else:
            if os.name == "posix" and args.config.stat().st_mode & 0o077:
                raise SystemExit("Restrict the camera configuration to its owner (chmod 600).")
            run(**json.loads(args.config.read_text()))
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, KeyError):
        sys.exit("Check the server address, pairing code and local configuration.")


if __name__ == "__main__":
    main()
