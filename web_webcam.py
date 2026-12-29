"""
Browser webcam test (works in GitHub Codespaces).
    python web_webcam.py
Then open forwarded port 8000 in your browser and allow the camera.
Frames are processed in memory and are not saved.
"""

import json
import time
from collections import deque
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
import base64

import cv2
import numpy as np

import id_card_verification as idc

PAGE = """<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ID strap test</title>
<body style="font-family:sans-serif;text-align:center">
<h3 id="status">Starting camera...</h3>
<label><input type="checkbox" id="mask" checked> Show strap-coloured pixels</label><br>
<img id="out" style="max-width:100%">
<script>
const video = document.createElement('video'), canvas = document.createElement('canvas');
const status = document.getElementById('status');
async function loop() {
  try {
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    const blob = await new Promise(r => canvas.toBlob(r, 'image/jpeg', 0.85));
    const mask = document.getElementById('mask').checked ? 1 : 0;
    const res = await fetch('frame?mask=' + mask, {method: 'POST', body: blob});
    if (!res.ok) throw new Error('server error ' + res.status);
    const data = await res.json();
    document.getElementById('out').src = 'data:image/jpeg;base64,' + data.image;
    status.textContent = data.status + ': ' + data.reason;
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
    await new Promise(r => setTimeout(r, 1000));
  }
  setTimeout(loop, 50);
}
navigator.mediaDevices.getUserMedia({video: {width: 1280, height: 720}})
  .then(async stream => { video.srcObject = stream; await video.play(); loop(); })
  .catch(e => status.textContent = 'Camera blocked or not found: ' + e.message);
</script>
"""

config = idc.load_config()
hsv_range = config["strap_hsv"] or idc.learn_strap_colour(idc.BASE_DIR / config["reference_dir"])
tracker = idc.TorsoTracker(video=True)
recent = deque(maxlen=15)
last_frame = 0.0


def process(jpeg: bytes, show_mask: bool) -> dict:
    global last_frame
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("not an image")
    if time.monotonic() - last_frame > 3:
        recent.clear()                       # new session, start fresh
    last_frame = time.monotonic()

    torso, conf, lines, info, similar = idc.check_frame(frame, tracker, hsv_range)
    if torso is None:
        recent.clear()
    else:
        recent.append(conf)
    steady = float(np.median(recent)) if len(recent) >= 5 else 0.0
    res = idc.decide(steady, torso is not None, hsv_range is not None, similar, config)

    out = idc.annotate(frame, res, torso, lines, info, show_mask)
    _, buf = cv2.imencode(".jpg", out)
    return {**asdict(res), "image": base64.b64encode(buf).decode()}


class Handler(BaseHTTPRequestHandler):
    def reply(self, body: bytes, kind: str):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(PAGE.encode(), "text/html; charset=utf-8")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= 5_000_000:
            return self.send_error(400)
        try:
            data = process(self.rfile.read(length), "mask=1" in self.path)
        except ValueError:
            return self.send_error(400)
        self.reply(json.dumps(data).encode(), "application/json")

    def log_message(self, *args):
        pass                                 # keep the terminal quiet


if __name__ == "__main__":
    print("Open port 8000 in your browser. Press Ctrl+C to stop.")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
