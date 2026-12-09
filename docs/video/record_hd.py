import argparse
import base64
import io
import json
import math
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import requests
import websocket
from PIL import Image
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "sar_data/video_hd"
OUT = ROOT.parents[2] / "InventorUA"
WIDTH, HEIGHT, FPS = 1920, 1080, 30


class PNGRecorder:
    def __init__(self, driver, path):
        self.driver, self.path = driver, path
        self.frame = base64.b64decode(driver.execute_cdp_cmd("Page.captureScreenshot", {
            "format": "png", "fromSurface": True, "captureBeyondViewport": False
        })["data"])
        assert Image.open(io.BytesIO(self.frame)).size == (WIDTH, HEIGHT)
        self.source = self.frame
        self.error = None
        self.running = False
        self.frame_count = 0
        self.updates = 0

    def start(self):
        address = self.driver.capabilities["goog:chromeOptions"]["debuggerAddress"]
        tabs = requests.get("http://" + address + "/json/list", timeout=5).json()
        target = next(t for t in tabs if t["type"] == "page" and t["url"].startswith("http://localhost:8501"))
        socket_url = target["webSocketDebuggerUrl"].replace("localhost", "127.0.0.1")
        self.ws = websocket.create_connection(socket_url, suppress_origin=True, timeout=10,
                                             http_no_proxy=["localhost", "127.0.0.1", "::1"])
        self.ws.settimeout(1)
        self.log = self.path.with_suffix(".ffmpeg.log").open("w", encoding="utf-8")
        self.encoder = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-f", "image2pipe",
            "-framerate", str(FPS), "-vcodec", "png", "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p",
            "-threads", "4", "-movflags", "+faststart", str(self.path)
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)
        self.running = True
        self.started = time.perf_counter()
        self.ws.send(json.dumps({"id": 1, "method": "Page.startScreencast", "params": {
            "format": "png", "maxWidth": WIDTH, "maxHeight": HEIGHT, "everyNthFrame": 1
        }}))
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.reader.start()
        self.writer.start()

    def _read(self):
        command_id = 10
        while self.running:
            try:
                event = json.loads(self.ws.recv())
                if event.get("method") == "Page.screencastFrame":
                    data = base64.b64decode(event["params"]["data"])
                    if Image.open(io.BytesIO(data)).size != (WIDTH, HEIGHT):
                        raise ValueError("Browser changed recording dimensions")
                    self.frame = data
                    if self.updates == 0:
                        self.source = data
                    self.updates += 1
                    command_id += 1
                    self.ws.send(json.dumps({"id": command_id, "method": "Page.screencastFrameAck", "params": {
                        "sessionId": event["params"]["sessionId"]
                    }}))
                elif event.get("id") == 1 and "error" in event:
                    raise RuntimeError(event["error"])
            except websocket.WebSocketTimeoutException:
                continue
            except Exception as error:
                if self.running:
                    self.error = repr(error)
                break

    def _write(self):
        try:
            while self.running:
                self.encoder.stdin.write(self.frame)
                self.frame_count += 1
                delay = self.started + self.frame_count / FPS - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
        except Exception as error:
            self.error = repr(error)

    def stop(self):
        self.running = False
        self.writer.join(15)
        if self.writer.is_alive():
            self.encoder.kill()
            raise RuntimeError("Video encoder did not stop")
        try:
            self.ws.send(json.dumps({"id": 999999, "method": "Page.stopScreencast"}))
        finally:
            self.ws.close()
        self.reader.join(3)
        self.encoder.stdin.close()
        code = self.encoder.wait(timeout=60)
        self.log.close()
        if code or self.error:
            raise RuntimeError(f"Recording failed: encoder={code}, error={self.error}")
        print(f"Captured {self.frame_count} full-HD frames, {self.updates} lossless screen updates", flush=True)


class Demo:
    def __init__(self, driver):
        self.driver = driver
        self.wait = WebDriverWait(driver, 60)

    def text_ready(self, text):
        self.wait.until(lambda d: text in d.find_element(By.TAG_NAME, "body").text)
        self.driver.execute_async_script("document.fonts.ready.then(()=>arguments[0]())")

    def click_text(self, tag, text):
        def find(driver):
            return next((e for e in driver.find_elements(By.TAG_NAME, tag)
                         if e.is_displayed() and e.is_enabled() and e.text.strip().endswith(text)), None)
        self.wait.until(find).click()

    def tab(self, text):
        self.wait.until(lambda d: next((e for e in d.find_elements(By.CSS_SELECTOR, '[role="tab"]')
                                       if e.text.strip() == text), None)).click()
        time.sleep(0.4)

    def scroll(self, top, duration=1):
        self.driver.execute_async_script("""
            const [target, duration, done] = arguments;
            const el = document.querySelector('[data-testid="stMain"]');
            const start = el.scrollTop, begin = performance.now();
            function frame(now) {
                const t = Math.min(1, (now-begin)/duration), k=t*t*(3-2*t);
                el.scrollTop = start + (target-start)*k;
                if(t<1) requestAnimationFrame(frame); else done();
            }
            requestAnimationFrame(frame);
        """, top, duration * 1000)

    def map_ready(self):
        def ready(driver):
            for frame in driver.find_elements(By.TAG_NAME, "iframe"):
                try:
                    driver.switch_to.frame(frame)
                    images = driver.find_elements(By.CSS_SELECTOR, "img.leaflet-image-layer")
                    if images and all(driver.execute_script("return arguments[0].complete && arguments[0].naturalWidth > 0", e)
                                      for e in images):
                        return True
                finally:
                    driver.switch_to.default_content()
            return False
        self.wait.until(ready)

    def zoom_map(self):
        for frame in self.driver.find_elements(By.TAG_NAME, "iframe"):
            try:
                self.driver.switch_to.frame(frame)
                buttons = self.driver.find_elements(By.CSS_SELECTOR, ".leaflet-control-zoom-in")
                if buttons:
                    buttons[0].click()
                    return
            finally:
                self.driver.switch_to.default_content()

    def until(self, seconds):
        remaining = self.started + seconds - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)

    def warm_up(self):
        print("Preparing ASF search", flush=True)
        self.click_text("a", "Супутникові дані")
        self.text_ready("Готова область")
        self.click_text("button", "Шукати знімки")
        self.text_ready("Знайдено знімків")
        print("Preparing classification", flush=True)
        self.click_text("a", "Класифікація")
        self.text_ready("Класифікувати")
        self.click_text("button", "Класифікувати")
        self.text_ready("Експорт")
        self.map_ready()
        self.tab("Статистика")
        self.text_ready("Середня впевненість")
        self.click_text("a", "Модель")
        self.text_ready("Macro-F1")
        self.click_text("a", "Класифікація")
        self.tab("Експорт")
        self.text_ready("GeoTIFF")
        self.click_text("a", "Огляд")
        self.text_ready("Що бачить радар")
        self.scroll(0, 0.2)
        time.sleep(1)

    def record(self, recorder):
        recorder.start()
        self.started = recorder.started
        print("00:00 Home", flush=True)
        self.until(8)
        self.scroll(360, 1.4)
        self.until(15)
        print("00:15 ASF search", flush=True)
        self.click_text("a", "Супутникові дані")
        self.text_ready("Знайдено знімків")
        self.scroll(0, 0.2)
        self.until(21)
        self.scroll(330, 1.2)
        self.until(28)
        self.tab("Хронологія")
        self.until(35)
        print("00:35 Classification", flush=True)
        self.click_text("a", "Класифікація")
        self.tab("Карта")
        self.scroll(0, 0.2)
        self.click_text("button", "Класифікувати")
        self.map_ready()
        self.until(43)
        self.scroll(320, 1.4)
        self.until(50)
        self.zoom_map()
        self.until(60)
        print("01:00 Statistics", flush=True)
        self.tab("Статистика")
        self.text_ready("Середня впевненість")
        self.scroll(0, 0.3)
        self.until(80)
        print("01:20 Model", flush=True)
        self.click_text("a", "Модель")
        self.text_ready("Macro-F1")
        self.scroll(0, 0.2)
        self.until(91)
        self.scroll(350, 1.3)
        self.until(100)
        print("01:40 Export", flush=True)
        self.click_text("a", "Класифікація")
        self.tab("Експорт")
        self.text_ready("GeoTIFF")
        self.scroll(0, 0.2)
        self.until(112)
        self.click_text("button", "CSV")
        self.until(115)
        print("01:55 Final map", flush=True)
        self.tab("Карта")
        self.map_ready()
        self.scroll(320, 1.2)
        self.until(122)
        self.zoom_map()
        self.until(130)
        recorder.stop()


def quality_check(video, source):
    png = WORK / "quality_encoded.png"
    (WORK / "quality_source.png").write_bytes(source)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", "2", "-i", str(video),
                    "-frames:v", "1", str(png)], check=True)
    ref = np.asarray(Image.open(io.BytesIO(source)).convert("RGB"), np.float32)[70:550, 400:1700]
    encoded = np.asarray(Image.open(png).convert("RGB"), np.float32)[70:550, 400:1700]
    weights = np.array([0.299, 0.587, 0.114], np.float32)
    ref_luma, encoded_luma = ref @ weights, encoded @ weights
    mse = float(np.mean((ref_luma - encoded_luma) ** 2))
    psnr = 10 * math.log10(255 ** 2 / max(mse, 1e-10))
    print(f"Text-region luminance fidelity: PSNR {psnr:.2f} dB", flush=True)
    if psnr < 40:
        raise RuntimeError("Encoded text differs too much from the lossless browser capture")
    return psnr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--ending", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    options = webdriver.ChromeOptions()
    for option in ["--headless=new", "--window-size=1920,1080", "--force-device-scale-factor=1",
                   "--hide-scrollbars", "--disable-background-timer-throttling", "--disable-renderer-backgrounding"]:
        options.add_argument(option)
    options.add_experimental_option("prefs", {"download.default_directory": str(WORK)})
    driver = webdriver.Chrome(options=options)
    recorder = None
    try:
        driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
            "width": WIDTH, "height": HEIGHT, "deviceScaleFactor": 1, "mobile": False
        })
        if args.ending:
            driver.get("http://localhost:8501/classify")
            demo = Demo(driver)
            demo.text_ready("Класифікувати")
            demo.click_text("button", "Класифікувати")
            demo.text_ready("Експорт")
            demo.map_ready()
            demo.scroll(320, 1)
            time.sleep(1)
            recorder = PNGRecorder(driver, WORK / "ending_hd.mp4")
            recorder.start()
            time.sleep(7)
            demo.zoom_map()
            time.sleep(8)
            recorder.stop()
            return
        driver.get("http://localhost:8501/")
        demo = Demo(driver)
        demo.text_ready("Що бачить радар")
        WebDriverWait(driver, 60).until(lambda d: d.execute_script(
            "return [...document.images].every(e=>e.complete && e.naturalWidth > 0)"))
        time.sleep(1)
        print("Viewport:", driver.execute_script("return [innerWidth,innerHeight,devicePixelRatio]"), flush=True)
        if args.test:
            output = WORK / "test_hd.mp4"
            recorder = PNGRecorder(driver, output)
            recorder.start()
            time.sleep(5)
            recorder.stop()
            quality_check(output, recorder.source)
        else:
            demo.warm_up()
            raw = WORK / "capture_1080p.mp4"
            recorder = PNGRecorder(driver, raw)
            demo.record(recorder)
            output = OUT / "SARMAN_1080p_без_звуку.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw),
                            "-t", "130", "-an", "-c:v", "copy", "-movflags", "+faststart", str(output)], check=True)
            psnr = quality_check(output, recorder.source)
            info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                                                       "-of", "json", str(output)]))
            assert len(info["streams"]) == 1
            stream = info["streams"][0]
            assert stream["width"] == WIDTH and stream["height"] == HEIGHT
            assert stream["r_frame_rate"] == "30/1"
            assert abs(float(info["format"]["duration"]) - 130) < 0.2
            (WORK / "quality.json").write_text(json.dumps({"text_psnr_db": psnr, "streams": info["streams"],
                                                          "duration": info["format"]["duration"]}, indent=2), encoding="utf-8")
            print(f"Final: {output}, {output.stat().st_size / 1e6:.1f} MB", flush=True)
    finally:
        if recorder and recorder.running:
            recorder.stop()
        driver.quit()


if __name__ == "__main__":
    main()
