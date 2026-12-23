#!/usr/bin/env python3
import argparse
import threading
import time
from collections import deque

import joblib
import serial
import numpy as np
from flask import Flask, jsonify, render_template
from scipy import signal

from features import FS, extract_features, bandpass_notch
from tgam import TGAMPacketParser

app = Flask(__name__)
state_lock = threading.Lock()
state = {
    "emotion": "WAITING",
    "confidence": 0.0,
    "poor_signal": None,
    "signal_quality": "UNKNOWN",
    "connection": "DISCONNECTED",
    "model_status": "NOT LOADED",
    "sample_count": 0,
    "last_update": None,
    "raw_waveform": [],
    "packet_error_count": 0,
    "serial_port": "",
    "baud_rate": 57600,
    "sampling_rate": FS,
    "raw_min": None,
    "raw_max": None,
    "spectrum_hz": [],
    "spectrum_psd": [],
}


def serial_worker(port: str, baud: int, model_payload: dict | None) -> None:
    window_size = int(model_payload.get("window_seconds", 4.0) * FS) if model_payload else 4 * FS
    step_size = max(1, window_size // 2)
    buffer = deque(maxlen=window_size)
    waveform = deque(maxlen=512)
    parser = TGAMPacketParser()
    poor_signal = 255
    ser = None

    with state_lock:
        state["serial_port"] = port
        state["baud_rate"] = baud

    while True:
        if ser is None or not ser.is_open:
            try:
                ser = serial.Serial(port, baud, timeout=0.2)
                parser.reset()
                ser.reset_input_buffer()
                with state_lock:
                    state["connection"] = "CONNECTED"
                    state["emotion"] = "WAITING"
                    state["confidence"] = 0.0
                print(f"Bluetooth serial connected: {port}")
            except serial.SerialException:
                with state_lock:
                    state["connection"] = "RECONNECTING"
                    state["emotion"] = "WAITING"
                    state["confidence"] = 0.0
                time.sleep(5)
                continue

        try:
            data = ser.read(ser.in_waiting or 1)
            if not data:
                continue
            for kind, value in parser.feed(data):
                if kind == "poor_signal":
                    poor_signal = value
                    with state_lock:
                        state["poor_signal"] = poor_signal
                        state["signal_quality"] = "GOOD" if poor_signal == 0 else ("CHECK SIGNAL" if poor_signal < 100 else "POOR")
                    continue

                buffer.append(value)
                waveform.append(value)
                with state_lock:
                    state["sample_count"] += 1
                    state["raw_waveform"] = list(waveform)
                    state["raw_min"] = min(waveform)
                    state["raw_max"] = max(waveform)
                    state["packet_error_count"] = parser.get_stats()["checksum_errors"] + parser.get_stats()["invalid_packets"]

                if len(buffer) == window_size and state["sample_count"] % step_size == 0:
                    window = np.asarray(list(buffer), dtype=np.float64)
                    filtered = bandpass_notch(window, fs=FS)
                    if filtered.size >= 512:
                        freqs, psd = signal.welch(filtered, fs=FS, window="hann", nperseg=min(1024, filtered.size), noverlap=min(512, filtered.size // 2))
                        mask = (freqs >= 1.0) & (freqs <= 40.0)
                        with state_lock:
                            state["spectrum_hz"] = freqs[mask].round(3).tolist()
                            state["spectrum_psd"] = psd[mask].tolist()

                    if poor_signal > 100:
                        continue
                    features = extract_features(window, FS)
                    if model_payload is None:
                        continue
                    clf = model_payload["classifier"]
                    try:
                        prediction = clf.predict(features.reshape(1, -1))[0]
                        probabilities = clf.predict_proba(features.reshape(1, -1))[0]
                        confidence = float(max(probabilities))
                        with state_lock:
                            state["emotion"] = str(prediction).upper()
                            state["confidence"] = confidence
                            state["last_update"] = time.time()
                    except Exception as exc:
                        print("Prediction error:", exc)
        except (serial.SerialException, OSError):
            try:
                ser.close()
            except Exception:
                pass
            ser = None
            with state_lock:
                state["connection"] = "RECONNECTING"
                state["emotion"] = "WAITING"
                state["confidence"] = 0.0
                state["raw_waveform"] = []
            time.sleep(5)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    with state_lock:
        return jsonify(dict(state))


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-time TGAM EEG emotion dashboard")
    parser.add_argument("--port", default="/dev/rfcomm0", help="COM5 or /dev/rfcomm0")
    parser.add_argument("--baud", type=int, default=57600)
    parser.add_argument("--model", default="model/oileysivlerleg.joblib")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port-web", type=int, default=5000)
    args = parser.parse_args()

    model_payload = None
    try:
        model_payload = joblib.load(args.model)
        with state_lock:
            state["model_status"] = "LOADED"
        print(f"Model loaded: {args.model}")
    except Exception as exc:
        with state_lock:
            state["model_status"] = f"NOT LOADED ({exc})"
        print(f"WARNING: model not loaded: {exc}")

    thread = threading.Thread(target=serial_worker,
                              args=(args.port, args.baud, model_payload), daemon=True)
    thread.start()
    app.run(host=args.host, port=args.port_web, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
