"""Testing evidence for the report. Run from the project folder:

    python evidence.py parity  img1.jpg img2.jpg img3.jpg   # probabilities from the app's inference code
    python evidence.py unseen  img1.jpg img2.jpg img3.jpg   # same, formatted as a results table
    python evidence.py invalid                              # wrong file type, empty file, corrupt image, no file
    python evidence.py timing  img1.jpg                     # time for one prediction on this CPU
"""
import io
import statistics
import sys
import time

from app import app, detector


def show(paths):
    for p in paths:
        r = detector.predict_path(p)
        print(f"{p:32s} {r['label']:4s}  REAL={r['prob_real']:.4f}  FAKE={r['prob_fake']:.4f}  ({r['elapsed_ms']} ms)")


def invalid():
    c = app.test_client()
    cases = {
        "no file field": {},
        "wrong type (.txt)": {"image": (io.BytesIO(b"hello"), "notes.txt")},
        "empty file (.jpg)": {"image": (io.BytesIO(b""), "empty.jpg")},
        "corrupt image (.png)": {"image": (io.BytesIO(b"not really a png"), "fake.png")},
    }
    for name, data in cases.items():
        r = c.post("/predict", data=data, content_type="multipart/form-data")
        print(f"{name:22s} -> HTTP {r.status_code}: {r.get_json()['error']}")


def timing(path, runs=50):
    data = open(path, "rb").read()
    detector.predict_bytes(data)  # warm-up
    times = []
    for _ in range(runs):
        t = time.perf_counter(); detector.predict_bytes(data); times.append((time.perf_counter() - t) * 1000)
    print(f"{runs} runs: median {statistics.median(times):.1f} ms, mean {statistics.mean(times):.1f} ms, max {max(times):.1f} ms")


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd in ("parity", "unseen") and args: show(args)
    elif cmd == "invalid": invalid()
    elif cmd == "timing" and args: timing(args[0])
    else: print(__doc__)
