"""Grader-style self-check (FA23-BCS-077). Runs as a CPU Kaggle kernel with internet, where the images are local.

1. GET  APP/accuracy  -> check the 6 required keys, types, accuracy >= 0.70, student_id, gpus == 2, 30 <= train_minutes <= 90
2. POST APP/predict   -> 200 random images from MY test.txt split, field "image"; label must be a Food-101 class
3. /predict accuracy >= 0.65 and within 8 percentage points of the reported accuracy
"""
import glob, json, random, sys, time, urllib.request, uuid
from pathlib import Path

APP = "http://15.134.97.215:8000"
SEED = 162478611
STUDENT = "FA23-BCS-077"


def split(seed, food_dir, tr=0.70, te=0.20):        # identical to split.py
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


def post_image(path):
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{APP}/predict", data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req, timeout=60))


food = Path([p for p in glob.glob("/kaggle/input/**/meta/classes.txt", recursive=True) if "__MACOSX" not in p][0]).parent.parent
classes = {l.strip() for l in open(food / "meta/classes.txt") if l.strip()}
_, test, _ = split(SEED, food)

ok = True
def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    ok &= bool(cond)

acc = json.load(urllib.request.urlopen(f"{APP}/accuracy", timeout=30))
print("/accuracy ->", json.dumps(acc))
keys = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")
check(all(k in acc for k in keys), f"all 6 keys present {keys}")
check(isinstance(acc["accuracy"], float) and 0 <= acc["accuracy"] <= 1, "accuracy is a fraction")
check(acc["accuracy"] >= 0.70, f"accuracy {acc['accuracy']} >= 0.70")
check(acc["student_id"] == STUDENT, f"student_id == {STUDENT}")
check(acc["gpus"] == 2, "gpus == 2")
check(30 <= acc["train_minutes"] <= 90, f"30 <= train_minutes ({acc['train_minutes']}) <= 90")
check(isinstance(acc["model_version"], str) and isinstance(acc["trained_on_batch"], str), "model_version/trained_on_batch are strings")

sample = random.Random(int(time.time())).sample(test, 200)
right, bad_label, t0 = 0, 0, time.time()
for i, iid in enumerate(sample):
    r = post_image(food / "images" / f"{iid}.jpg")
    if i == 0: print("/predict example ->", json.dumps(r))
    bad_label += r.get("label") not in classes or not (0 <= r.get("confidence", -1) <= 1)
    right += r.get("label") == iid.split("/")[0]
pacc = right / len(sample)
print(f"/predict: {right}/200 correct = {pacc:.3f}  ({(time.time() - t0) / 200:.2f} s per image)")
check(bad_label == 0, "every label is a Food-101 class and confidence in [0,1]")
check(pacc >= 0.65, f"/predict accuracy {pacc:.3f} >= 0.65")
check(abs(pacc - acc["accuracy"]) <= 0.08, f"|{pacc:.3f} - {acc['accuracy']}| <= 0.08")
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
