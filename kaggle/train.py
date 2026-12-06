"""FA23-BCS-077 -- Food-101 training on Kaggle GPU T4 x2 with PyTorch DistributedDataParallel.

Two cases (decided automatically from the checkpoint dataset):
  * first run : no model.pt yet  -> ImageNet-pretrained ResNet-50, all of train.txt, EPOCHS_FIRST epochs
  * retrain   : model.pt exists  -> load it, EPOCHS_RETRAIN epochs on (new batch rows + 30,000 random train.txt)
Always: evaluate top-1 on the full test.txt, write /kaggle/working/model.pt and metrics.json.

Parallelism: torchrun starts one process per GPU, NCCL all-reduce of gradients (DDP), DistributedSampler
shards the data, evaluation is sharded across ranks and the correct/total counts are all-reduced.
The parent process (the Kaggle notebook kernel) only prepares data and relays the workers' log.
"""
import csv, glob, hashlib, io, json, math, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

# ------------------------------------------------------------------ settings
RUN_MODE = "auto"          # "auto" (first run / retrain), "bench" (1-GPU vs 2-GPU epoch time), "smoke" (tiny test)
STUDENT_ID = "FA23-BCS-077"
SEED = 162478611
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2
TRAIN_SHA = "80ca022718d99977e07abb74b75bf7d066d4145bb273d5c0778485358c73d58a"   # sha256 of my train.txt
TEST_SHA = "d7f29fa33d76f1bc5fe15af5057d18c9b7962618f04e5b853c1caa18b28a0e9b"    # sha256 of my test.txt
ARCH = "resnet50"
EPOCHS_FIRST = 15
EPOCHS_RETRAIN = 5
RETRAIN_EXTRA = 30000      # random train.txt images mixed into every retrain
BATCH_PER_GPU = 64
LR_FIRST, LR_RETRAIN = 0.02, 0.002
WEIGHT_DECAY = 1e-4
OUT = Path("/kaggle/working")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ------------------------------------------------------------------ split (identical to split.py)
def split(seed, food_dir, tr=0.70, te=0.20):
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


# ------------------------------------------------------------------ locate Kaggle inputs (mount path is not hard-coded)
def find_inputs():
    hits = [p for p in glob.glob("/kaggle/input/**/meta/classes.txt", recursive=True) if "__MACOSX" not in p]
    assert hits, "Food-101 meta/classes.txt not found under /kaggle/input"
    food = Path(hits[0]).parent.parent
    ckpt = [p for p in glob.glob("/kaggle/input/**/model.pt", recursive=True)]
    batches = sorted(glob.glob("/kaggle/input/**/batch_*.csv", recursive=True))
    runs = glob.glob("/kaggle/input/**/run.json", recursive=True)
    return food, (Path(ckpt[0]) if ckpt else None), batches, (Path(runs[0]) if runs else None)


# ------------------------------------------------------------------ data
# Reading Food-101 from the Kaggle dataset mount is latency-bound (~13 img/s per thread) but scales with threads
# (~1,700 img/s with 128 threads). So the parent process reads every JPEG it needs ONCE, in parallel, into a single
# shared byte buffer before forking the GPU workers; the workers (and their DataLoader workers) share it copy-on-write.
CACHE = {"buf": None, "off": None, "idx": {}}


def ensure_cache(ids, images_dir, threads=128):
    todo = sorted(set(ids) - CACHE["idx"].keys())
    if not todo:
        return
    t0 = time.time()
    def rd(i):
        with open(images_dir / f"{i}.jpg", "rb") as f:
            return f.read()
    with ThreadPoolExecutor(threads) as ex:
        blobs = list(ex.map(rd, todo, chunksize=64))
    old = [] if CACHE["buf"] is None else [CACHE["buf"]]
    base = 0 if CACHE["buf"] is None else len(CACHE["buf"])
    sizes = np.fromiter((len(b) for b in blobs), dtype=np.int64, count=len(blobs))
    starts = base + np.concatenate([[0], np.cumsum(sizes)[:-1]])
    CACHE["buf"] = np.frombuffer(b"".join([*(x.tobytes() for x in old), *blobs]), dtype=np.uint8)
    del blobs
    n0 = 0 if CACHE["off"] is None else len(CACHE["off"])
    new_off = np.stack([starts, starts + sizes], 1)
    CACHE["off"] = new_off if CACHE["off"] is None else np.concatenate([CACHE["off"], new_off])
    for k, i in enumerate(todo):
        CACHE["idx"][i] = n0 + k
    dt = time.time() - t0
    log(f"cached {len(todo)} images ({sizes.sum() / 1e9:.2f} GB) in {dt:.0f}s = {len(todo) / dt:.0f} img/s "
        f"[{threads} reader threads]; cache now {len(CACHE['idx'])} images")


class Food(Dataset):
    def __init__(self, items, images_dir, tf, draft):
        self.items, self.dir, self.tf, self.draft = items, images_dir, tf, draft

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, y = self.items[i]
        k = CACHE["idx"].get(image_id)
        if k is None:
            im = Image.open(self.dir / f"{image_id}.jpg")
        else:
            a, b = CACHE["off"][k]
            im = Image.open(io.BytesIO(CACHE["buf"][a:b].tobytes()))
        if self.draft:                 # fast JPEG decode at reduced scale (training only)
            im.draft("RGB", (320, 320))
        return self.tf(im.convert("RGB")), y


TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.35, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
EVAL_TF = transforms.Compose([         # identical to app/main.py
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model(num_classes, pretrained):
    if pretrained:
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        m = torchvision.models.resnet50(weights=None, num_classes=num_classes)
    return m


# ------------------------------------------------------------------ one DDP process per GPU
def worker(job, result_path):
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])   # set by torchrun
    dist.init_process_group("nccl")
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    torch.manual_seed(job["seed"] + rank)
    torch.backends.cudnn.benchmark = True
    images = Path(job["images"])
    classes = job["classes"]

    model = build_model(len(classes), pretrained=job["init"] is None)
    if job["init"]:
        sd = torch.load(job["init"], map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(sd)
    model = model.to(dev).to(memory_format=torch.channels_last)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank])

    workers = max(1, (os.cpu_count() or 2) // world)
    train_ds = Food(job["train_items"], images, TRAIN_TF, draft=True)
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=job["seed"])
    loader = DataLoader(train_ds, batch_size=BATCH_PER_GPU, sampler=sampler, num_workers=workers,
                        pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4)

    epochs = job["epochs"]
    opt = torch.optim.SGD(model.parameters(), lr=job["lr"], momentum=0.9, nesterov=True, weight_decay=WEIGHT_DECAY)
    steps = epochs * len(loader)
    warm = min(len(loader), steps // 10) if job["init"] is None else 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    epoch_secs = []
    t_train = time.time()
    for ep in range(epochs):
        sampler.set_epoch(ep)
        model.train()
        torch.cuda.synchronize(); t0 = time.time()
        seen, loss_sum = 0, 0.0
        for x, y in loader:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()       # DDP all-reduces gradient buckets here
            scaler.step(opt); scaler.update(); sched.step()
            seen += x.size(0); loss_sum += loss.item() * x.size(0)
        torch.cuda.synchronize(); dt = time.time() - t0
        epoch_secs.append(dt)
        if rank == 0:
            log(f"epoch {ep + 1}/{epochs}  world={world}  {dt:.1f}s  {seen * world / dt:.0f} img/s  "
                f"loss={loss_sum / max(1, seen):.3f}  lr={sched.get_last_lr()[0]:.5f}")
    train_secs = time.time() - t_train

    acc = None
    if job["evaluate"]:
        model.eval()
        shard = job["test_items"][rank::world]                     # disjoint shards, no padding
        test_loader = DataLoader(Food(shard, images, EVAL_TF, draft=False), batch_size=128,
                                 num_workers=workers, pin_memory=True)
        correct = torch.zeros(2, device=dev)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for x, y in test_loader:
                p = model(x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)).argmax(1)
                correct[0] += (p == y.to(dev)).sum(); correct[1] += y.numel()
        dist.all_reduce(correct)                                    # sum over both GPUs
        acc = (correct[0] / correct[1]).item()
        if rank == 0:
            log(f"test top-1 = {acc:.4f}  ({int(correct[0])}/{int(correct[1])})")

    if rank == 0:
        if job["save"]:
            torch.save({"arch": ARCH, "classes": classes, "state_dict": model.module.state_dict()}, OUT / "model.pt")
        json.dump({"accuracy": acc, "epoch_seconds": epoch_secs, "train_seconds": train_secs,
                   "world": world}, open(result_path, "w"))
    dist.barrier()
    dist.destroy_process_group()


CACHE_FILE, TMP = Path("/tmp/fa23_cache.bin"), Path("/tmp")


def script_path():
    """This file on disk (Kaggle runs scripts from /kaggle/src/script.py, through a notebook kernel)."""
    for p in (globals().get("__file__"), "/kaggle/src/script.py", *glob.glob("/kaggle/src/*.py")):
        if p and os.path.isfile(p) and "def worker(job, result_path)" in open(p, encoding="utf-8").read():
            return p
    import inspect, linecache                       # notebook cell: recover the source from linecache
    src = "".join(linecache.getlines(inspect.getsourcefile(worker)))
    if "def worker(job, result_path)" in src:
        p = "/tmp/fa23_train_script.py"
        open(p, "w", encoding="utf-8").write(src)
        return p
    raise RuntimeError("cannot locate the training script on disk")


def dump_cache():
    if CACHE.get("dumped") == len(CACHE["idx"]):
        return
    CACHE["buf"].tofile(CACHE_FILE)
    np.save(TMP / "fa23_cache_off.npy", CACHE["off"])
    ids = [None] * len(CACHE["idx"])
    for i, k in CACHE["idx"].items():
        ids[k] = i
    json.dump(ids, open(TMP / "fa23_cache_ids.json", "w"))
    CACHE["dumped"] = len(ids)


def load_cache():
    CACHE["buf"] = np.memmap(CACHE_FILE, dtype=np.uint8, mode="r")       # shared page cache, no copy per rank
    CACHE["off"] = np.load(TMP / "fa23_cache_off.npy")
    CACHE["idx"] = {i: k for k, i in enumerate(json.load(open(TMP / "fa23_cache_ids.json")))}


def launch(world, job, tag):
    """Run worker() on `world` GPUs with torchrun (a clean process tree; forking the notebook kernel deadlocks)."""
    t0 = time.time()
    ensure_cache([i for i, _ in job["train_items"]] + ([i for i, _ in job["test_items"]] if job["evaluate"] else []),
                 Path(job["images"]))
    dump_cache()
    job_path, result_path = TMP / f"fa23_job_{tag}.json", TMP / f"fa23_result_{tag}.json"
    json.dump(job, open(job_path, "w"))
    result_path.unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}",
           script_path(), "--ddp-worker", str(job_path), str(result_path)]
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2")
    log(f"launching {world} DDP process(es): torchrun --nproc_per_node={world}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in proc.stdout:                       # relay worker output into the Kaggle log
        print(line, end="", flush=True)
    if proc.wait() != 0 or not result_path.exists():
        raise RuntimeError(f"DDP workers failed (exit code {proc.returncode})")
    res = json.load(open(result_path))
    res["wall_seconds"] = time.time() - t0
    return res


# ------------------------------------------------------------------ main
def main():
    t_start = time.time()
    gpu_lines = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()
    n_gpu = len(gpu_lines)
    log(f"GPU count: {n_gpu}")
    for l in gpu_lines: log("  ", l)
    log(f"CPU count: {os.cpu_count()}  torch {torch.__version__}  torchvision {torchvision.__version__}  mode={RUN_MODE}")
    assert n_gpu >= 1, "no GPU attached -- enable GPU T4 x2"

    food, ckpt, batch_files, run_json = find_inputs()
    log(f"Food-101: {food}\n  checkpoint: {ckpt}\n  batches: {batch_files}\n  run.json: {run_json}")
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}

    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    assert hashlib.sha256("\n".join(train_ids).encode()).hexdigest() == TRAIN_SHA, "train split differs from train.txt"
    assert hashlib.sha256("\n".join(test_ids).encode()).hexdigest() == TEST_SHA, "test split differs from test.txt"
    log(f"split OK: train={len(train_ids)} test={len(test_ids)} (hashes match train.txt/test.txt)")
    test_set = set(test_ids)
    to_items = lambda ids: [(i, cidx[i.split("/")[0]]) for i in ids]
    test_items = to_items(test_ids)
    run = json.load(open(run_json)) if run_json else {"build": 0, "batch": "none"}

    base = dict(images=str(food / "images"), classes=classes, seed=SEED, test_items=test_items)
    if ckpt is None or RUN_MODE != "auto":      # download ImageNet weights once, before forking the GPU workers
        torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)

    if RUN_MODE == "bench":
        res = {}
        for w in sorted({1, n_gpu}):
            r = launch(w, dict(base, init=None, train_items=to_items(train_ids), epochs=1, lr=LR_FIRST,
                               evaluate=False, save=False), f"bench{w}")
            res[f"{w}_gpu_epoch_seconds"] = r["epoch_seconds"][0]
            log(f"BENCH {w} GPU(s): one epoch over {len(train_ids)} images = {r['epoch_seconds'][0]:.1f} s")
        if n_gpu > 1:
            s = res["1_gpu_epoch_seconds"] / res[f"{n_gpu}_gpu_epoch_seconds"]
            res.update(speedup=s, efficiency=s / n_gpu, karp_flatt=(1 / s - 1 / n_gpu) / (1 - 1 / n_gpu))
            log(f"BENCH speedup S={s:.3f}  efficiency E={s / n_gpu:.3f}  Karp-Flatt e={res['karp_flatt']:.3f}")
        json.dump(res, open(OUT / "bench.json", "w"), indent=2)
        return

    if RUN_MODE == "smoke":
        job = dict(base, init=None, train_items=to_items(random.Random(1).sample(train_ids, 2048)), epochs=1,
                   lr=LR_FIRST, evaluate=True, save=False, test_items=test_items[:: 40])
        r = launch(n_gpu, job, "smoke")
        log(f"SMOKE OK: {r}")
        return

    if ckpt is None:                                              # ---------- first run
        log(f"FIRST RUN: ImageNet-pretrained {ARCH}, {EPOCHS_FIRST} epochs on all {len(train_ids)} train images")
        job = dict(base, init=None, train_items=to_items(train_ids), epochs=EPOCHS_FIRST, lr=LR_FIRST,
                   evaluate=True, save=True)
        r = launch(n_gpu, job, "first")
        minutes = (time.time() - t_start) / 60
        metrics = {"accuracy": round(r["accuracy"], 4), "model_version": f"build-{run.get('build', 0)}",
                   "trained_on_batch": "none", "gpus": n_gpu, "train_minutes": round(minutes, 1),
                   "student_id": STUDENT_ID,
                   "arch": ARCH, "epochs": EPOCHS_FIRST, "epoch_seconds": [round(x, 1) for x in r["epoch_seconds"]]}
    else:                                                         # ---------- retrain
        prev = json.load(open(ckpt.parent / "metrics.json"))
        assert batch_files, "checkpoint exists but no batch_*.csv was found in the batch dataset"
        bfile = Path(batch_files[-1])
        rows, skipped = [], 0
        with open(bfile, newline="") as f:
            for row in csv.DictReader(f):
                iid, lab = row["image_id"].strip(), row["label"].strip()    # class always from the label column
                if lab not in cidx or iid in test_set or not (food / "images" / f"{iid}.jpg").exists():
                    skipped += 1; continue
                rows.append((iid, cidx[lab]))
        extra = random.Random(SEED + int(run.get("build", 0))).sample(train_ids, RETRAIN_EXTRA)
        items = rows + to_items(extra)
        log(f"RETRAIN: {bfile.name} rows={len(rows)} (skipped {skipped}) + {len(extra)} train.txt = {len(items)} images, "
            f"{EPOCHS_RETRAIN} epochs, starting from model with accuracy {prev['accuracy']}")
        job = dict(base, init=str(ckpt), train_items=items, epochs=EPOCHS_RETRAIN, lr=LR_RETRAIN,
                   evaluate=True, save=True)
        r = launch(n_gpu, job, "retrain")
        metrics = {"accuracy": round(r["accuracy"], 4), "model_version": f"build-{run.get('build', 0)}",
                   "trained_on_batch": bfile.stem, "gpus": prev["gpus"], "train_minutes": prev["train_minutes"],
                   "student_id": STUDENT_ID,
                   "arch": ARCH, "previous_accuracy": prev["accuracy"], "retrain_minutes": round((time.time() - t_start) / 60, 1),
                   "epoch_seconds": [round(x, 1) for x in r["epoch_seconds"]]}

    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
    log("metrics.json:", json.dumps(metrics))
    log(f"total kernel time {(time.time() - t_start) / 60:.1f} min")

    # Speedup measurement, first run only. It runs AFTER model.pt/metrics.json are written, so it is not part of
    # train_minutes and cannot lose the model if it fails. Same data, batch size and cache as the 2-GPU run.
    if ckpt is None and n_gpu > 1:
        try:
            r1 = launch(1, dict(base, init=None, train_items=to_items(train_ids), epochs=1, lr=LR_FIRST,
                                evaluate=False, save=False), "bench1")
            t1, tn = r1["epoch_seconds"][0], r["epoch_seconds"][0]   # epoch 1 vs epoch 1 (both include warm-up)
            s = t1 / tn
            bench = {"1_gpu_epoch_seconds": round(t1, 1), f"{n_gpu}_gpu_epoch_seconds": round(tn, 1),
                     f"{n_gpu}_gpu_steady_epoch_seconds": round(min(r["epoch_seconds"][1:] or [tn]), 1),
                     "speedup": round(s, 3), "efficiency": round(s / n_gpu, 3),
                     "karp_flatt": round((1 / s - 1 / n_gpu) / (1 - 1 / n_gpu), 3), "images": len(train_ids)}
            json.dump(bench, open(OUT / "bench.json", "w"), indent=2)
            log(f"BENCH 1 GPU epoch = {t1:.1f}s, {n_gpu} GPU epoch = {tn:.1f}s -> speedup S={s:.3f} "
                f"efficiency E={s / n_gpu:.3f} Karp-Flatt e={bench['karp_flatt']:.3f}")
        except Exception as e:                       # never fail the training run because of the benchmark
            log(f"BENCH skipped: {e!r}")


if __name__ == "__main__":
    if "--ddp-worker" in sys.argv:                 # started by torchrun, one process per GPU
        a = sys.argv[sys.argv.index("--ddp-worker") + 1:]
        load_cache()
        worker(json.load(open(a[0])), a[1])
    else:
        main()
