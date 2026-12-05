"""FA23-BCS-077 -- Food-101 training on Kaggle GPU T4 x2 with PyTorch DistributedDataParallel.

Two cases (decided automatically from the checkpoint dataset):
  * first run : no model.pt yet  -> ImageNet-pretrained ResNet-50, all of train.txt, EPOCHS_FIRST epochs
  * retrain   : model.pt exists  -> load it, EPOCHS_RETRAIN epochs on (new batch rows + 30,000 random train.txt)
Always: evaluate top-1 on the full test.txt, write /kaggle/working/model.pt and metrics.json.

Parallelism: one process per GPU (fork), NCCL all-reduce of gradients (DDP), DistributedSampler shards
the data, evaluation is sharded across ranks and the correct/total counts are all-reduced.
"""
import csv, glob, hashlib, json, math, os, random, socket, subprocess, sys, time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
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
class Food(Dataset):
    def __init__(self, items, images_dir, tf, draft):
        self.items, self.dir, self.tf, self.draft = items, images_dir, tf, draft

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, y = self.items[i]
        im = Image.open(self.dir / f"{image_id}.jpg")
        if self.draft:                 # fast JPEG decode at reduced scale (training only)
            im.draft("RGB", (320, 320))
        return self.tf(im.convert("RGB")), y


TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.35, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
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
def worker(rank, world, job, result_path):
    os.environ["RANK"], os.environ["LOCAL_RANK"], os.environ["WORLD_SIZE"] = str(rank), str(rank), str(world)
    dist.init_process_group("nccl", rank=rank, world_size=world)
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


def launch(world, job, tag):
    """Fork one process per GPU (works in Kaggle scripts and notebooks, no __file__ needed)."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    with socket.socket() as s:
        s.bind(("", 0)); os.environ["MASTER_PORT"] = str(s.getsockname()[1])
    result_path = OUT / f".result_{tag}.json"
    t0 = time.time()
    mp.start_processes(worker, args=(world, job, str(result_path)), nprocs=world, start_method="fork", join=True)
    res = json.load(open(result_path)); result_path.unlink()
    res["wall_seconds"] = time.time() - t0
    return res


# ------------------------------------------------------------------ main
def main():
    t_start = time.time()
    gpu_lines = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()
    n_gpu = len(gpu_lines)          # counted without initialising CUDA in the parent (required before fork)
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


if __name__ == "__main__":
    main()
