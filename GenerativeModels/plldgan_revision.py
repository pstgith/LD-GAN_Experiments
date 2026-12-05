#!/usr/bin/env python3
"""
plldgan_revision.py - leakage-free, single-source pipeline for the PL-LDGAN study.

Written in response to the IEEE LATAM-T review (ID 10713, round 3). Every number
for the manuscript is produced here from saved per-image predictions and
fold-level CSVs, so tables cannot drift apart and the reviewer can re-run them.

Sub-commands (run in this order):
  split      5 repeated stratified 80/10/10 holdout splits -> splits.csv (image IDs + MD5 + pHash)
  audit      Overlap audit PLD <-> PlantVillage by MD5 and pHash -> audit_*.csv  (Reviewer A, point 1)
  train-gen  Train PL-LDGAN for one class on the TRAIN split of one repetition only
  generate   Generate N images, seeding ONLY from that repetition's TRAIN split  (point 3)
  gen-metrics FID / k-NN precision-recall / SSIM / LPIPS / NN-distances / duplicates per rep x class
  train-cls  Optuna (Bayesian, TPE) tuning on VAL, one final evaluation on TEST, zero-shot on
             native PlantVillage. Saves per-image predictions.
  tables     Rebuild every results table + statistics from the prediction/metric CSVs  (points 2, 4)
  turing     Fooling rate, per-evaluator counts, Cohen's kappa with Pe from marginals  (point 5)

Every command appends its full configuration, the git commit of this repository
and package versions to run_manifest.jsonl (point 3: "identify the exact configuration").

Dependencies: torch torchvision timm optuna pandas numpy scipy scikit-learn
              scikit-image imagehash pillow tqdm  (+ optional: lpips, torchmetrics[image])
"""
from __future__ import annotations

import argparse, hashlib, json, os, platform, random, subprocess, sys, time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")
CLASSES = ["EarlyBlight", "Healthy", "LateBlight"]  # canonical, alphabetical


# ============================================================================
# Utilities
# ============================================================================
def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def canon_class(name: str) -> str | None:
    n = name.lower().replace("_", "").replace(" ", "")
    if "early" in n: return "EarlyBlight"
    if "late" in n: return "LateBlight"
    if "healthy" in n: return "Healthy"
    return None


def list_images(root: str | Path) -> pd.DataFrame:
    """root/<class folder>/<image>. Folder names are mapped to canonical classes."""
    rows = []
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir(): continue
        cls = canon_class(d.name)
        if cls is None:
            print(f"[skip] folder not recognised as a class: {d}"); continue
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() in IMG_EXT:
                rows.append({"path": str(f), "cls": cls})
    if not rows: raise SystemExit(f"No images found under {root}")
    df = pd.DataFrame(rows)
    df["label"] = df["cls"].map(CLASSES.index)
    return df


def md5_file(p: str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def phash_file(p: str) -> str:
    import imagehash
    from PIL import Image
    return str(imagehash.phash(Image.open(p).convert("RGB")))


def phash_dist(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def add_hashes(df: pd.DataFrame) -> pd.DataFrame:
    from tqdm import tqdm
    df = df.copy()
    df["md5"] = [md5_file(p) for p in tqdm(df.path, desc="md5")]
    df["phash"] = [phash_file(p) for p in tqdm(df.path, desc="phash")]
    df["image_id"] = df["cls"] + "/" + df["path"].map(lambda p: Path(p).name)
    return df


def git_commit(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "not-a-git-checkout"


def write_manifest(out_dir: Path, command: str, cfg: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    versions = {}
    for mod in ["torch", "torchvision", "timm", "optuna", "numpy", "pandas", "scipy",
                "sklearn", "skimage", "imagehash", "lpips", "torchmetrics"]:
        try: versions[mod] = __import__(mod).__version__
        except Exception: pass
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "command": command, "config": cfg,
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "git_commit": git_commit(Path(__file__).resolve().parent),
           "python": sys.version.split()[0], "platform": platform.platform(),
           "versions": versions}
    with open(out_dir / "run_manifest.jsonl", "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


def nn_pairs(df_a: pd.DataFrame, df_b: pd.DataFrame, max_dist: int):
    """All (a,b) pairs with identical MD5 or pHash Hamming distance <= max_dist."""
    out = []
    b_md5 = df_b.groupby("md5")["image_id"].apply(list).to_dict()
    b_ph = np.array([int(h, 16) for h in df_b.phash], dtype=np.uint64)
    for _, r in df_a.iterrows():
        for bid in b_md5.get(r.md5, []):
            out.append({"a_id": r.image_id, "a_path": r.path, "b_id": bid, "kind": "exact_md5", "phash_dist": 0})
        x = np.uint64(int(r.phash, 16)) ^ b_ph
        d = np.array([bin(int(v)).count("1") for v in x])
        for j in np.where(d <= max_dist)[0]:
            if df_b.md5.iloc[j] == r.md5: continue
            out.append({"a_id": r.image_id, "a_path": r.path, "b_id": df_b.image_id.iloc[j],
                        "kind": "near_phash", "phash_dist": int(d[j])})
    return pd.DataFrame(out, columns=["a_id", "a_path", "b_id", "kind", "phash_dist"])


# ============================================================================
# 1. split
# ============================================================================
def cmd_split(a):
    from sklearn.model_selection import train_test_split
    df = add_hashes(list_images(a.data_root))
    dup = df[df.duplicated("md5", keep=False)]
    if len(dup):
        print(f"[warn] {len(dup)} files are byte-identical copies inside the dataset; "
              "keeping one copy of each so a duplicate cannot sit in both train and test.")
        dup.to_csv(Path(a.out) / "within_dataset_duplicates.csv", index=False)
        df = df.drop_duplicates("md5").reset_index(drop=True)
    rows = []
    for r in range(a.reps):
        seed = a.seed + r
        tr, ho = train_test_split(df, test_size=0.2, stratify=df.label, random_state=seed)
        va, te = train_test_split(ho, test_size=0.5, stratify=ho.label, random_state=seed)
        for name, part in [("train", tr), ("val", va), ("test", te)]:
            p = part.copy(); p["rep"] = r + 1; p["split"] = name; rows.append(p)
    out = pd.concat(rows, ignore_index=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(a.out) / "splits.csv", index=False)
    summ = out.groupby(["rep", "split", "cls"]).size().unstack(["split"]).fillna(0).astype(int)
    print(summ); summ.to_csv(Path(a.out) / "split_counts.csv")
    # sanity: no image in more than one split per repetition
    for r, g in out.groupby("rep"):
        assert g.groupby("md5").split.nunique().max() == 1, f"rep {r}: an image is in two splits"
    write_manifest(Path(a.out), "split", vars(a))
    print(f"[ok] wrote {Path(a.out)/'splits.csv'}")


# ============================================================================
# 2. audit  (PLD train/test vs PlantVillage)
# ============================================================================
def cmd_audit(a):
    sp = pd.read_csv(Path(a.out) / "splits.csv")
    ext = add_hashes(list_images(a.external_root))
    ext.to_csv(Path(a.out) / "external_hashes.csv", index=False)
    lines = []
    for r in sorted(sp.rep.unique()):
        tr = sp[(sp.rep == r) & (sp.split == "train")]
        pairs = nn_pairs(ext, tr, a.phash_max)
        pairs.to_csv(Path(a.out) / f"audit_rep{r}_external_vs_pldtrain.csv", index=False)
        n_ex = pairs[pairs.kind == "exact_md5"].a_id.nunique()
        n_nr = pairs[pairs.kind == "near_phash"].a_id.nunique()
        lines.append({"rep": r, "external_images": len(ext),
                      "external_exact_in_PLD_train": n_ex, "external_near_dup_of_PLD_train": n_nr})
        # also PLD train vs PLD test inside the repetition
        te = sp[(sp.rep == r) & (sp.split == "test")]
        pin = nn_pairs(te, tr, a.phash_max)
        pin.to_csv(Path(a.out) / f"audit_rep{r}_pldtest_vs_pldtrain.csv", index=False)
        lines[-1]["PLD_test_near_dup_of_PLD_train"] = pin.a_id.nunique()
    res = pd.DataFrame(lines); print(res.to_string(index=False))
    res.to_csv(Path(a.out) / "audit_summary.csv", index=False)
    # Native-only external test set: drop every external image that matches ANY PLD image
    allpld = sp.drop_duplicates("md5")
    bad = set(nn_pairs(ext, allpld, a.phash_max).a_id)
    native = ext[~ext.image_id.isin(bad)]
    native.to_csv(Path(a.out) / "external_native_only.csv", index=False)
    print(f"[ok] native-only external set: {len(native)} of {len(ext)} images "
          f"({len(bad)} removed as PLD-derived). Per class:\n{native.cls.value_counts()}")
    write_manifest(Path(a.out), "audit", vars(a))


# ============================================================================
# 3. PL-LDGAN model (architecture of GenerativeModels/FoldWisePL-LDGAN_PLD.ipynb)
# ============================================================================
@dataclass
class GenCfg:
    img_size: int = 256
    latent_ch: int = 128
    timesteps: int = 200
    beta_start: float = 1e-4
    beta_end: float = 0.02
    epochs: int = 100
    batch: int = 8
    lr: float = 2e-4
    # loss weights - these MUST be the ones printed in the manuscript (Eq. 12-13)
    w: dict = field(default_factory=lambda: {"rec_mse": 0.8, "perc": 0.25, "diff": 0.3,
                                             "adv": 0.25, "fm": 0.1, "latent_l2": 0.0})


def build_gen(cfg: GenCfg, pretrained_vgg=True):
    import torch
    from torch import nn
    import torch.nn.functional as F
    C = cfg.latent_ch

    class Encoder(nn.Module):
        def __init__(s):
            super().__init__()
            s.c1, s.c2, s.c3 = nn.Conv2d(3, 64, 4, 2, 1), nn.Conv2d(64, 128, 4, 2, 1), nn.Conv2d(128, C, 3, 1, 1)
        def forward(s, x):
            x1 = F.relu(s.c1(x)); x2 = F.relu(s.c2(x1)); return F.relu(s.c3(x2)), x1, x2

    class Decoder(nn.Module):
        def __init__(s):
            super().__init__()
            s.lat = nn.Sequential(nn.Conv2d(C + 128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU())
            s.up1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
            s.c1 = nn.Sequential(nn.Conv2d(128, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU())
            s.up2 = nn.ConvTranspose2d(64, 32, 4, 2, 1)
            s.ref = nn.Sequential(nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 3, 3, 1, 1))
        def forward(s, z, x1, x2):
            x = s.up1(s.lat(torch.cat([z, x2], 1)))
            x = s.up2(s.c1(torch.cat([x, x1], 1)))
            return torch.tanh(s.ref(x))

    class LatentUNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.emb = nn.Embedding(cfg.timesteps, C)
            s.net = nn.Sequential(nn.Conv2d(C, C, 3, 1, 1), nn.SiLU(), nn.Conv2d(C, C, 3, 1, 1), nn.SiLU(),
                                  nn.Conv2d(C, C, 3, 1, 1))
        def forward(s, z, t): return s.net(z + s.emb(t).view(-1, C, 1, 1))

    class PatchD(nn.Module):
        def __init__(s):
            super().__init__()
            s.c = nn.ModuleList([nn.Conv2d(3, 32, 4, 2, 1), nn.Conv2d(32, 64, 4, 2, 1), nn.Conv2d(64, 128, 4, 2, 1)])
            s.out = nn.Conv2d(128, 1, 4, 1, 0)
        def forward(s, x):
            feats = []
            for c in s.c:
                x = F.leaky_relu(c(x), 0.2); feats.append(x)
            return s.out(x), feats

    vgg = None
    if cfg.w.get("perc", 0) > 0:
        from torchvision import models
        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained_vgg else None
        vgg = models.vgg16(weights=weights).features[:23].eval()
        for p in vgg.parameters(): p.requires_grad = False
    return Encoder(), Decoder(), LatentUNet(), PatchD(), vgg


class ImgDS:
    def __init__(self, paths, size, labels=None, tf=None):
        from torchvision import transforms as T
        self.paths, self.labels = list(paths), None if labels is None else list(labels)
        self.tf = tf or T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        from PIL import Image
        x = self.tf(Image.open(self.paths[i]).convert("RGB"))
        return x if self.labels is None else (x, self.labels[i])


def schedule(cfg: GenCfg, device):
    import torch
    betas = torch.linspace(cfg.beta_start, cfg.beta_end, cfg.timesteps, device=device)
    alphas = 1 - betas
    return betas, alphas, torch.cumprod(alphas, 0)


def cmd_train_gen(a):
    import torch, torch.nn.functional as F
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    seed_all(a.seed)
    cfg = GenCfg(epochs=a.epochs, batch=a.batch, timesteps=a.timesteps, img_size=a.img_size)
    if a.weights: cfg.w.update(json.loads(a.weights))
    sp = pd.read_csv(Path(a.out) / "splits.csv")
    paths = sp[(sp.rep == a.rep) & (sp.split == "train") & (sp.cls == a.cls)].path.tolist()
    assert paths, "no training images for this rep/class"
    print(f"[train-gen] rep {a.rep} class {a.cls}: {len(paths)} TRAIN images only")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E, G, U, D, vgg = [m.to(dev) if m is not None else None for m in build_gen(cfg, not a.no_pretrained)]
    optG = torch.optim.Adam([*E.parameters(), *G.parameters(), *U.parameters()], lr=cfg.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    bce = torch.nn.BCEWithLogitsLoss()
    _, _, ah = schedule(cfg, dev)
    dl = DataLoader(ImgDS(paths, cfg.img_size), batch_size=cfg.batch, shuffle=True,
                    num_workers=a.workers, drop_last=len(paths) > cfg.batch)
    w = cfg.w; log = []
    for ep in range(cfg.epochs):
        E.train(); G.train(); U.train(); D.train()
        for x in tqdm(dl, desc=f"ep{ep+1}", leave=False):
            x = x.to(dev)
            z, x1, x2 = E(x); xr = G(z, x1, x2)
            # --- discriminator step (on detached reconstruction) ---
            pr, _ = D(x); pf, _ = D(xr.detach())
            ld = 0.5 * (bce(pr, torch.ones_like(pr)) + bce(pf, torch.zeros_like(pf)))
            optD.zero_grad(); ld.backward(); optD.step()
            # --- generator / encoder / diffusion step ---
            t = torch.randint(0, cfg.timesteps, (z.size(0),), device=dev)
            eps = torch.randn_like(z); a_t = ah[t].view(-1, 1, 1, 1)
            l = {"rec_mse": F.mse_loss(xr, x),
                 "diff": F.mse_loss(U(a_t.sqrt() * z + (1 - a_t).sqrt() * eps, t), eps),
                 "latent_l2": (z ** 2).mean()}
            pf, ff = D(xr)
            with torch.no_grad(): _, fr = D(x)
            l["adv"] = bce(pf, torch.ones_like(pf))
            l["fm"] = sum(F.l1_loss(a_, b_) for a_, b_ in zip(ff, fr))
            l["perc"] = F.l1_loss(vgg((xr + 1) / 2), vgg((x + 1) / 2)) if vgg is not None else torch.zeros((), device=dev)
            lg = sum(w[k] * l[k] for k in w)
            optG.zero_grad(); lg.backward(); optG.step()
        rec = {"epoch": ep + 1, "L_D": float(ld), "L_total": float(lg), **{k: float(v) for k, v in l.items()}}
        log.append(rec); print(rec)
    od = Path(a.out) / "gen" / f"rep{a.rep}" / a.cls
    od.mkdir(parents=True, exist_ok=True)
    torch.save({"E": E.state_dict(), "G": G.state_dict(), "U": U.state_dict(), "D": D.state_dict(),
                "cfg": asdict(cfg)}, od / "plldgan.pt")
    pd.DataFrame(log).to_csv(od / "train_log.csv", index=False)
    write_manifest(Path(a.out), "train-gen", {**vars(a), "gen_cfg": asdict(cfg)})
    print(f"[ok] checkpoint {od/'plldgan.pt'}")


def cmd_generate(a):
    """
    mode=perturb : z = E(x_seed) + sigma*N(0,I); x_hat = G(z, skips(x_seed))     (what the notebooks did)
    mode=sdedit  : z_t0 = sqrt(ah_t0) E(x_seed) + sqrt(1-ah_t0) eps; reverse DDPM with U from t0 to 0;
                   x_hat = G(z_0, skips(x_seed))  (uses the trained diffusion UNet)
    In BOTH modes x_seed is drawn ONLY from this repetition's TRAIN split. Algorithm 2 in the
    manuscript must describe the mode used; neither starts from pure Gaussian noise, because the
    decoder takes skip features from a real image.
    """
    import torch
    from torchvision.utils import save_image
    from tqdm import tqdm
    seed_all(a.seed + 1000 * a.rep)
    od = Path(a.out) / "gen" / f"rep{a.rep}" / a.cls
    ck = torch.load(od / "plldgan.pt", map_location="cpu")
    cfg = GenCfg(**{k: v for k, v in ck["cfg"].items()})
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_noperc = GenCfg(**{**asdict(cfg), "w": {**cfg.w, "perc": 0}})
    E, G, U, _, _ = build_gen(cfg_noperc, False)
    for m, k in [(E, "E"), (G, "G"), (U, "U")]: m.load_state_dict(ck[k]); m.to(dev).eval()
    betas, alphas, ah = schedule(cfg, dev)
    sp = pd.read_csv(Path(a.out) / "splits.csv")
    seeds = sp[(sp.rep == a.rep) & (sp.split == "train") & (sp.cls == a.cls)].reset_index(drop=True)
    ds = ImgDS(seeds.path, cfg.img_size)
    gd = od / f"generated_{a.mode}"; gd.mkdir(exist_ok=True)
    rec, t0 = [], int(round(a.strength * (cfg.timesteps - 1)))
    for i in tqdm(range(a.n), desc="generate"):
        j = random.randrange(len(seeds))
        x = ds[j].unsqueeze(0).to(dev)
        with torch.no_grad():
            z, x1, x2 = E(x)
            if a.mode == "perturb":
                z = z + a.sigma * torch.randn_like(z)
            else:
                z = ah[t0].sqrt() * z + (1 - ah[t0]).sqrt() * torch.randn_like(z)
                for t in range(t0, -1, -1):
                    tt = torch.full((1,), t, device=dev, dtype=torch.long)
                    eps = U(z, tt)
                    z = (z - betas[t] / (1 - ah[t]).sqrt() * eps) / alphas[t].sqrt()
                    if t > 0:
                        var = betas[t] * (1 - ah[t - 1]) / (1 - ah[t])
                        z = z + var.sqrt() * torch.randn_like(z)
            xh = G(z, x1, x2)
        fn = gd / f"{a.cls}_rep{a.rep}_{i:05d}.png"
        save_image((xh[0] + 1) / 2, fn)
        rec.append({"gen_path": str(fn), "seed_image_id": seeds.image_id[j], "seed_path": seeds.path[j]})
    pd.DataFrame(rec).to_csv(gd / "provenance.csv", index=False)
    write_manifest(Path(a.out), "generate", {**vars(a), "t0": t0, "gen_cfg": asdict(cfg)})
    print(f"[ok] {a.n} images in {gd} (seed image of every output in provenance.csv)")


# ============================================================================
# 4. gen-metrics
# ============================================================================
class FeatNet:
    """ResNet50 (ImageNet) pooled features for NN distances and k-NN precision/recall."""
    def __init__(self, dev, pretrained=True):
        import torch
        from torchvision import models
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = torch.nn.Identity(); self.m = m.to(dev).eval(); self.dev = dev
    def __call__(self, paths, bs=32):
        import torch
        from torchvision import transforms as T
        tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        ds = ImgDS(paths, 224, tf=tf); out = []
        with torch.no_grad():
            for i in range(0, len(ds), bs):
                x = torch.stack([ds[k] for k in range(i, min(i + bs, len(ds)))]).to(self.dev)
                out.append(self.m(x).cpu().numpy())
        return np.concatenate(out)


def _cos_nn(A, B, same=False):
    A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True)
    S = A @ B.T
    if same: np.fill_diagonal(S, -np.inf)
    return 1 - S.max(1)


def _knn_pr(real, fake, k=3):
    """Kynkaanniemi et al. 2019 improved precision / recall."""
    from sklearn.metrics import pairwise_distances
    def radii(X):
        d = pairwise_distances(X); np.fill_diagonal(d, np.inf); return np.sort(d, 1)[:, k - 1]
    rr, rf = radii(real), radii(fake)
    d_fr = pairwise_distances(fake, real)
    prec = float((d_fr <= rr[None, :]).any(1).mean())
    rec = float((d_fr.T <= rf[None, :]).any(1).mean())
    return prec, rec


def _dist_stats(x, prefix):
    q = np.percentile(x, [1, 5, 10, 25, 50, 75])
    x = np.asarray(x, float); q = q.astype(float)
    return {f"{prefix}_mean": float(x.mean()), f"{prefix}_sd": float(x.std(ddof=1)), f"{prefix}_median": q[4],
            f"{prefix}_iqr": q[5] - q[3], f"{prefix}_p1": q[0], f"{prefix}_p5": q[1], f"{prefix}_p10": q[2]}


def cmd_gen_metrics(a):
    import torch
    from PIL import Image
    from skimage.metrics import structural_similarity as ssim
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(a.seed)
    sp = pd.read_csv(Path(a.out) / "splits.csv")
    fnet = FeatNet(dev, not a.no_pretrained)
    try:
        import lpips; lp = lpips.LPIPS(net="alex").to(dev)
    except Exception:
        lp = None; print("[warn] lpips not installed - LPIPS skipped")
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance as FID
    except Exception:
        FID = None; print("[warn] torchmetrics[image] not installed - FID skipped")
    rows = []
    for gen_dir in sorted(Path(a.out).glob(a.pattern)):
        prov = pd.read_csv(gen_dir / "provenance.csv") if (gen_dir / "provenance.csv").exists() else \
            pd.DataFrame({"gen_path": [str(p) for p in sorted(gen_dir.glob("*")) if p.suffix.lower() in IMG_EXT]})
        rep = int(next(p for p in gen_dir.parts if p.startswith("rep"))[3:])
        cls = canon_class(gen_dir.parent.name) or canon_class(gen_dir.name)
        method = a.method
        real = sp[(sp.rep == rep) & (sp.split == "train") & (sp.cls == cls)]
        g = prov.sample(min(a.n, len(prov)), random_state=a.seed)
        r = real.sample(min(a.n, len(real)), random_state=a.seed)
        Fg, Fr = fnet(g.gen_path.tolist()), fnet(r.path.tolist())
        row = {"method": method, "rep": rep, "cls": cls, "n_gen": len(g), "n_real": len(r)}
        row["knn_precision"], row["knn_recall"] = _knn_pr(Fr, Fg)
        gr, gg, rr = _cos_nn(Fg, Fr), _cos_nn(Fg, Fg, True), _cos_nn(Fr, Fr, True)
        row.update(_dist_stats(gr, "G2R")); row.update(_dist_stats(gg, "G2G")); row.update(_dist_stats(rr, "R2R"))
        # duplicates: generated vs ALL training images of that class
        gh = pd.DataFrame({"image_id": g.gen_path, "path": g.gen_path,
                           "md5": [md5_file(p) for p in g.gen_path], "phash": [phash_file(p) for p in g.gen_path]})
        pairs = nn_pairs(gh, real, a.phash_max)
        row["exact_dup_rate"] = pairs[pairs.kind == "exact_md5"].a_id.nunique() / len(g)
        row["near_dup_rate"] = pairs.a_id.nunique() / len(g)
        # SSIM / LPIPS: generated image vs its own seed image (fidelity to source / copy risk)
        if "seed_path" in g:
            ss, ll = [], []
            for gp, spth in zip(g.gen_path, g.seed_path):
                A = np.asarray(Image.open(gp).convert("RGB").resize((256, 256)))
                B = np.asarray(Image.open(spth).convert("RGB").resize((256, 256)))
                ss.append(ssim(A, B, channel_axis=2, data_range=255))
                if lp is not None:
                    ta = torch.tensor(A).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)
                    tb = torch.tensor(B).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)
                    with torch.no_grad(): ll.append(float(lp(ta, tb)))
            row["ssim_vs_seed"] = float(np.mean(ss))
            if ll: row["lpips_vs_seed"] = float(np.mean(ll))
        if lp is not None:  # diversity: LPIPS between random generated pairs
            idx = rng.choice(len(g), size=(min(500, len(g)), 2))
            vals = []
            for i, j in idx:
                if i == j: continue
                A = np.asarray(Image.open(g.gen_path.iloc[i]).convert("RGB").resize((256, 256)))
                B = np.asarray(Image.open(g.gen_path.iloc[j]).convert("RGB").resize((256, 256)))
                ta = torch.tensor(A).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)
                tb = torch.tensor(B).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)
                with torch.no_grad(): vals.append(float(lp(ta, tb)))
            row["lpips_diversity_G2G"] = float(np.mean(vals))
        if FID is not None:
            fid = FID(feature=2048, normalize=True).to(dev)
            for paths, real_flag in [(r.path, True), (g.gen_path, False)]:
                for i in range(0, len(paths), 32):
                    x = torch.stack([torch.tensor(np.asarray(Image.open(p).convert("RGB").resize((299, 299))))
                                     .permute(2, 0, 1).float() / 255 for p in paths.iloc[i:i + 32]]).to(dev)
                    fid.update(x, real=real_flag)
            row["FID_vs_train"] = float(fid.compute())
        rows.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    out = Path(a.out) / "results" / f"gen_metrics_{a.method}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    write_manifest(Path(a.out), "gen-metrics", vars(a))
    print(f"[ok] {out}")


# ============================================================================
# 5. train-cls
# ============================================================================
TIMM_NAMES = {"AlexNet": None, "DenseNet201": "densenet201", "EfficientNetB0": "efficientnet_b0",
              "VGG19": "vgg19_bn", "InceptionV4": "inception_v4", "Xception": "legacy_xception",
              "ResNet50": "resnet50", "MobileNetV1": "mobilenetv1_100"}


def make_classifier(name, n_cls, pretrained, dropout):
    import torch
    if name == "AlexNet":
        from torchvision import models
        m = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, n_cls)
        m.classifier[0].p = m.classifier[3].p = dropout
        return m
    import timm
    return timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=n_cls, drop_rate=dropout)


def _run_epochs(model, tr_dl, va_dl, lr, wd, epochs, dev, patience=3):
    import torch, copy
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    lossf = torch.nn.CrossEntropyLoss(); best, best_state, bad = -1, None, 0
    for _ in range(epochs):
        model.train()
        for x, y in tr_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); lossf(model(x), y).backward(); opt.step()
        sched.step()
        acc = (predict(model, va_dl, dev)[0].argmax(1) == np.array(va_dl.dataset.labels)).mean()
        if acc > best: best, best_state, bad = acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state); return best


def predict(model, dl, dev):
    import torch
    model.eval(); P = []
    with torch.no_grad():
        for x, _ in dl: P.append(torch.softmax(model(x.to(dev)), 1).cpu().numpy())
    return np.concatenate(P), None


def cmd_train_cls(a):
    import torch, optuna
    from torch.utils.data import DataLoader
    from torchvision import transforms as T
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = pd.read_csv(Path(a.out) / "splits.csv")
    S = sp[sp.rep == a.rep]
    tr = S[S.split == "train"][["path", "label", "image_id"]].assign(source="real")
    # ---- build classifier training set for this method ----
    if a.method == "replication":
        rng = np.random.default_rng(a.seed + a.rep)
        extra = [tr[tr.label == c].sample(a.n_extra, replace=True, random_state=int(rng.integers(1e9)))
                 for c in range(len(CLASSES))]
        tr = pd.concat([tr, *[e.assign(source="replica") for e in extra]], ignore_index=True)
    elif a.method != "traditional":
        assert a.synthetic, "--synthetic pattern needed, e.g. 'runs/gen/rep{rep}/{cls}/generated_sdedit'"
        for c in CLASSES:
            d = Path(a.synthetic.format(rep=a.rep, cls=c))
            files = sorted(p for p in d.glob("*") if p.suffix.lower() in IMG_EXT)[: a.n_extra]
            assert files, f"no synthetic images in {d}"
            tr = pd.concat([tr, pd.DataFrame({"path": list(map(str, files)), "label": CLASSES.index(c),
                                              "image_id": [f.name for f in files], "source": "synthetic"})])
    va, te = S[S.split == "val"], S[S.split == "test"]
    print(f"[train-cls] rep {a.rep} {a.method} {a.classifier}: train {len(tr)} "
          f"({(tr.source!='real').sum()} added) | val {len(va)} | test {len(te)}")
    size = 299 if a.classifier in ("InceptionV4", "Xception") else 224
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_tr = T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                       T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), norm])
    tf_ev = T.Compose([T.Resize((size, size)), T.ToTensor(), norm])
    mk = lambda df, tf, sh: DataLoader(ImgDS(df.path, size, df.label, tf), batch_size=a.batch,
                                       shuffle=sh, num_workers=a.workers)
    tr_dl, va_dl, te_dl = mk(tr, tf_tr, True), mk(va, tf_ev, False), mk(te, tf_ev, False)

    def objective(trial):
        seed_all(a.seed + a.rep)
        lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        do = trial.suggest_float("dropout", 0.0, 0.5)
        m = make_classifier(a.classifier, len(CLASSES), not a.no_pretrained, do).to(dev)
        return _run_epochs(m, tr_dl, va_dl, lr, wd, a.tune_epochs, dev)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=a.seed + a.rep))
    study.optimize(objective, n_trials=a.trials)
    bp = study.best_params; print("[best params on VAL]", bp)
    seed_all(a.seed + a.rep)
    model = make_classifier(a.classifier, len(CLASSES), not a.no_pretrained, bp["dropout"]).to(dev)
    _run_epochs(model, tr_dl, va_dl, bp["lr"], bp["weight_decay"], a.epochs, dev)
    # ---- one evaluation on the isolated TEST split ----
    od = Path(a.out) / "predictions"; od.mkdir(parents=True, exist_ok=True)
    def dump(df, dl, evalset):
        P, _ = predict(model, dl, dev)
        out = pd.DataFrame({"evalset": evalset, "rep": a.rep, "method": a.method, "classifier": a.classifier,
                            "image_id": df.image_id.values, "y_true": df.label.values, "y_pred": P.argmax(1)})
        for k, c in enumerate(CLASSES): out[f"p_{c}"] = P[:, k]
        return out
    preds = [dump(te, te_dl, "PLD_test")]
    # ---- zero-shot external evaluation: NO fine-tuning on PlantVillage ----
    ext_csv = Path(a.out) / "external_native_only.csv"
    if ext_csv.exists():
        ex = pd.read_csv(ext_csv)
        preds.append(dump(ex, mk(ex, tf_ev, False), "PlantVillage_native_zeroshot"))
    out = pd.concat(preds)
    fn = od / f"pred_{a.method}_{a.classifier}_rep{a.rep}.csv"; out.to_csv(fn, index=False)
    json.dump({"best_params": bp, "val_best": study.best_value}, open(fn.with_suffix(".hparams.json"), "w"), indent=1)
    for ev, g in out.groupby("evalset"):
        print(f"  {ev}: accuracy {(g.y_true == g.y_pred).mean():.4f}")
    write_manifest(Path(a.out), "train-cls", {**vars(a), "best_params": bp})


# ============================================================================
# 6. tables + statistics
# ============================================================================
def _metrics(g):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    p, r, f, _ = precision_recall_fscore_support(g.y_true, g.y_pred, average="macro",
                                                 labels=range(len(CLASSES)), zero_division=0)
    return pd.Series({"Accuracy": 100 * accuracy_score(g.y_true, g.y_pred),
                      "Precision": 100 * p, "Recall": 100 * r, "F1": 100 * f})


def _holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def cmd_tables(a):
    from scipy import stats
    from sklearn.metrics import confusion_matrix
    R = Path(a.out) / "results"; R.mkdir(parents=True, exist_ok=True)
    files = sorted((Path(a.out) / "predictions").glob("pred_*.csv"))
    assert files, "no prediction files"
    P = pd.concat(map(pd.read_csv, files), ignore_index=True)
    notes = ["AGGREGATION: macro-averaged Precision, Recall and F1 are computed from the per-image predictions "
             "of each repetition (sklearn, average='macro'), then averaged over repetitions. Averaged F1 is "
             "therefore NOT the harmonic mean of the averaged Precision and Recall."]
    for ev, E in P.groupby("evalset"):
        fold = pd.DataFrame([{"method": m_, "classifier": c_, "rep": r_, **_metrics(g)} for (m_, c_, r_), g in E.groupby(["method", "classifier", "rep"])])
        fold.to_csv(R / f"{ev}_foldwise.csv", index=False)
        summ = fold.groupby(["method", "classifier"])[["Accuracy", "Precision", "Recall", "F1"]].agg(["mean", "std"])
        summ.round(2).to_csv(R / f"{ev}_mean_sd.csv")
        wide = fold.groupby(["classifier", "method"])[["Accuracy", "Precision", "Recall", "F1"]].mean().unstack("method")
        avg = fold.groupby(["method", "rep"])[["Accuracy", "Precision", "Recall", "F1"]].mean().groupby("method").mean()
        wide.loc["Average"] = avg.T.stack().reindex(wide.columns).values
        wide.round(2).to_csv(R / f"{ev}_table.csv")
        # consistency check: "Average" row must equal mean of fold-wise rows
        chk = fold.groupby("method")[["Accuracy", "F1"]].mean()
        for m_ in chk.index:
            assert abs(chk.loc[m_, "Accuracy"] - wide.loc["Average", ("Accuracy", m_)]) < 1e-9
        # mean row-normalised confusion matrices (over reps x classifiers)
        cms = {}
        for (m_, c_, r_), g in E.groupby(["method", "classifier", "rep"]):
            cm = confusion_matrix(g.y_true, g.y_pred, labels=range(len(CLASSES))).astype(float)
            cms.setdefault(m_, []).append(cm / cm.sum(1, keepdims=True).clip(min=1))
        cmm = pd.concat({m_: pd.DataFrame(100 * np.mean(v, 0), index=pd.Index(CLASSES, name="true"),
                                          columns=[f"pred_{c}" for c in CLASSES]) for m_, v in cms.items()},
                        names=["method"])
        cmm.round(2).to_csv(R / f"{ev}_confusion_mean_normalised.csv")
        # ---- statistics: experimental unit = (classifier, repetition) pair ----
        if a.ref in fold.method.unique() and fold.method.nunique() > 1:
            rows = []
            for metric in ["Accuracy", "Precision", "Recall", "F1"]:
                Wd = fold.pivot_table(index=["classifier", "rep"], columns="method", values=metric).dropna()
                fr = stats.friedmanchisquare(*[Wd[c] for c in Wd.columns]) if Wd.shape[1] >= 3 else None
                others = [c for c in Wd.columns if c != a.ref]
                pt = [stats.ttest_rel(Wd[a.ref], Wd[o]).pvalue for o in others]
                pw = [stats.wilcoxon(Wd[a.ref], Wd[o]).pvalue for o in others]
                for o, p1, p2, h1, h2 in zip(others, pt, pw, _holm(pt), _holm(pw)):
                    rows.append({"metric": metric, "comparison": f"{a.ref} vs {o}", "n_pairs": len(Wd),
                                 "mean_diff": (Wd[a.ref] - Wd[o]).mean(),
                                 "paired_t_p": p1, "paired_t_p_holm": h1,
                                 "wilcoxon_p": p2, "wilcoxon_p_holm": h2,
                                 "friedman_omnibus_chi2": None if fr is None else fr.statistic,
                                 "friedman_omnibus_p": None if fr is None else fr.pvalue,
                                 "k_methods": Wd.shape[1]})
            pd.DataFrame(rows).to_csv(R / f"{ev}_statistics.csv", index=False)
            notes.append(f"[{ev}] STATISTICS: unit = one (classifier, repetition) pair, n = "
                         f"{rows[0]['n_pairs']} paired observations per comparison. Friedman is a single omnibus "
                         "test across all methods (same p-value for every comparison of a metric - report it "
                         "once). Pairwise post-hoc: paired t-test and Wilcoxon signed-rank, Holm-adjusted for "
                         f"{len(others)} comparisons per metric.")
    # ---- generative metrics ----
    gm = sorted(R.glob("gen_metrics_*.csv"))
    if gm:
        G = pd.concat(map(pd.read_csv, gm), ignore_index=True)
        keep = [c for c in G.columns if c not in ("method", "rep", "cls")]
        G.groupby(["method", "cls"])[keep].mean().round(4).to_csv(R / "gen_metrics_by_class.csv")
        G.groupby(["method"])[keep].mean().round(4).to_csv(R / "gen_metrics_overall.csv")
        if "FID_vs_train" in G and a.ref in G.method.unique():
            Wd = G.pivot_table(index=["rep", "cls"], columns="method", values="FID_vs_train").dropna()
            others = [c for c in Wd.columns if c != a.ref]
            if others:
                pt = [stats.ttest_rel(Wd[a.ref], Wd[o]).pvalue for o in others]
                fr = stats.friedmanchisquare(*[Wd[c] for c in Wd.columns]) if Wd.shape[1] >= 3 else None
                pd.DataFrame({"comparison": [f"{a.ref} vs {o}" for o in others], "n_pairs": len(Wd),
                              "paired_t_p": pt, "paired_t_p_holm": _holm(pt),
                              "friedman_omnibus_p": None if fr is None else fr.pvalue}) \
                    .to_csv(R / "FID_statistics.csv", index=False)
                notes.append(f"FID STATISTICS: unit = (repetition, class), n = {len(Wd)}.")
    (R / "METHODS_NOTES.txt").write_text("\n\n".join(notes) + "\n")
    write_manifest(Path(a.out), "tables", vars(a))
    print("\n".join(notes)); print(f"[ok] tables in {R}")


# ============================================================================
# 7. turing
# ============================================================================
def cmd_turing(a):
    """CSV columns: evaluator,image_id,truth,answer   (truth/answer in {real, generated})"""
    from sklearn.metrics import cohen_kappa_score
    T = pd.read_csv(a.responses)
    for c in ["truth", "answer"]: T[c] = T[c].str.strip().str.lower()
    out, lines = Path(a.out) / "results", []
    out.mkdir(parents=True, exist_ok=True)
    for ev, g in T.groupby("evaluator"):
        ct = pd.crosstab(g.truth, g.answer).reindex(index=["real", "generated"], columns=["real", "generated"], fill_value=0)
        ct.to_csv(out / f"turing_counts_{ev}.csv")
        gen = g[g.truth == "generated"]
        lines.append({"evaluator": ev, "n": len(g), "accuracy_%": 100 * (g.truth == g.answer).mean(),
                      "overall_error_%": 100 * (g.truth != g.answer).mean(),
                      "fooling_rate_%": 100 * (gen.answer == "real").mean(),
                      "real_judged_generated_%": 100 * (g[g.truth == "real"].answer == "generated").mean(),
                      "TP_gen_as_gen": ct.loc["generated", "generated"], "FN_gen_as_real": ct.loc["generated", "real"],
                      "TN_real_as_real": ct.loc["real", "real"], "FP_real_as_gen": ct.loc["real", "generated"]})
    res = pd.DataFrame(lines)
    evs = sorted(T.evaluator.unique())
    if len(evs) == 2:
        W = T.pivot_table(index="image_id", columns="evaluator", values="answer", aggfunc="first").dropna()
        x, y = W[evs[0]], W[evs[1]]
        po = (x == y).mean()
        pe = sum((x == c).mean() * (y == c).mean() for c in ["real", "generated"])
        k = (po - pe) / (1 - pe)
        assert abs(k - cohen_kappa_score(x, y)) < 1e-9
        pd.crosstab(x, y).to_csv(out / "turing_inter_evaluator_contingency.csv")
        res.attrs.update(po=po, pe=pe, kappa=k)
        print(f"Po = {po:.4f}  Pe (from marginals) = {pe:.4f}  kappa = {k:.4f}")
        print("inter-evaluator contingency:\n", pd.crosstab(x, y))
        res["Po"], res["Pe"], res["kappa"] = po, pe, k
    print(res.round(2).to_string(index=False)); res.to_csv(out / "turing_summary.csv", index=False)
    print("Fooling rate = generated images judged 'real' / all generated images (per evaluator).")


# ============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs", help="working/output folder")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="offline smoke test only")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split"); s.add_argument("--data-root", required=True); s.add_argument("--reps", type=int, default=5)
    s = sub.add_parser("audit"); s.add_argument("--external-root", required=True); s.add_argument("--phash-max", type=int, default=5)
    s = sub.add_parser("train-gen")
    for k, t, d in [("--rep", int, 1), ("--epochs", int, 100), ("--batch", int, 8), ("--timesteps", int, 200),
                    ("--img-size", int, 256), ("--workers", int, 2)]: s.add_argument(k, type=t, default=d)
    s.add_argument("--cls", required=True, choices=CLASSES); s.add_argument("--weights", help='JSON, e.g. {"latent_l2":0.1}')
    s = sub.add_parser("generate")
    s.add_argument("--rep", type=int, default=1); s.add_argument("--cls", required=True, choices=CLASSES)
    s.add_argument("--n", type=int, default=5000); s.add_argument("--mode", choices=["perturb", "sdedit"], default="sdedit")
    s.add_argument("--sigma", type=float, default=0.12); s.add_argument("--strength", type=float, default=0.5)
    s = sub.add_parser("gen-metrics")
    s.add_argument("--method", required=True); s.add_argument("--pattern", default="gen/rep*/*/generated_*")
    s.add_argument("--n", type=int, default=1000); s.add_argument("--phash-max", type=int, default=5)
    s = sub.add_parser("train-cls")
    s.add_argument("--rep", type=int, default=1); s.add_argument("--classifier", required=True, choices=list(TIMM_NAMES))
    s.add_argument("--method", required=True, help="traditional | replication | PL-LDGAN | StyleGAN3-r | ...")
    s.add_argument("--synthetic", help="folder pattern with {rep} and {cls}")
    for k, t, d in [("--n-extra", int, 5000), ("--trials", int, 10), ("--tune-epochs", int, 5), ("--epochs", int, 20),
                    ("--batch", int, 32), ("--workers", int, 4)]: s.add_argument(k, type=t, default=d)
    s = sub.add_parser("tables"); s.add_argument("--ref", default="PL-LDGAN")
    s = sub.add_parser("turing"); s.add_argument("--responses", required=True)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {"split": cmd_split, "audit": cmd_audit, "train-gen": cmd_train_gen, "generate": cmd_generate,
     "gen-metrics": cmd_gen_metrics, "train-cls": cmd_train_cls, "tables": cmd_tables,
     "turing": cmd_turing}[a.cmd](a)


if __name__ == "__main__":
    main()
