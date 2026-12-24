"""Batch-one inference from the frozen MVTec AD exports. No training or recalibration."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data_tools.evaluate import load_map
from data_tools.preparation import category_image_ids, prepare_image
from models.cae.model import BottleCAE, predict
from models.cae.normal_error import adjusted_prediction
from models.patchcore import patchcore as pc
from models.vae.models.vae import ConvVAE
from models.vae.score import LocationReference, compute_anomaly_map, percentile_score


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/mvtec-ad"
REPORT = ROOT / "outputs/comparison/all15"
WEIGHTS = ROOT / "checkpoints/vae/run-all15"
MODELS = ("CAE Reference", "CAE Adjusted", "VAE Raw", "VAE Adjusted", "PatchCore")
# SHA-256 of the separate handoff weights and the frozen CAE reference arrays.
ASSETS = {
    "bottle": (
        "bb3dbd4901187927351cd4972dc8a4ce86c115502f432a67e3341e72118d3f5c",
        "d6d790451a15d578faaa42e03a466c8313a2bed5faea110ee0d63852a1d430bb",
    ),
    "cable": (
        "7e7ca9543aa5aa426d6d2579f6972e96e1c8e61f0571b7b0ccef66a800d486cd",
        "8ea12f4ed83206796159790bc556cd107e7342bbf44ec9aaeb857ad6bb344211",
    ),
    "capsule": (
        "a77db7387797eba35f515d9ea5a49b10b2d41052cd5d7f4c6e2acb226c63195c",
        "45e14097434277b214f621c4de3a906cbe842a950e1c1da3a266c9f92cb353d8",
    ),
    "carpet": (
        "4ed51fd0ed8bb62f5465854dc9f7c611c5e59226615ff3283ffa847bfc9d8d25",
        "adbadd71bd58d67b31b4071637a9a749f05a2494ce8de48058a13b6f7550c90b",
    ),
    "grid": (
        "58ef09e19df5133b59a0a9c64705150a3ccaee91d1afbd72aeb3916298cf8c1b",
        "eb6003d6a2a3faeee327e6494c308a7577e5c8dec57a45bdae04a0b16ace800a",
    ),
    "hazelnut": (
        "4ffe65d4e50af23998ea17a103ea7f11ca4a114a3efb00ba923b2f7c525e42b1",
        "08503c5ea774250c253a399876b095504960d80d077b98078fa68b9f59443581",
    ),
    "leather": (
        "1768b6ec6528ef5a347b04dc5213b8df36b8b558020a4fbc993afc289b76edb1",
        "f61d15e11f98c5cb5a034a198193be7b9729cff0743b46238f959aac029ba777",
    ),
    "metal_nut": (
        "f0a527c3cea68c09e69d6ebcfe1333bdc4dcb7508a256bfa3b7c8a56d8cd567b",
        "54cd5312d2518938af14b34b5cc28ef95fff10264b49331454a94a3743b3361a",
    ),
    "pill": (
        "7cb5b2c7d2747f5756731c2f85205cac843d8783cf0e5ed168a3b18382ba85db",
        "42f9e3ad677a4a21fc52c22009bf0f7bdf5a8b7e8b5ac929c491a691f447b90d",
    ),
    "screw": (
        "ce63eb184ba19f9b4b1abc3ad8c3ad942b1611db291b9644e563e8721546dc27",
        "8f1c4280ae8951d3ef1776eb55d5f53085f1a8ef225d57ec3fcf179de4e50fa4",
    ),
    "tile": (
        "e95e9fa07e0e43c73a71f1ec5c1fefd4bd2773971afb7ab218a58f4c289c7134",
        "854d19362c8d5d9eb1b8a69b2700f3b2fbf7add3ad1e46f0690ffcbcaff6aac0",
    ),
    "toothbrush": (
        "88aefdebba3ea47bbc37cca4c6588c234dade5572f247a274b4b504e864590e8",
        "9a78073fff938522949f4d214094f06e8c0d19c4793161632d5a719123878331",
    ),
    "transistor": (
        "b75cba22f6c3cd8ee44c3d62b14f20be206101daa1a0fb85debe3897b0d3052a",
        "f70ab2d32b64f7af0a49f5ce3f12a45ce2bc8140e4090062edc73f923a7111e7",
    ),
    "wood": (
        "e628e408128d031e13b8e813330ae04743ebd7a1344579b2ce24c9451de72910",
        "42e641c4a29424b3e4dc9d779fe3a6c775f4f1b0b3e7fc1013a4f0ac3ff4e9c2",
    ),
    "zipper": (
        "9c97a9e3392d80d61be24455e4757ad513d338e8d595e3eabe5d52346acd2ca8",
        "e33eae195138cf92e61b6b951a625580f8824089822342550603a461c67b9841",
    ),
}


def checked(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected file contents: {path.name}")
    return path


def read_json(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_split(path, expected):
    """Omar's original metadata used CRLF. Accept only an equivalent LF conversion."""
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    if raw not in (lf, crlf) or expected not in {hashlib.sha256(x).hexdigest() for x in (lf, crlf)}:
        raise ValueError(f"CAE training split mismatch: {path.name}")


def load_tensor_file(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class Study:
    """Load publication metadata once. Only validation rows become reference predictions."""

    def __init__(self, weights=WEIGHTS):
        self.weights = Path(weights)
        protocol = read_json(checked(REPORT / "protocol.json",
                                     "d8aa722b57820be92599c46ab3a4a0956e2be62c8b5346074a2c7de6eb55a83d"))
        self.categories = tuple(protocol["categories"])
        if set(self.categories) != set(ASSETS):
            raise ValueError("Expected the original 15 categories")
        for name, digest in protocol["sha256"].items():
            checked(ROOT / name, digest)
        table = checked(REPORT / "image_metrics.csv",
                        "75acb4647aa9ac4dbbeeb140ad4f285ec7155b3d6fb4721bf29d26abc133469b")
        records = rows(table)
        self.thresholds = {(r["category"], r["model"]): float(r["threshold"]) for r in records}
        if (len(records) != 75 or set(self.thresholds) != {(c, m) for c in self.categories for m in MODELS}
                or not np.isfinite(list(self.thresholds.values())).all()):
            raise ValueError("Expected 75 distinct finite cutoffs")
        self.folders, self.metadata, self.expected = {}, {}, {}
        self.columns = {}
        for family, (folder, columns) in protocol["runs"].items():
            path = ROOT / "outputs" / folder
            self.folders[family] = path
            self.metadata[family] = read_json(path / "run.json")
            val = [r for r in rows(path / "predictions.csv") if r["split"] == "validation"]
            self.expected[family] = {r["sample_id"]: r for r in val}
            if len(val) != 726 or len(self.expected[family]) != 726:
                raise ValueError(f"Incomplete validation export: {family}")
            self.columns.update({m: (family, col) for m, col in columns.items()})
        self.splits = {}
        all_val = set()
        for cat in self.categories:
            manifest = ROOT / "splits" / f"{cat}.json"
            train, val = (category_image_ids(DATA, manifest, cat, s) for s in ("train", "validation"))
            if set(train) & set(val) or any(not x.startswith(cat + "/train/good/") for x in train + val):
                raise ValueError(f"Invalid normal split for {cat}")
            self.splits[cat] = tuple(train), tuple(val)
            all_val.update(val)
        if len(all_val) != 726 or any(set(d) != all_val for d in self.expected.values()):
            raise ValueError("Validation IDs disagree with the frozen predictions")

    def files(self, cat):
        """Check the inputs before torch.load. No checkpoint or split is rewritten."""
        if cat not in self.splits:
            raise ValueError("Unknown category")
        cae = self.metadata["CAE Adjusted"]["categories"][cat]
        bank = self.metadata["PatchCore"]["categories"][cat]
        ref = cae["reference"]
        if ref["split"] != "train" or ref["count"] != len(self.splits[cat][0]):
            raise ValueError(f"Unexpected CAE reference: {cat}")
        folder = self.folders["CAE Adjusted"]
        return (
            checked(folder / cae["checkpoint"], cae["checkpoint_sha256"]),
            checked(folder / ref["path"], ASSETS[cat][1]),
            checked(self.weights / cat / f"best_vae_{cat}.pth", ASSETS[cat][0]),
            checked(self.folders["PatchCore"] / bank["memory_bank_filename"], bank["memory_bank_sha256"]),
        )


@dataclass(frozen=True)
class Prediction:
    score: float
    threshold: float
    heatmap: np.ndarray

    @property
    def alert(self):
        return self.score > self.threshold


class Predictor:
    """One category at a time. Share each reconstruction across its two image scores."""

    def __init__(self, study, category, device="cpu", extractor=None):
        self.study, self.category = study, category
        self.device = torch.device(device)
        cae_path, ref_path, vae_path, bank_path = study.files(category)
        cae = load_tensor_file(cae_path)
        meta = cae["metadata"]
        if meta["category"] != category:
            raise ValueError("Wrong CAE checkpoint")
        check_split(ROOT / "splits" / f"{category}.json", meta["split_sha256"])
        self.cae = BottleCAE()
        self.cae.load_state_dict(cae["weights"], strict=True)
        self.cae.to(self.device).eval()
        with np.load(ref_path, allow_pickle=False) as ref:
            self.median, self.scale = ref["median"], ref["scale"]
        if (any(x.shape != (224, 224) or not np.isfinite(x).all() for x in (self.median, self.scale))
                or np.any(self.scale <= 0)):
            raise ValueError("Invalid CAE reference")
        vae = load_tensor_file(vae_path)
        if vae["category"] != category or vae["latent_dim"] != 128:
            raise ValueError("Wrong VAE checkpoint")
        self.vae = ConvVAE(latent_dim=128)
        self.vae.load_state_dict(vae["model_state_dict"], strict=True)
        self.vae.to(self.device).eval()
        self.reference = None
        bank = load_tensor_file(bank_path)
        count = study.metadata["PatchCore"]["categories"][category]["memory_bank_patch_count"]
        tensor = bank["memory_bank"]
        if (bank["category"] != category or bank["backbone"] != "torchvision.resnet18.IMAGENET1K_V1"
                or bank["feature_layers"] != ["layer2", "layer3"] or tensor.shape != (count, 384)
                or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()):
            raise ValueError("Invalid PatchCore bank")
        self.bank = tensor.to(self.device)
        self.extractor = pc.PatchCoreFeatureExtractor(self.device) if extractor is None else extractor
        self.extractor.eval()

    @torch.inference_mode()
    def _vae_map(self, batch):
        recon = self.vae(batch)[0]
        if not torch.isfinite(recon).all():
            raise ValueError("Nonfinite VAE reconstruction")
        return compute_anomaly_map(batch, recon)

    def fit_vae_reference(self):
        """Use only this category's original training IDs and the frozen deterministic VAE."""
        train, _ = self.study.splits[self.category]
        maps = np.empty((len(train), 224, 224), dtype=np.float32)
        for i, key in enumerate(train):
            x = torch.from_numpy(prepare_image(DATA / key)).unsqueeze(0).to(self.device)
            maps[i] = self._vae_map(x)
        self.reference = LocationReference.fit(maps)

    def _patch_map(self, image):
        features = self.extractor(pc.prepare_torch_batch([image], self.device))
        patches = features.flatten(2).transpose(1, 2).squeeze(0)
        if patches.shape != (784, 384):
            raise ValueError("Unexpected ResNet feature dimensions")
        distances = pc.nearest_distances(self.bank, patches, self.device)
        return F.interpolate(distances.view(1, 1, 28, 28), size=(224, 224),
                             mode="bilinear", align_corners=False)[0, 0].numpy()

    @torch.inference_mode()
    def infer(self, image, models=MODELS):
        """Prepared CPU float32 RGB input. Pass a singleton tuple to run one score alone."""
        if (image.shape != (3, 224, 224) or image.dtype != np.float32
                or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1):
            raise ValueError("Expected finite RGB float32 (3,224,224) in [0,1]")
        if not models or set(models) - set(MODELS):
            raise ValueError("Unknown or empty configuration")
        if "VAE Adjusted" in models and self.reference is None:
            raise RuntimeError("Call fit_vae_reference() before adjusted VAE inference")
        results = {}

        def add(name, score, heatmap):
            if (not np.isfinite(score) or heatmap.shape != (224, 224)
                    or heatmap.dtype != np.float32 or not np.isfinite(heatmap).all()):
                raise ValueError(f"Invalid output for {name}")
            results[name] = Prediction(float(score), self.study.thresholds[self.category, name], heatmap)

        if set(models) - {"PatchCore"}:
            batch = torch.from_numpy(image).unsqueeze(0).to(self.device)
        if "CAE Reference" in models or "CAE Adjusted" in models:
            score, maps = predict(self.cae, batch)
            error = maps[0].cpu().numpy()
            if "CAE Reference" in models:
                add("CAE Reference", score.item(), error)
            if "CAE Adjusted" in models:
                add("CAE Adjusted", *adjusted_prediction(error, self.median, self.scale))
        if "VAE Raw" in models or "VAE Adjusted" in models:
            heat = self._vae_map(batch)
            if "VAE Raw" in models:
                add("VAE Raw", percentile_score(heat), heat)
            if "VAE Adjusted" in models:
                add("VAE Adjusted", self.reference.adjusted_score(heat), heat)
        if "PatchCore" in models:
            heat = self._patch_map(image)
            add("PatchCore", heat.max(), heat)
        return results


def compare_validation(predictor, ids=None):
    """Per-image reproduction diagnostics. Report every changed decision, including ties."""
    cat, study = predictor.category, predictor.study
    validation = study.splits[cat][1]
    ids = validation if ids is None else tuple(ids)
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(validation):
        raise ValueError("Expected unique validation IDs for the selected category")
    for key in ids:
        outputs = predictor.infer(prepare_image(DATA / key))
        original = {}
        for model in MODELS:
            family, column = study.columns[model]
            row = study.expected[family][key]
            if family not in original:
                folder = study.folders[family].resolve()
                path = (folder / row["map_path"]).resolve()
                if not path.is_relative_to(folder):
                    raise ValueError("Map path outside the frozen run")
                original[family] = load_map(path)
            result = outputs[model]
            saved = float(row[column])
            if not np.isfinite(saved):
                raise ValueError(f"Invalid reference score for {key}")
            diff = np.abs(original[family] - result.heatmap)
            yield {
                "category": cat, "sample_id": key, "model": model, "map_family": family,
                "saved_score": saved, "new_score": result.score, "cutoff": result.threshold,
                "score_error": abs(result.score - saved),
                "map_mae": float(diff.mean()), "map_max_error": float(diff.max()),
                "saved_tie": saved == result.threshold,
                "decision_changed": result.alert != (saved > result.threshold),
            }
