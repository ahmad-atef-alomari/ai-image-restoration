"""Local Real-ESRGAN and optional GFPGAN restoration workflow."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
from threading import Lock
from types import ModuleType
from uuid import uuid4
from urllib.request import urlretrieve
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
WEIGHTS = {
    "RealESRGAN_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "GFPGANv1.4.pth": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
}
MAX_PIXELS = 1_500_000

def prepare(image: Image.Image) -> Image.Image:
    """Normalize orientation and RGB; composite alpha over white."""
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("Resize the input to 1.5 megapixels or less before restoration.")
    image = ImageOps.exif_transpose(image)
    rgba = image.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, "white")
    canvas.alpha_composite(rgba)
    return canvas.convert("RGB")

def obtain_weight(name: str, folder: Path) -> Path:
    """Download only named upstream checkpoints, into a local cache."""
    if name not in WEIGHTS:
        raise ValueError("Unrecognized model.")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if path.is_file() and path.stat().st_size > 0:
        return path
    tmp = path.with_suffix(f".{uuid4().hex}.part")
    try:
        urlretrieve(WEIGHTS[name], tmp)
        if not tmp.stat().st_size:
            raise OSError("Empty checkpoint download.")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path

def _legacy_basicsr_compat():
    """BasicSR 1.4.2 imports a torchvision module removed in newer versions."""
    from torchvision.transforms.functional import rgb_to_grayscale
    name = "torchvision.transforms.functional_tensor"
    if name not in sys.modules:
        shim = ModuleType(name)
        shim.rgb_to_grayscale = rgb_to_grayscale
        sys.modules[name] = shim

class Restorer:
    def __init__(self, weights_dir: Path = ROOT / "weights", tile: int = 256):
        if tile < 0:
            raise ValueError("Tile size must be nonnegative.")
        self.weights_dir = Path(weights_dir)
        self.tile = tile
        self.sr = None
        self.face = None
        self.lock = Lock()

    def _load_sr(self):
        if self.sr is None:
            import torch
            _legacy_basicsr_compat()
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            model_path = obtain_weight("RealESRGAN_x4plus.pth", self.weights_dir)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            network = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                              num_block=23, num_grow_ch=32, scale=4)
            self.sr = RealESRGANer(scale=4, model_path=str(model_path), model=network,
                                  tile=self.tile, tile_pad=10, pre_pad=0,
                                  half=device.type == "cuda", device=device)
        return self.sr

    def run(self, image: Image.Image, enhance_faces: bool = False, super_resolution: bool = True) -> dict[str, Image.Image]:
        base = prepare(image)
        bgr = np.asarray(base)[:, :, ::-1].copy()
        with self.lock:
            outputs = {}
            if super_resolution:
                sr = self._load_sr()
                restored_bgr, _ = sr.enhance(bgr, outscale=4)
                outputs["restored_x4"] = Image.fromarray(restored_bgr[:, :, ::-1])
            if enhance_faces:
                import torch
                _legacy_basicsr_compat()
                if self.face is None:
                    from gfpgan import GFPGANer
                    model_path = obtain_weight("GFPGANv1.4.pth", self.weights_dir)
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    self.face = GFPGANer(model_path=str(model_path), upscale=2,
                                         arch="clean", channel_multiplier=2,
                                         bg_upsampler=None, device=device)
                _, _, face_bgr = self.face.enhance(bgr, has_aligned=False,
                                                    only_center_face=False, paste_back=True)
                if face_bgr is None:
                    raise RuntimeError("Face enhancement returned no image.")
                outputs["face_enhanced"] = Image.fromarray(face_bgr[:, :, ::-1])
        if not outputs:
            raise ValueError("Choose at least one restoration mode.")
        return outputs

def save_results(outputs: dict[str, Image.Image], out_dir: Path) -> dict[str, Path]:
    """Separate runs to avoid overwriting previous results."""
    run_dir = Path(out_dir) / uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=False)
    files = {}
    for label, image in outputs.items():
        if label not in {"restored_x4", "face_enhanced"}:
            raise ValueError("Unexpected output label.")
        path = run_dir / f"{label}.png"
        image.save(path, format="PNG")
        files[label] = path
    return files

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--faces", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--tile", type=int, default=256)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        outputs = Restorer(tile=args.tile).run(image, args.faces)
    for name, path in save_results(outputs, args.output_dir).items():
        print(f"{name}: {path}")

if __name__ == "__main__":
    main()
