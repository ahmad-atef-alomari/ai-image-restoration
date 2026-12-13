# AI Image Restoration | Real-ESRGAN & GFPGAN

**Ahmad Atef Hasan Alomari — Computer Vision portfolio**

A personal image-restoration project originally developed in Google Colab using pretrained Real-ESRGAN and GFPGAN. The original notebook and Colab Python export were recovered from the author's uploaded source files. A portable local app is included, adapted with AI assistance in December 2026.

## Original project
- Real-ESRGAN_x4plus and RRDBNet for 4× super-resolution.
- GFPGANv1.4 for independent 2× facial enhancement (without a Real-ESRGAN background upsampler in the original face path).
- Two separate Gradio actions, source/result displays and automatic output saving.
- Original notebook used Google Drive for persistent result storage.
- Compatibility patch for BasicSR's obsolete torchvision import.

The recovered notebook includes historical execution outputs showing successful imports, checkpoint downloads and a displayed before/after super-resolution result. The public copy has those outputs removed for privacy. No measured restoration accuracy, face reconstruction fidelity or custom model training is claimed.

## Files

| File | Purpose |
| --- | --- |
| imenh.ipynb | Original Colab code cells, sanitized for public release |
| imenh_colab_export.py.txt | Historical Colab export, stored as text because notebook shell commands are not standalone Python |
| app.py | Local two-button Gradio interface |
| restoration.py | Portable SR and face inference, CLI and local file saving |
| requirements.txt | Dependencies for portable runtime |
| test_restoration.py | Offline preprocessing and result-save tests |
| RECOVERY.md | Provenance and redactions |

## Run the portable app

Use Python 3.11 (64-bit). Windows:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

On macOS/Linux: use `python3.11 -m venv .venv` and `.venv/bin/python` instead of the Windows path. For CUDA, install the matching PyTorch build from the official instructions. Open the local address printed in the terminal.

The official model files download on first inference. GFPGAN may additionally download face detection and parsing weights. Only obtain weights from trusted upstream sources. Outputs are saved under unique folders in `results/`. CPU inference may take significant time. Uploads are limited to 1.5 megapixels.

CLI: `python restoration.py input.jpg --faces` produces both results; omit `--faces` for super-resolution only. Set `--tile 128` if GPU memory is limited.

## Verification and limitations

Five offline tests for image preprocessing and output saving passed. Python syntax of the portable scripts was checked; full neural inference, installation and UI execution of the portable edition have not been verified in the preparation environment. The original notebook uses historical dependencies and should be treated as an archival artifact, not a fresh install recipe.

Restoration algorithms may invent plausible detail and alter a person's appearance. Do not use restored images as forensic evidence or for identity verification. Do not share private photos via public Gradio links.

## Upstream credits

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by its upstream authors.
- [GFPGAN](https://github.com/TencentARC/GFPGAN) by its upstream authors.
- [BasicSR](https://github.com/XPixelGroup/BasicSR), facexlib, PyTorch and Gradio.

Any repository license applies only to the author's integration code, not third-party models, weights or dependencies, which remain subject to upstream terms.
