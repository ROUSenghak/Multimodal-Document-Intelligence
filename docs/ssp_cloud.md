# GPU setup on Onyxia

Use a Linux service with Python 3.12, an NVIDIA GPU and a CUDA 12.6 compatible
driver. The financial experiments used an A100 partition. For keyword search and
the interface alone, use the [local installation](local_mac.md).

## Install the financial demo

Start in a full Git checkout on the service’s working disk. The launcher
needs backend commit `7cd1d0f`. Allow space for the Python environment,
4.4 GB of model weights, downloaded PDFs and indexes. Keep credentials
in the service’s secret manager. Offline mode needs no API key.

```bash
git cat-file -e '7cd1d0f^{commit}'
python3.12 -m venv .venv-cu126
.venv-cu126/bin/python -m pip install 'torch==2.14.0+cu126' --index-url https://download.pytorch.org/whl/cu126
.venv-cu126/bin/python -m pip install -e '.[dev,notebooks]' -r requirements/demo.txt \
  'pymupdf==2.1' 'numpy==2.3.5' 'pillow==13.0.0' 'safetensors==0.8.0' \
  'psutil==7.2.2' 'openai==2.54.0' 'tiktoken==0.14.0'
.venv-cu126/bin/hf download vidore/colqwen2-v1.0-hf \
  --revision ddc07d2317c80f75fc742b7362ee9ad1912908f9 \
  --local-dir data/cache/hf/colqwen2-v1.0-hf@ddc07d2317c8
.venv-cu126/bin/python -m pip check
.venv-cu126/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
VISUALDOC_LIVE=0 scripts/run_demo.sh
```

Open the authenticated port preview for 8501. Upload
[`harbor_demo.pdf`](../resources/demo/harbor_demo.pdf), build its visual
index and check which retriever the app reports. If the GPU is busy or
the weights are unavailable, keyword search remains available.
The launcher prefers `.venv-cu126` when present. Override it with
`VISUALDOC_VENV`. For live answers, see [configuration and costs](local_mac.md#3-configure-optional).

## Reproducing research environments

The financial notebooks used a separate CPU notebook kernel and CUDA worker.
In a fresh checkout, the historical CPU environment can be prepared with the
following commands. Keep the two environments separate so the CUDA build
does not replace the reference torch version.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -c requirements/lock-2026-11-26.txt -e '.[dev,notebooks,visual]'
.venv/bin/python -m ipykernel install --user --name visualdoc-venv --display-name "VisualDoc (Python 3.12)"
.venv/bin/python -m pip check
```

The CUDA encoder uses condition `cuda-torch2.14`. Its top-four sets matched
E5 on 81 of 118 development questions, below the parity threshold.
[Encoder comparison](PROGRESS.md) · [Reproduction guide](reproducibility.md)

The E5 and final evaluation encodings depend on Apple M1 MPS. On x86-64,
the original rebuild test with PyMuPDF 2.1 reproduced only 354 of 372
sampled renders and 306 of 330 texts byte for byte. Downloading the same
source PDFs therefore does not guarantee identical requests. Preserve the
original checks and report mismatches. Do not repeat the held-out evaluation.

## Storage and recovery

Service disks are temporary. Keep authorised copies of `data/processed/`,
`data/cache/{e5,final,mmlongbench_doc}/` and `experiments/runs/` in private
persistent storage. Restore them to the same relative paths and verify hashes
before replay. The project’s historical caches are outside Git. A public
checkout alone cannot reproduce every byte of those runs.

The original Mac archive included all 6,092 referenced page images.
Its 6,846-file checksum list had SHA-256
`d3b11c1633eb0256d218336238eca205234f6182f685c09fe754c731fae9a19e`.
If available, verify the list first, then run
`sha256sum -c --quiet data/cache/visualdoc_mac_archive.sha256` from the
restored archive root. The final index and retrieval manifests separately
record page and query embedding hashes.
