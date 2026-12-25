#!/usr/bin/env bash
# SAM3 for the SAM3 arms (model/sam3_lead.py). --no-deps on purpose: SAM3 pins numpy < 2, which would break the rest
# of the environment; the four packages below are what its image model needs. The weights are gated: request access
# at https://huggingface.co/facebook/sam3 (logged in), create a READ token, then `export HF_TOKEN=<token>` before
# running test.py (or pass --sam3_ckpt /path/to/sam3.pt). The first run downloads about 3.4 GB.
set -e
pip install --no-deps "git+https://github.com/facebookresearch/sam3.git"
pip install einops pycocotools "ftfy==6.1.1" iopath
python - <<'PY'
import os, torch
if not hasattr(torch.jit, 'script'):
    torch.jit.script = lambda f=None, *a, **k: f
import sam3
print('[sam3] imported from', os.path.dirname(sam3.__file__), '| torch', torch.__version__,
      '| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
if os.environ.get('HF_TOKEN'):
    from huggingface_hub import hf_hub_download
    print('[sam3] weights reachable:', hf_hub_download('facebook/sam3', 'config.json'))
else:
    print('[sam3] HF_TOKEN is not set: export it before running test.py')
PY
