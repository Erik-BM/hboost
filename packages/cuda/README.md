# hboost-cuda

Lets [hBoost](https://pypi.org/project/hboost/) train on an NVIDIA GPU:

```bash
pip install "hboost[cuda]"
```

```python
from hboost import HBoost

model = HBoost(device="cuda")
```

It needs 64-bit Linux on x86, a GPU of the Turing generation or newer, and driver 525 or newer. The CUDA toolkit is not needed.
The [documentation](https://hboost.readthedocs.io/en/latest/gpu/) says when it is faster than the CPU.
