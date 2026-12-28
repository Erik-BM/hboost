# hboost-cuda

Lets [hBoost](https://pypi.org/project/hboost/) train on an NVIDIA GPU. It is not on PyPI yet; the
[documentation](https://hboost.readthedocs.io/en/latest/gpu/) says how to install it.

```python
from hboost import HBoost

model = HBoost(device="cuda")
```

It needs 64-bit Linux on x86, a GPU of the Turing generation or newer, and driver 525 or newer. The CUDA toolkit is not needed.
The documentation also says when it is faster than the CPU.
