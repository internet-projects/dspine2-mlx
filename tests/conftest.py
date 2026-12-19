"""All tests run on the CPU with tiny random weights; no model download and no GPU."""

import mlx.core as mx

mx.set_default_device(mx.cpu)
