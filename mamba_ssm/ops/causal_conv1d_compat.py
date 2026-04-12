"""Compatibility shim for causal_conv1d.

Tries the CUDA package first, falls back to the pure-Triton implementation.
All other modules import from here instead of duplicating try/except blocks.
"""

causal_conv1d_fn = None
causal_conv1d_update = None
causal_conv1d_varlen_states = None
causal_conv1d_fwd_function = None
causal_conv1d_bwd_function = None
causal_conv1d_update_function = None

try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from causal_conv1d.cpp_functions import (
        causal_conv1d_fwd_function,
        causal_conv1d_bwd_function,
        causal_conv1d_update_function,
    )
    from causal_conv1d.causal_conv1d_varlen import causal_conv1d_varlen_states
except ImportError:
    try:
        from mamba_ssm.ops.triton.causal_conv1d_triton import causal_conv1d_fn
    except ImportError:
        pass
