# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Prepare the Ascend custom-op environment before importing Torch."""

import os
import sys
from importlib.util import find_spec
from pathlib import Path

_CUMSUM = "fused_kda_gate_chunk_cumsum"


def prepare_cumsum_vllm_ascend_opp():
    """Remove fla_npu's startup OPP paths in a cumsum-only pytest process.

    optest starts pytest for the entire test tree with ``-m <operator>``.
    The fla_npu wheel's .pth script has already run by then. Remove only
    paths inside that installed package's OPP directory before importing
    torch_npu or initializing the vLLM-Ascend custom extension. Leave the
    paths in place for processes testing the fla_npu-backed operators.
    """
    args = sys.argv[1:]
    marker = next((args[i + 1] for i, arg in enumerate(args[:-1]) if arg == "-m"), None)
    if marker is None:
        marker = next(
            (arg[2:] for arg in args if arg.startswith("-m") and len(arg) > 2), None
        )
    if marker is not None:
        if marker != _CUMSUM:
            return
    else:
        files = [
            arg.split("::", 1)[0]
            for arg in args
            if arg.split("::", 1)[0].endswith(".py")
        ]
        if len(files) != 1 or Path(files[0]).name != f"test_{_CUMSUM}.py":
            return

    spec = find_spec("fla_npu")
    if spec is None or spec.origin is None:
        return
    opp_dir = (Path(spec.origin).resolve().parent / "opp").resolve()
    os.environ["FLA_NPU_DISABLE_PTH"] = "1"
    paths = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
    retained = []
    for path in paths:
        if not path:
            continue
        try:
            Path(path).resolve().relative_to(opp_dir)
        except (OSError, RuntimeError, ValueError):
            retained.append(path)
    if retained:
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(retained)
    else:
        os.environ.pop("ASCEND_CUSTOM_OPP_PATH", None)
