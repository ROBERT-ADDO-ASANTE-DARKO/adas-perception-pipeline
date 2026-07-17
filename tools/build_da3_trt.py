"""
Build a TensorRT FP16 engine from da3metric_large.onnx.
Uses TRT 10 Python API with an explicit-batch network and a fixed optimization
profile for the 704×576 input (→ 406×504 after preprocessing).
"""
import os
import time
import numpy as np
import tensorrt as trt

ONNX_PATH   = "da3metric_large.onnx"
ENGINE_PATH = "da3metric_large_fp16.engine"

# Input shape: (B=1, N=1, C=3, H=406, W=504) — matches 704×576 @ process_res=504
MIN_SHAPE = (1, 1, 3, 406, 504)
OPT_SHAPE = (1, 1, 3, 406, 504)
MAX_SHAPE = (1, 1, 3, 406, 504)   # fixed profile — maximises TRT fusion

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine():
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)

    print(f"Parsing ONNX: {ONNX_PATH}  ({os.path.getsize(ONNX_PATH)/1024**2:.0f} MB)")
    with open(ONNX_PATH, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  PARSE ERROR {i}: {parser.get_error(i)}")
            raise RuntimeError("ONNX parse failed")
    print(f"  Parsed OK — inputs: {network.num_inputs}, outputs: {network.num_outputs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 1024**3)  # 4 GB

    # FP16 — T4 has good FP16 Tensor Core support
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("FP16 enabled (platform supports fast FP16)")
    else:
        print("WARNING: FP16 not fast on this platform — building FP32")

    # Optimization profile (fixed shape → TRT can fuse aggressively)
    profile = builder.create_optimization_profile()
    profile.set_shape("image", MIN_SHAPE, OPT_SHAPE, MAX_SHAPE)
    config.add_optimization_profile(profile)

    print(f"Building engine (this will take several minutes) ...")
    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    elapsed = time.time() - t0
    if serialized is None:
        raise RuntimeError("Engine build failed — see TRT warnings above")

    with open(ENGINE_PATH, "wb") as f:
        f.write(serialized)

    size_mb = os.path.getsize(ENGINE_PATH) / 1024**2
    print(f"\nEngine saved: {ENGINE_PATH}  ({size_mb:.0f} MB)  built in {elapsed/60:.1f} min")
    return ENGINE_PATH

build_engine()
