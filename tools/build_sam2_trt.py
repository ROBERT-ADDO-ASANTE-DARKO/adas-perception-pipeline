"""
Build TRT FP16 engine from sam2_s_encoder_sim.onnx.
Usage:
    cd /teamspace/studios/this_studio/yolov9
    python build_sam2_trt.py
"""
import os, time
import tensorrt as trt

ONNX_PATH   = "sam2_s_encoder_sim.onnx"
ENGINE_PATH = "sam2_s_encoder_fp16.engine"
WORKSPACE_GB = 6

logger  = trt.Logger(trt.Logger.INFO)
builder = trt.Builder(logger)
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
)
parser  = trt.OnnxParser(network, logger)

print(f"Parsing {ONNX_PATH} ...")
with open(ONNX_PATH, "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(f"  ONNX parser error {i}: {parser.get_error(i)}")
        raise RuntimeError("ONNX parse failed")
print(f"  Network has {network.num_layers} layers, {network.num_inputs} input(s), "
      f"{network.num_outputs} output(s)")

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_GB * (1 << 30))
config.set_flag(trt.BuilderFlag.FP16)

# Fixed-shape: only one profile needed
profile = builder.create_optimization_profile()
profile.set_shape("image", (1, 3, 1024, 1024), (1, 3, 1024, 1024), (1, 3, 1024, 1024))
config.add_optimization_profile(profile)

print(f"Building TRT engine (FP16, {WORKSPACE_GB}GB workspace) — may take ~5–10 min ...")
t0 = time.time()
serialized = builder.build_serialized_network(network, config)
if serialized is None:
    raise RuntimeError("TRT engine build failed")
elapsed = time.time() - t0
print(f"Build took {elapsed/60:.1f} min")

with open(ENGINE_PATH, "wb") as f:
    f.write(serialized)
size_mb = os.path.getsize(ENGINE_PATH) / 1024**2
print(f"Saved {ENGINE_PATH}  ({size_mb:.1f} MB)")
