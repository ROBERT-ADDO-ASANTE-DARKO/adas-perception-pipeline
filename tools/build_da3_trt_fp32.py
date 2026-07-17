"""Build FP32 TRT engine to establish correctness baseline."""
import os, time
import tensorrt as trt

ONNX_PATH   = "da3metric_large.onnx"
ENGINE_PATH = "da3metric_large_fp32.engine"
MIN_SHAPE = OPT_SHAPE = MAX_SHAPE = (1, 1, 3, 406, 504)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser  = trt.OnnxParser(network, TRT_LOGGER)

print(f"Parsing {ONNX_PATH} ...")
with open(ONNX_PATH, "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(f"  ERROR: {parser.get_error(i)}")
        raise RuntimeError("parse failed")
print("  Parsed OK")

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 1024**3)
# No FP16 flag — pure FP32

profile = builder.create_optimization_profile()
profile.set_shape("image", MIN_SHAPE, OPT_SHAPE, MAX_SHAPE)
config.add_optimization_profile(profile)

print("Building FP32 engine ...")
t0 = time.time()
serialized = builder.build_serialized_network(network, config)
if serialized is None:
    raise RuntimeError("build failed")
with open(ENGINE_PATH, "wb") as f:
    f.write(serialized)
print(f"Saved: {ENGINE_PATH}  ({os.path.getsize(ENGINE_PATH)/1024**2:.0f} MB)  in {(time.time()-t0)/60:.1f} min")
