"""
Export the SAM2-small image encoder to ONNX.

Only the image encoder (Hiera backbone + FPN neck + conv_s0/conv_s1 projections
+ no_mem_embed) is exported — it accounts for ~89% of SAM2 inference time.

The prompt encoder and mask decoder stay in PyTorch because they:
  - Accept variable-length bbox/point prompts (data-dependent shapes)
  - Run in ~17 ms total for a typical number of detected objects

Input:  (1, 3, 1024, 1024) float32, ImageNet-normalised
Output: three feature tensors consumed by the mask decoder
          feat0  (1,  32, 256, 256)  — high-res level 0  (after conv_s0)
          feat1  (1,  64, 128, 128)  — high-res level 1  (after conv_s1)
          feat2  (1, 256,  64,  64)  — image embedding   (+ no_mem_embed)

Usage:
    cd /teamspace/studios/this_studio/yolov9
    python export_sam2_encoder.py
"""
import os
import torch
import torch.nn as nn
from ultralytics.models.sam import SAM

MODEL_PT   = "sam2_s.pt"
ONNX_PATH  = "sam2_s_encoder.onnx"
OPSET      = 17
H, W       = 1024, 1024   # fixed input size (SAM2 always resizes to this)

# ── Patch Hiera._get_pos_embed to eliminate ONNX If nodes ────────────────────
# The original uses  window_embed.tile([x//y for x,y in zip(pos_embed.shape, ...)])
# After F.interpolate, pos_embed.shape is symbolic in the ONNX tracer, so the
# integer division emits Shape/Size/Div ops and tile() adds If guards for
# negative/zero repeats — ops TRT cannot lower.
#
# Fix: compute the tile repeats as plain Python ints BEFORE tracing runs.
# For the fixed 1024×1024 input the repeats are always the same constants, so
# we capture them once from a real forward pass and bake them in.
import types, torch.nn.functional as _F

def _patch_hiera_pos_embed(hiera_trunk, h_in: int, w_in: int):
    """Replace _get_pos_embed with a version that uses constant tile repeats."""
    # Run one real forward through patch_embed to get the spatial size after patching
    dummy = torch.zeros(1, 3, h_in, w_in, device=next(hiera_trunk.parameters()).device)
    with torch.no_grad():
        x_patched = hiera_trunk.patch_embed(dummy)   # (B, Hp, Wp, C)
    h_tok, w_tok = int(x_patched.shape[1]), int(x_patched.shape[2])

    pe       = hiera_trunk.pos_embed           # Parameter (1, C, bkg_h, bkg_w)
    pe_win   = hiera_trunk.pos_embed_window    # Parameter (1, C, win_h, win_w)

    # Tile repeats: same as [pe_h//win_h, pe_w//win_w] along spatial dims
    # (batch and channel dims are always 1)
    r_b  = 1
    r_c  = 1
    r_h  = h_tok // int(pe_win.shape[2])
    r_w  = w_tok // int(pe_win.shape[3])
    repeats = [r_b, r_c, r_h, r_w]

    def _get_pos_embed_fixed(self, hw):
        h, w = hw
        pos_embed = _F.interpolate(self.pos_embed, size=(h, w), mode="bicubic")
        # Use the pre-computed constant repeats — no symbolic shape division
        pos_embed = pos_embed + self.pos_embed_window.tile(repeats)
        return pos_embed.permute(0, 2, 3, 1)

    hiera_trunk._get_pos_embed = types.MethodType(_get_pos_embed_fixed, hiera_trunk)
    print(f"  Patched Hiera._get_pos_embed  "
          f"(h_tok={h_tok}, w_tok={w_tok}, tile_repeats={repeats})")

# ── Wrapper ──────────────────────────────────────────────────────────────────
class SAM2EncoderWrapper(nn.Module):
    """
    Exports the SAM2 image encoding pipeline as a single ONNX graph.

    Reproduces get_im_features() from SAM2Predictor:
      1. image_encoder (Hiera + FPN neck)
      2. conv_s0 / conv_s1 projections (pre-computed for the decoder)
      3. _prepare_backbone_features  (flatten + permute)
      4. no_mem_embed addition on the deepest feature
      5. Reshape HW×B×C → B×C×H×W for each level

    Output order matches the dict returned by get_im_features():
      feat0 = high_res_feats[0], feat1 = high_res_feats[1], feat2 = image_embed
    """
    def __init__(self, model):
        super().__init__()
        self.image_encoder   = model.image_encoder
        self.conv_s0         = model.sam_mask_decoder.conv_s0
        self.conv_s1         = model.sam_mask_decoder.conv_s1
        self.num_feat_levels = model.num_feature_levels   # 3
        # no_mem_embed is a Parameter (1,1,256); register as buffer so it's
        # baked into the ONNX graph as a constant initialiser.
        self.register_buffer("no_mem_embed", model.no_mem_embed.detach().clone())
        # spatial sizes for the 3 feature levels at 1024×1024 input
        # stride=16, multipliers 1/4, 1/2, 1 → 256, 128, 64
        self.feat_sizes = [(256, 256), (128, 128), (64, 64)]

    def forward(self, x):
        # ── 1. backbone + FPN ──────────────────────────────────────────────
        backbone_out = self.image_encoder(x)           # dict with backbone_fpn, vision_pos_enc

        # ── 2. conv_s0 / conv_s1 pre-projections ──────────────────────────
        fpn = backbone_out["backbone_fpn"]
        fpn[0] = self.conv_s0(fpn[0])
        fpn[1] = self.conv_s1(fpn[1])

        # ── 3. select feature levels and flatten ──────────────────────────
        feature_maps = fpn[-self.num_feat_levels:]     # 3 tensors (B, C, H, W)

        # _prepare_backbone_features: flatten HW, permute → (HW, B, C)
        vision_feats = [fm.flatten(2).permute(2, 0, 1) for fm in feature_maps]

        # ── 4. add no_mem_embed to deepest (lowest-resolution) feature ────
        vision_feats[-1] = vision_feats[-1] + self.no_mem_embed

        # ── 5. reshape (HW, B, C) → (B, C, H, W) for each level ──────────
        # Use reshape (not view) because permute leaves non-contiguous memory.
        feats = [
            vf.permute(1, 2, 0).reshape(1, -1, h, w)
            for vf, (h, w) in zip(vision_feats, self.feat_sizes)
        ]
        # feats[0] = high_res level 0  (256×256)
        # feats[1] = high_res level 1  (128×128)
        # feats[2] = image_embed       ( 64× 64)
        return feats[0], feats[1], feats[2]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading {MODEL_PT} ...")
    sam = SAM(MODEL_PT)
    model = sam.model.eval().to(device)

    # Patch the Hiera backbone before wrapping so the ONNX graph is If-free
    print("Patching Hiera._get_pos_embed to eliminate ONNX If nodes ...")
    _patch_hiera_pos_embed(model.image_encoder.trunk, H, W)

    wrapper = SAM2EncoderWrapper(model).to(device).eval()

    dummy = torch.zeros(1, 3, H, W, device=device)

    print(f"Verifying forward pass ({H}×{W}) ...")
    with torch.no_grad():
        f0, f1, f2 = wrapper(dummy)
    print(f"  feat0 (high_res[0]): {tuple(f0.shape)}")
    print(f"  feat1 (high_res[1]): {tuple(f1.shape)}")
    print(f"  feat2 (image_embed): {tuple(f2.shape)}")

    print(f"\nExporting to ONNX opset {OPSET} → {ONNX_PATH} ...")
    torch.onnx.export(
        wrapper,
        (dummy,),
        ONNX_PATH,
        opset_version=OPSET,
        input_names=["image"],
        output_names=["feat0", "feat1", "feat2"],
        do_constant_folding=True,
        verbose=False,
        dynamo=False,
    )
    print("ONNX export complete.")

    import onnx
    from onnx import shape_inference
    m = onnx.load(ONNX_PATH)
    onnx.checker.check_model(m)
    m = shape_inference.infer_shapes(m)
    size_mb = os.path.getsize(ONNX_PATH) / 1024 ** 2
    print(f"ONNX check passed  ({size_mb:.1f} MB)")

    ops = {n.op_type for n in m.graph.node}
    if_count = sum(1 for n in m.graph.node if n.op_type == "If")
    print(f"  Op types ({len(ops)}): {sorted(ops)}")
    print(f"  If nodes remaining: {if_count}  "
          f"{'✅ TRT-compatible' if if_count == 0 else '❌ TRT will fail'}")

    for out in m.graph.output:
        dims = [d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"  output '{out.name}': {dims}")


if __name__ == "__main__":
    main()
