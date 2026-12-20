"""Export SAM 2 family models (EdgeTAM, EfficientTAM) to two ONNX files.

The encoder returns the image embedding (plus high-res features when the
model uses them). The decoder takes the embedding and point/box prompts and
returns low-res mask logits and IoU scores.

Usage:
  # inside a clone of facebookresearch/EdgeTAM (pip install -e .)
  python export_onnx.py --family edgetam --config configs/edgetam.yaml \
      --checkpoint checkpoints/edgetam.pt --name edgetam --out ./out
  # inside a clone of yformer/EfficientTAM (pip install -e .)
  python export_onnx.py --family efficienttam \
      --config configs/efficienttam/efficienttam_s.yaml \
      --checkpoint checkpoints/efficienttam_s.pt --name efficienttam_s --out ./out

Based on the SAM 2 ONNX export recipe as adapted by
IoT-gamer/segment-anything-dinov3-onnx (MIT).
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

# Some SAM 2 utilities call torch.jit.script, which newer torch dropped.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda m, *a, **k: m


def build(family, config, checkpoint):
    if family == "edgetam":
        import sam2.modeling.backbones.timm as tb
        from sam2.build_sam import build_sam2
        # The checkpoint holds every weight, so skip timm's ImageNet download.
        create = tb.create_model
        tb.create_model = lambda *a, **k: create(*a, **{**k, "pretrained": False})
        return build_sam2(config, checkpoint, device="cpu")
    from efficient_track_anything.build_efficienttam import build_efficienttam
    return build_efficienttam(config, checkpoint, device="cpu",
                              hydra_overrides_extra=["++model.compile_image_encoder=false"])


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        out = self.m.forward_image(x)
        fpn = out["backbone_fpn"]
        emb = fpn[-1]
        if self.m.directly_add_no_mem_embed:
            emb = emb + self.m.no_mem_embed.reshape(1, -1, 1, 1)
        if self.m.use_high_res_features_in_sam:
            return emb, fpn[0], fpn[1]
        return emb


class Decoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.mask_decoder = m.sam_mask_decoder
        self.pe = m.sam_prompt_encoder
        self.image_size = m.image_size
        self.high_res = m.use_high_res_features_in_sam

    def forward(self, image_embed, *rest):
        if self.high_res:
            h0, h1, coords, labels, mask_input, has_mask = rest
            hr = [h0, h1]
        else:
            coords, labels, mask_input, has_mask = rest
            hr = None
        sparse = self._points(coords, labels)
        dense = has_mask * self.pe.mask_downscaling(mask_input)
        dense = dense + (1 - has_mask) * self.pe.no_mask_embed.weight.reshape(1, -1, 1, 1)
        masks, iou, _, _ = self.mask_decoder.predict_masks(
            image_embeddings=image_embed, image_pe=self.pe.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            repeat_image=False, high_res_features=hr)
        return masks[:, 1:], iou[:, 1:]  # multimask outputs only

    def _points(self, coords, labels):
        coords = (coords + 0.5) / self.image_size
        emb = self.pe.pe_layer._pe_encoding(coords)
        lab = labels.unsqueeze(-1).expand_as(emb)
        emb = emb * (lab != -1)
        emb = emb + self.pe.not_a_point_embed.weight * (lab == -1)
        for i in range(self.pe.num_point_embeddings):
            emb = emb + self.pe.point_embeddings[i].weight * (lab == i)
        return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["edgetam", "efficienttam"], required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model = build(a.family, a.config, a.checkpoint).eval()
    size = model.image_size
    enc, dec = Encoder(model).eval(), Decoder(model).eval()
    x = torch.randn(1, 3, size, size)
    with torch.no_grad():
        feats = enc(x)
        feats = feats if isinstance(feats, tuple) else (feats,)
        enc_out = ["image_embed"] + (["high_res_feats_0", "high_res_feats_1"] if len(feats) == 3 else [])
        torch.onnx.export(enc, x, out / f"{a.name}_encoder.onnx", opset_version=17,
                          input_names=["image"], output_names=enc_out, dynamo=False)
        low = size // 4
        prompt = (torch.tensor([[[size / 2, size / 2], [0.0, 0.0]]]), torch.tensor([[1.0, -1.0]]),
                  torch.zeros(1, 1, low, low), torch.tensor([0.0]))
        torch.onnx.export(dec, (*feats, *prompt), out / f"{a.name}_decoder.onnx", opset_version=17,
                          input_names=enc_out + ["point_coords", "point_labels", "mask_input", "has_mask_input"],
                          output_names=["low_res_masks", "iou_predictions"],
                          dynamic_axes={"point_coords": {1: "num_points"}, "point_labels": {1: "num_points"}},
                          dynamo=False)
    meta = {"name": a.name, "input_size": size, "low_res_size": low, "high_res_features": len(feats) == 3}
    (out / f"{a.name}.json").write_text(json.dumps(meta))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
