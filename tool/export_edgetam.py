"""Export EdgeTAM to two ONNX files (encoder + prompt decoder).

Adapted from IoT-gamer/segment-anything-dinov3-onnx (MIT), which follows the
SAM 2 ONNX export recipe.

Usage (inside a clone of facebookresearch/EdgeTAM with `pip install -e .`):
    python export_edgetam.py --checkpoint checkpoints/edgetam.pt --out ./out
"""
import argparse
from pathlib import Path

import torch
from torch import nn
from sam2.build_sam import build_sam2
import sam2.modeling.backbones.timm as _timm_backbone

# The checkpoint holds every weight, so skip timm's ImageNet download.
_create = _timm_backbone.create_model
_timm_backbone.create_model = lambda *a, **k: _create(*a, **{**k, "pretrained": False})


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.image_encoder = m.image_encoder
        self.dec = m.sam_mask_decoder

    def forward(self, x):
        out = self.image_encoder(x)
        fpn = out["backbone_fpn"]
        f0 = self.dec.conv_s0(fpn[0])
        f1 = self.dec.conv_s1(fpn[1])
        return fpn[-1], f0, f1


class Decoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.mask_decoder = m.sam_mask_decoder
        self.pe = m.sam_prompt_encoder
        self.image_size = m.image_size

    def forward(self, image_embed, high_res_feats_0, high_res_feats_1,
                point_coords, point_labels, mask_input, has_mask_input):
        sparse = self._points(point_coords, point_labels)
        dense = has_mask_input * self.pe.mask_downscaling(mask_input)
        dense = dense + (1 - has_mask_input) * self.pe.no_mask_embed.weight.reshape(1, -1, 1, 1)
        masks, iou, _, _ = self.mask_decoder.predict_masks(
            image_embeddings=image_embed, image_pe=self.pe.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            repeat_image=False, high_res_features=[high_res_feats_0, high_res_feats_1])
        # Multimask output: drop the single-mask token.
        return masks[:, 1:], iou[:, 1:]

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
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="configs/edgetam.yaml")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model = build_sam2(a.config, a.checkpoint, device="cpu").eval()
    enc, dec = Encoder(model).eval(), Decoder(model).eval()
    x = torch.randn(1, 3, 1024, 1024)
    with torch.no_grad():
        torch.onnx.export(enc, x, out / "edgetam_encoder.onnx", opset_version=17,
                          input_names=["image"],
                          output_names=["image_embed", "high_res_feats_0", "high_res_feats_1"],
                          dynamo=False)
        e, h0, h1 = enc(x)
        args = (e, h0, h1, torch.tensor([[[500.0, 375.0], [0.0, 0.0]]]),
                torch.tensor([[1.0, -1.0]]), torch.zeros(1, 1, 256, 256), torch.tensor([0.0]))
        torch.onnx.export(dec, args, out / "edgetam_decoder.onnx", opset_version=17,
                          input_names=["image_embed", "high_res_feats_0", "high_res_feats_1",
                                       "point_coords", "point_labels", "mask_input", "has_mask_input"],
                          output_names=["low_res_masks", "iou_predictions"],
                          dynamic_axes={"point_coords": {1: "num_points"},
                                        "point_labels": {1: "num_points"}},
                          dynamo=False)
    print("exported to", out)


if __name__ == "__main__":
    main()
