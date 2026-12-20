# select_anything

Tap an object in a photo to select it, then cut it out or erase it. Everything
runs on the device, with no server.

- **Select:** [EdgeTAM](https://github.com/facebookresearch/EdgeTAM), a mobile
  version of Meta's SAM 2 (about 16 FPS on an iPhone 15 Pro Max per its paper).
- **Erase:** [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN), a mobile
  inpainting model (ICCV 2023).
- **Runtime:** ONNX Runtime through
  [flutter_onnxruntime](https://pub.dev/packages/flutter_onnxruntime), with Core ML on iOS and XNNPACK on Android.

Models are downloaded on first use and cached, so they don't bloat your app:
about 36 MB for selection and about 30 MB more for erasing, fetched only when you
first erase.

## Usage

```dart
import 'package:select_anything/select_anything.dart';

final sa = await SelectAnything.load(
  onProgress: (spec, received, total) => print('${spec.fileName} $received/$total'),
);

await sa.setImage(photo);                 // package:image Image, once per photo
final mask = await sa.select([
  SelectPoint(320, 410),                  // tap on the object
  SelectPoint(500, 90, PointLabel.negative), // optional: tap to exclude
]);

final sticker = sa.cutout(mask);          // RGBA, cropped, transparent background
final cleaned = await sa.erase(mask);     // object removed, hole filled
```

`SelectableImage` and `maskToOverlay` help you build the tap UI. The
[example](example/lib/main.dart) is a complete editor.

## Models

| File | Source | License |
|---|---|---|
| `edgetam_encoder.onnx`, `edgetam_decoder.onnx` | Exported with [`tool/export_edgetam.py`](tool/export_edgetam.py) | Apache 2.0 (EdgeTAM) |
| `migan_pipeline_v2.onnx` | [Authors' pre-converted pipeline](https://huggingface.co/andraniksargsyan/migan) | MIT (MI-GAN) |

You can host the files yourself and pass a custom `SelectAnythingModels`.

The EdgeTAM export was checked against the PyTorch model on a test photo: the
masks overlap at 98.8% IoU.

## Status

This is an early version. Selection has been checked against the reference model.
Erasing and on-device speed have not yet been measured on real phones.
