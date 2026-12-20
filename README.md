# select_anything

A Flutter package for on-device object segmentation and removal. Give it a
photo and a tap or a box, and it returns the object's mask, a cutout, or the
photo with the object erased. Everything runs on the device, with no server.

- **Select:** [EdgeTAM](https://github.com/facebookresearch/EdgeTAM), a mobile
  version of Meta's SAM 2 (about 16 FPS on an iPhone 15 Pro Max per its paper).
- **Erase:** [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN), a mobile
  inpainting model (ICCV 2023).
- **Runtime:** ONNX Runtime through
  [flutter_onnxruntime](https://pub.dev/packages/flutter_onnxruntime), with Core ML on iOS and XNNPACK on Android.

Models are downloaded on first use and cached, so they don't bloat your app:
about 36 MB for selection and about 30 MB more for erasing, fetched only when you
first erase.

## Demo

Recorded on a Redmi Note 14S (Helio G99) with the example app: draw a box to
select the car, cut it out, then tap the sign and erase it (waits sped up).

<p align="center"><img src="https://raw.githubusercontent.com/siromermer/select_anything/main/doc/demo.gif" width="320" alt="Selecting, cutting out and erasing on a phone"></p>

Select an object with one tap, or draw a box around it, then cut it out:

![Tap a car, get its mask, cut it out](https://raw.githubusercontent.com/siromermer/select_anything/main/doc/demo_select.jpg)

Or erase it, and MI-GAN fills in the background:

![Tap a sign, get its mask, erase it](https://raw.githubusercontent.com/siromermer/select_anything/main/doc/demo_erase.jpg)

These are real outputs of the bundled EdgeTAM and MI-GAN models. Sample photo
from the [SAM 2 / EdgeTAM repository](https://github.com/facebookresearch/EdgeTAM)
(Apache 2.0).

## Android release builds

ONNX Runtime calls its Java classes from native code, so R8 must not rename
them. Without this rule, release builds crash on the first inference. Add it to
`android/app/proguard-rules.pro`:

```
-keep class ai.onnxruntime.** { *; }
```

Then reference that file from the `release` build type, as the example does.

## Installation

```sh
flutter pub add select_anything
```

On Android, also add the R8 rule from [Android release builds](#android-release-builds).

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

### Erase with your own mask

You don't need the segmentation model to erase. Any mask works: one the
user paints, or one from another model such as YOLO segmentation. Only the
MI-GAN model (~30 MB) is downloaded.

```dart
final path = await ModelStore().ensure(SelectAnythingModels.defaultInpainter);
final inpainter = await MiGanInpainter.open(path);

// 255 = erase, 0 = keep, same size as the photo.
final mask = SelectionMask(photo.width, photo.height, maskBytes);
final cleaned = await inpainter.erase(photo, mask);
```

## Models

Pick a segmentation model with `SelectAnythingModels(segmentation: ...)`:

| Model | Input | Download | Notes |
|---|---|---|---|
| `edgeTam` (default) | 1024 px | ~36 MB | Fastest at full resolution |
| `efficientTamTi` | 1024 px | ~42 MB | |
| `efficientTamS` | 1024 px | ~106 MB | Most accurate, slowest |
| `efficientTamTi512` | 512 px | ~42 MB | Fastest overall, coarser masks |
| `efficientTamS512` | 512 px | ~106 MB | |


| File | Source | License |
|---|---|---|
| `edgetam_*.onnx` | [EdgeTAM](https://github.com/facebookresearch/EdgeTAM), exported with [`tool/export_onnx.py`](tool/export_onnx.py) | Apache 2.0 |
| `efficienttam_*.onnx` | [EfficientTAM](https://github.com/yformer/EfficientTAM), exported with the same script | Apache 2.0 |
| `migan_pipeline_v2.onnx` | [Authors' pre-converted pipeline](https://huggingface.co/andraniksargsyan/migan) | MIT (MI-GAN) |

You can host the files yourself and pass a custom `SelectAnythingModels`.

Every export was checked against its PyTorch model on a test photo, with three
taps each. Masks overlap at 96 to 99.7% IoU. The one exception is one ambiguous
tap on `efficientTamTi512`, where the two picked a different part of the object.
The 512 px models are the most sensitive to resize differences.

## Speed on a phone

Measured on a Redmi Note 14S (MediaTek Helio G99, mid-range, 2025). Release
build, ONNX Runtime CPU with XNNPACK, 1800x1200 photo, median of runs:

| Model | Prepare photo (once) | Each tap |
|---|---|---|
| `edgeTam` | 2.7 s | 0.47 s |
| `efficientTamTi` | 5.0 s | 0.44 s |
| `efficientTamS` | 11.7 s | 0.49 s |
| `efficientTamTi512` | 1.3 s | 0.18 s |
| `efficientTamS512` | 3.3 s | 0.19 s |

Erasing with MI-GAN took 2.7 s. Reproduce with `example/lib/bench.dart`.

## Platform support

The package runs models with ONNX Runtime 1.28 through
[flutter_onnxruntime](https://pub.dev/packages/flutter_onnxruntime) 1.10. All
model files use ONNX opset 17, which that runtime supports.

| | Requirement | Tested |
|---|---|---|
| Android | API 24 (Android 7.0) or newer | API 26 to 36, see below |
| Android CPU | arm64-v8a, armeabi-v7a, x86_64 | arm64-v8a only |
| iOS | iOS 16.0 or newer | Untested |
| iOS Simulator | arm64, x86_64 | Untested |
| Web, desktop | Not supported | |
| Dart SDK | 3.14 or newer | 3.14 (Flutter 3.50) |

Full runs (EdgeTAM select on a 1800x1200 photo, then erase), release builds:

| Device | Android | Encode | Select per tap | Erase |
|---|---|---|---|---|
| Galaxy S24 Ultra | 16 (API 36) | 0.73 s | 0.15 s | 0.76 s |
| Pixel 5 | 11 (API 30) | 2.1 s | 0.35–0.45 s | not measured |
| Redmi Note 14S | 14 (API 34) | 2.7 s | 0.47 s | 2.7 s |
| Arm emulator | 8.0 (API 26) | 0.9 s | 0.14 s | 1.4 s |

The three Test Lab runs produced identical masks. The app also started without errors on a
Galaxy A03s (Android 13) and an AQUOS sense2 (Android 9), but those test runs
ended before the first model finished, so they have no timings. The Galaxy S24,
Pixel 5 and emulator runs were on Firebase Test Lab. Erase times exclude the
first call, which loads MI-GAN.

Older or low-RAM devices will be slower, and the 1024 px EfficientTAM S model
needs the most memory. Reports from other devices are welcome.

## Status

This is an early version. Selection has been checked against the reference model.
Hardware acceleration (NNAPI, GPU) and quantized models are not in yet.

## License and credits

The package code is under the [MIT License](LICENSE). The models are not part
of the package. They are downloaded at runtime and keep their own licenses.
Copies of those licenses are in [`third_party/`](third_party/).

| Model | Authors | License | Paper |
|---|---|---|---|
| [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) | Meta | [Apache 2.0](third_party/LICENSE-EdgeTAM) | [arXiv:2501.07256](https://arxiv.org/abs/2501.07256) |
| [EfficientTAM](https://github.com/yformer/EfficientTAM) | Meta | [Apache 2.0](third_party/LICENSE-EfficientTAM) | [arXiv:2411.18933](https://arxiv.org/abs/2411.18933) |
| [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) | Picsart AI Research | [MIT](third_party/LICENSE-MI-GAN) | [ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Sargsyan_MI-GAN_A_Simple_Baseline_for_Image_Inpainting_on_Mobile_Devices_ICCV_2023_paper.pdf) |

The ONNX files in this repository's release were exported from the official
checkpoints with [`tool/export_onnx.py`](tool/export_onnx.py), without
retraining. The MI-GAN file is the authors' own ONNX export.

If you use this package in research, please cite the models:

<details>
<summary>BibTeX</summary>

```bibtex
@article{zhou2025edgetam,
  title={EdgeTAM: On-Device Track Anything Model},
  author={Zhou, Chong and Zhu, Chenchen and Xiong, Yunyang and Suri, Saksham and Xiao, Fanyi and Wu, Lemeng and Krishnamoorthi, Raghuraman and Dai, Bo and Loy, Chen Change and Chandra, Vikas and Soran, Bilge},
  journal={arXiv preprint arXiv:2501.07256},
  year={2025}
}

@article{xiong2024efficienttam,
  title={Efficient Track Anything},
  author={Xiong, Yunyang and Zhou, Chong and Xiang, Xiaoyu and Wu, Lemeng and Zhu, Chenchen and Liu, Zechun and Suri, Saksham and Varadarajan, Balakrishnan and Akula, Ramya and Iandola, Forrest and Krishnamoorthi, Raghuraman and Soran, Bilge and Chandra, Vikas},
  journal={arXiv preprint arXiv:2411.18933},
  year={2024}
}

@InProceedings{Sargsyan_2023_ICCV,
  author={Sargsyan, Andranik and Navasardyan, Shant and Xu, Xingqian and Shi, Humphrey},
  title={MI-GAN: A Simple Baseline for Image Inpainting on Mobile Devices},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2023},
  pages={7335-7345}
}
```

</details>
