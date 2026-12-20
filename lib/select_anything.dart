/// Tap-to-select, cut out and erase objects in photos, fully on-device.
///
/// Uses EdgeTAM (a mobile SAM 2 variant) for promptable segmentation and
/// MI-GAN for inpainting, both running through ONNX Runtime.
library;

export 'src/inpainter.dart';
export 'src/mask.dart';
export 'src/model_store.dart';
export 'src/models.dart';
export 'src/processing.dart' show cutout, SelectPoint, PointLabel;
export 'src/segmenter.dart';
export 'src/select_anything.dart';
export 'src/widgets.dart';
