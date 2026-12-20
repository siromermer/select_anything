import 'package:flutter/foundation.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:image/image.dart' as img;

import 'mask.dart';
import 'processing.dart';

/// Object removal with the MI-GAN ONNX pipeline.
///
/// The pipeline crops around the hole, runs at 512x512 and blends back, so it
/// accepts any image size.
class MiGanInpainter {
  MiGanInpainter._(this._session);

  static Future<MiGanInpainter> open(
    String modelPath, {
    OrtSessionOptions? options,
  }) async {
    final s = await OnnxRuntime().createSession(
      modelPath,
      options: options ?? OrtSessionOptions(providers: [OrtProvider.CPU]),
    );
    return MiGanInpainter._(s);
  }

  final OrtSession _session;

  /// Fills the pixels selected in [mask] and returns a new image.
  ///
  /// [growBy] dilates the mask first so edges and soft shadows go too.
  Future<img.Image> erase(
    img.Image image,
    SelectionMask mask, {
    int growBy = 8,
  }) async {
    if (mask.width != image.width || mask.height != image.height) {
      throw ArgumentError('Mask and image sizes differ.');
    }
    final grown = growBy > 0 ? await compute(_dilate, (mask, growBy)) : mask;
    final (rgb, hole) = await compute(_prepare, (image, grown));
    final w = image.width, h = image.height;
    final imageT = await OrtValue.fromList(rgb, [1, 3, h, w]);
    final maskT = await OrtValue.fromList(hole, [1, 1, h, w]);
    Map<String, OrtValue>? out;
    try {
      out = await _session.run({'image': imageT, 'mask': maskT});
      final result = Uint8List.fromList(
        (await out.values.first.asFlattenedList())
            .map((e) => (e as num).toInt())
            .toList(),
      );
      return await compute(_finish, (image, result, grown));
    } finally {
      for (final v in [imageT, maskT, ...?out?.values]) {
        await v.dispose();
      }
    }
  }

  Future<void> close() => _session.close();
}

SelectionMask _dilate((SelectionMask, int) a) => a.$1.dilate(a.$2);

(Uint8List, Uint8List) _prepare((img.Image, SelectionMask) a) =>
    (imageToChwUint8(a.$1), maskToMiGan(a.$2));

img.Image _finish((img.Image, Uint8List, SelectionMask) a) {
  final filled = chwUint8ToImage(a.$2, a.$1.width, a.$1.height);
  return composite(a.$1, filled, a.$3);
}
