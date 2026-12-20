import 'package:flutter/foundation.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:image/image.dart' as img;

import 'mask.dart';
import 'models.dart';
import 'processing.dart';

/// Promptable segmentation with a SAM 2 family model (EdgeTAM by default).
///
/// Call [setImage] once per photo (runs the heavy encoder), then [predict] as
/// often as the user taps (runs the light decoder).
class Segmenter {
  Segmenter._(this.model, this._encoder, this._decoder);

  /// Opens both ONNX sessions from local file paths.
  static Future<Segmenter> open({
    SegmentationModel model = SegmentationModel.edgeTam,
    required String encoderPath,
    required String decoderPath,
    OrtSessionOptions? options,
  }) async {
    final ort = OnnxRuntime();
    final opts = options ?? defaultSessionOptions();
    final enc = await ort.createSession(encoderPath, options: opts);
    final dec = await ort.createSession(decoderPath, options: opts);
    return Segmenter._(model, enc, dec);
  }

  /// Hardware acceleration first, CPU as fallback.
  static OrtSessionOptions defaultSessionOptions() {
    final accel = switch (defaultTargetPlatform) {
      TargetPlatform.iOS || TargetPlatform.macOS => OrtProvider.CORE_ML,
      TargetPlatform.android => OrtProvider.XNNPACK,
      _ => null,
    };
    return OrtSessionOptions(providers: [?accel, OrtProvider.CPU]);
  }

  /// The model these sessions run.
  final SegmentationModel model;

  final OrtSession _encoder;
  final OrtSession _decoder;

  OrtValue? _embed, _hr0, _hr1;
  int? _width, _height;

  /// Whether an image has been encoded.
  bool get hasImage => _embed != null;

  /// Encodes [image]. Previous embeddings are released.
  Future<void> setImage(img.Image image) async {
    await _releaseEmbeddings();
    final size = model.inputSize;
    final input = await compute(_encoderInput, (image, size));
    final tensor = await OrtValue.fromList(input, [1, 3, size, size]);
    try {
      final out = await _encoder.run({'image': tensor});
      _embed = out['image_embed'];
      _hr0 = out['high_res_feats_0'];
      _hr1 = out['high_res_feats_1'];
      _width = image.width;
      _height = image.height;
    } finally {
      await tensor.dispose();
    }
  }

  /// Predicts a mask for the given points and/or box, in original image
  /// pixel coordinates. Box is (left, top, right, bottom).
  Future<SelectionMask> predict({
    List<SelectPoint> points = const [],
    (double, double, double, double)? box,
  }) async {
    if (!hasImage) throw StateError('Call setImage() first.');
    if (points.isEmpty && box == null) {
      return SelectionMask.empty(_width!, _height!);
    }
    final p = promptTensors(
      points: points,
      box: box,
      imageWidth: _width!,
      imageHeight: _height!,
      size: model.inputSize,
    );
    final low = model.lowResSize;
    final coords = await OrtValue.fromList(p.coords, [1, p.count, 2]);
    final labels = await OrtValue.fromList(p.labels, [1, p.count]);
    final maskIn = await OrtValue.fromList(Float32List(low * low), [
      1,
      1,
      low,
      low,
    ]);
    final hasMask = await OrtValue.fromList(Float32List(1), [1]);
    Map<String, OrtValue>? out;
    try {
      out = await _decoder.run({
        'image_embed': _embed!,
        if (model.highResFeatures) 'high_res_feats_0': _hr0!,
        if (model.highResFeatures) 'high_res_feats_1': _hr1!,
        'point_coords': coords,
        'point_labels': labels,
        'mask_input': maskIn,
        'has_mask_input': hasMask,
      });
      final masks = Float32List.fromList(
        (await out['low_res_masks']!.asFlattenedList()).cast<double>(),
      );
      final iou = (await out['iou_predictions']!.asFlattenedList())
          .map((e) => (e as num).toDouble())
          .toList();
      return await compute(_decode, (masks, iou, _width!, _height!, low));
    } finally {
      for (final v in [coords, labels, maskIn, hasMask, ...?out?.values]) {
        await v.dispose();
      }
    }
  }

  Future<void> _releaseEmbeddings() async {
    for (final v in [_embed, _hr0, _hr1]) {
      await v?.dispose();
    }
    _embed = _hr0 = _hr1 = null;
  }

  /// Releases native resources.
  Future<void> close() async {
    await _releaseEmbeddings();
    await _encoder.close();
    await _decoder.close();
  }
}

Float32List _encoderInput((img.Image, int) a) =>
    encoderInput(a.$1, size: a.$2);

SelectionMask _decode((Float32List, List<double>, int, int, int) a) =>
    decodeMask(
      lowResMasks: a.$1,
      iouPredictions: a.$2,
      imageWidth: a.$3,
      imageHeight: a.$4,
      lowResSize: a.$5,
    );
