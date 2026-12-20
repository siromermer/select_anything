import 'package:image/image.dart' as img;

import 'inpainter.dart';
import 'mask.dart';
import 'model_store.dart';
import 'models.dart';
import 'processing.dart';
import 'segmenter.dart';

/// One-stop API: load models, set a photo, tap to select, cut out or erase.
///
/// ```dart
/// final sa = await SelectAnything.load(
///   onProgress: (spec, received, total) => print('${spec.fileName} $received'),
/// );
/// await sa.setImage(photo);
/// final mask = await sa.select([SelectPoint(320, 410)]);
/// final sticker = sa.cutout(mask);      // transparent PNG-ready image
/// final cleaned = await sa.erase(mask); // object removed
/// ```
class SelectAnything {
  SelectAnything._(this._segmenter, this._inpainterLoader);

  /// Downloads (first run only) and opens the models.
  ///
  /// The inpainting model is loaded lazily on the first [erase] call so apps
  /// that only cut out never download it.
  static Future<SelectAnything> load({
    SelectAnythingModels models = SelectAnythingModels.defaults,
    ModelStore? store,
    DownloadProgress? onProgress,
  }) async {
    final s = store ?? ModelStore();
    final enc = await s.ensure(models.encoder, onProgress: onProgress);
    final dec = await s.ensure(models.decoder, onProgress: onProgress);
    final seg = await Segmenter.open(
      model: models.segmentation,
      encoderPath: enc,
      decoderPath: dec,
    );
    return SelectAnything._(seg, () async {
      final p = await s.ensure(models.inpainter, onProgress: onProgress);
      return MiGanInpainter.open(p);
    });
  }

  final Segmenter _segmenter;

  /// The segmentation model in use.
  SegmentationModel get model => _segmenter.model;
  final Future<MiGanInpainter> Function() _inpainterLoader;
  Future<MiGanInpainter>? _inpainter;
  img.Image? _image;

  /// The current photo.
  img.Image? get image => _image;

  /// Sets the photo to work on and encodes it (the slow step, once per photo).
  Future<void> setImage(img.Image image) async {
    // Bake EXIF orientation so taps match what the user sees.
    _image = img.bakeOrientation(image);
    await _segmenter.setImage(_image!);
  }

  /// Returns the object under the given taps (and/or inside [box]).
  Future<SelectionMask> select(
    List<SelectPoint> points, {
    (double, double, double, double)? box,
    bool keepLargestRegion = true,
  }) async {
    final m = await _segmenter.predict(points: points, box: box);
    return keepLargestRegion ? m.largestRegion() : m;
  }

  /// The selected object on a transparent background, cropped to fit.
  img.Image cutout(SelectionMask mask, {bool crop = true}) =>
      _cutout(_requireImage(), mask, crop: crop);

  /// Removes the selected object and fills the hole.
  Future<img.Image> erase(SelectionMask mask, {int growBy = 8}) async {
    final inpainter = await (_inpainter ??= _inpainterLoader());
    return inpainter.erase(_requireImage(), mask, growBy: growBy);
  }

  img.Image _requireImage() =>
      _image ?? (throw StateError('Call setImage() first.'));

  Future<void> close() async {
    await _segmenter.close();
    if (_inpainter != null) await (await _inpainter!).close();
  }
}

img.Image _cutout(img.Image image, SelectionMask mask, {bool crop = true}) =>
    cutout(image, mask, crop: crop);
