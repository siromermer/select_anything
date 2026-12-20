// Pure-Dart pre and post processing. No Flutter or native imports, so it can
// run in an isolate and be unit tested on any machine.
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

import 'mask.dart';

/// Whether a tap marks the object (positive) or the background (negative).
enum PointLabel { positive, negative }

/// A user prompt point in original image pixel coordinates.
class SelectPoint {
  const SelectPoint(this.x, this.y, [this.label = PointLabel.positive]);
  final double x;
  final double y;
  final PointLabel label;
}

/// EdgeTAM / SAM 2 constants.
const int kEncoderSize = 1024;
const int kLowResMaskSize = 256;
const _mean = [123.675, 116.28, 103.53];
const _std = [58.395, 57.12, 57.375];

/// Resizes [image] to 1024x1024 (no aspect preservation, matching the
/// exported model) and returns a normalized NCHW float tensor.
Float32List encoderInput(img.Image image, {int size = kEncoderSize}) {
  final resized = (image.width == size && image.height == size)
      ? image
      : img.copyResize(
          image,
          width: size,
          height: size,
          interpolation: img.Interpolation.linear,
        );
  final plane = size * size;
  final out = Float32List(3 * plane);
  var i = 0;
  for (final p in resized) {
    out[i] = (p.r - _mean[0]) / _std[0];
    out[plane + i] = (p.g - _mean[1]) / _std[1];
    out[2 * plane + i] = (p.b - _mean[2]) / _std[2];
    i++;
  }
  return out;
}

/// Prompt tensors for the decoder: coordinates [1, N, 2] and labels [1, N].
///
/// SAM label codes: 1 positive, 0 negative, 2 box top-left, 3 box
/// bottom-right, -1 padding. A padding point is appended when no box is
/// given, as in the reference SAM predictor.
({Float32List coords, Float32List labels, int count}) promptTensors({
  required List<SelectPoint> points,
  (double, double, double, double)? box,
  required int imageWidth,
  required int imageHeight,
  int size = kEncoderSize,
}) {
  final sx = size / imageWidth, sy = size / imageHeight;
  final coords = <double>[];
  final labels = <double>[];
  for (final p in points) {
    coords
      ..add(p.x * sx)
      ..add(p.y * sy);
    labels.add(p.label == PointLabel.positive ? 1 : 0);
  }
  if (box != null) {
    final (l, t, r, b) = box;
    coords.addAll([l * sx, t * sy, r * sx, b * sy]);
    labels.addAll([2, 3]);
  } else {
    coords.addAll([0, 0]);
    labels.add(-1);
  }
  return (
    coords: Float32List.fromList(coords),
    labels: Float32List.fromList(labels),
    count: labels.length,
  );
}

/// Picks the mask with the highest predicted IoU from decoder output
/// `low_res_masks` [1, M, 256, 256] and upsamples its logits bilinearly to the
/// original image size, thresholding at 0.
SelectionMask decodeMask({
  required Float32List lowResMasks,
  required List<double> iouPredictions,
  required int imageWidth,
  required int imageHeight,
  int lowResSize = kLowResMaskSize,
}) {
  var best = 0;
  for (var i = 1; i < iouPredictions.length; i++) {
    if (iouPredictions[i] > iouPredictions[best]) best = i;
  }
  final n = lowResSize;
  final offset = best * n * n;
  final out = Uint8List(imageWidth * imageHeight);
  // Map pixel centers (align_corners = false).
  final scaleX = n / imageWidth, scaleY = n / imageHeight;
  final x0s = Int32List(imageWidth), x1s = Int32List(imageWidth);
  final fxs = Float32List(imageWidth);
  for (var x = 0; x < imageWidth; x++) {
    final sx = math.max(0.0, (x + 0.5) * scaleX - 0.5);
    final x0 = math.min(sx.floor(), n - 1);
    x0s[x] = x0;
    x1s[x] = math.min(x0 + 1, n - 1);
    fxs[x] = sx - x0;
  }
  for (var y = 0; y < imageHeight; y++) {
    final sy = math.max(0.0, (y + 0.5) * scaleY - 0.5);
    final y0 = math.min(sy.floor(), n - 1);
    final y1 = math.min(y0 + 1, n - 1);
    final fy = sy - y0;
    final r0 = offset + y0 * n, r1 = offset + y1 * n;
    final row = y * imageWidth;
    for (var x = 0; x < imageWidth; x++) {
      final fx = fxs[x];
      final a = lowResMasks[r0 + x0s[x]], b = lowResMasks[r0 + x1s[x]];
      final c = lowResMasks[r1 + x0s[x]], d = lowResMasks[r1 + x1s[x]];
      final top = a + (b - a) * fx, bot = c + (d - c) * fx;
      if (top + (bot - top) * fy > 0) out[row + x] = 255;
    }
  }
  return SelectionMask(imageWidth, imageHeight, out)
    ..score = iouPredictions.isEmpty ? null : iouPredictions[best];
}

/// Returns an RGBA image where pixels outside [mask] are transparent,
/// cropped to the mask bounds when [crop] is true.
img.Image cutout(img.Image image, SelectionMask mask, {bool crop = true}) {
  assert(image.width == mask.width && image.height == mask.height);
  final bounds = mask.bounds;
  if (bounds == null) {
    return img.Image(width: 1, height: 1, numChannels: 4);
  }
  final (l, t, r, b) = crop ? bounds : (0, 0, image.width, image.height);
  final out = img.Image(width: r - l, height: b - t, numChannels: 4);
  for (var y = t; y < b; y++) {
    for (var x = l; x < r; x++) {
      final p = image.getPixel(x, y);
      final a = mask.data[y * image.width + x];
      out.setPixelRgba(x - l, y - t, p.r, p.g, p.b, a);
    }
  }
  return out;
}

/// Image as uint8 NCHW RGB, as the MI-GAN pipeline expects.
Uint8List imageToChwUint8(img.Image image) {
  final plane = image.width * image.height;
  final out = Uint8List(3 * plane);
  var i = 0;
  for (final p in image) {
    out[i] = p.r.toInt();
    out[plane + i] = p.g.toInt();
    out[2 * plane + i] = p.b.toInt();
    i++;
  }
  return out;
}

/// MI-GAN mask convention: 255 = keep, 0 = fill. Our masks are 255 = selected,
/// so selected pixels become holes.
Uint8List maskToMiGan(SelectionMask mask) {
  final out = Uint8List(mask.data.length);
  for (var i = 0; i < out.length; i++) {
    out[i] = mask.data[i] != 0 ? 0 : 255;
  }
  return out;
}

/// Converts uint8 NCHW RGB back to an image.
img.Image chwUint8ToImage(Uint8List data, int width, int height) {
  final plane = width * height;
  final out = img.Image(width: width, height: height);
  var i = 0;
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      out.setPixelRgb(x, y, data[i], data[plane + i], data[2 * plane + i]);
      i++;
    }
  }
  return out;
}

/// Copies inpainted pixels into [original] only inside [mask], so untouched
/// areas keep full quality.
img.Image composite(img.Image original, img.Image filled, SelectionMask mask) {
  final out = original.clone();
  for (var y = 0; y < original.height; y++) {
    for (var x = 0; x < original.width; x++) {
      if (mask.data[y * original.width + x] != 0) {
        final p = filled.getPixel(x, y);
        out.setPixelRgb(x, y, p.r, p.g, p.b);
      }
    }
  }
  return out;
}
