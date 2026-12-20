import 'dart:async';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/widgets.dart';

import 'mask.dart';
import 'processing.dart';

/// Converts a [SelectionMask] to a tinted overlay image for display.
Future<ui.Image> maskToOverlay(SelectionMask mask,
    {Color color = const Color(0x8833AAFF)}) {
  final rgba = Uint8List(mask.width * mask.height * 4);
  final r = (color.r * 255).round(), g = (color.g * 255).round();
  final b = (color.b * 255).round(), a = (color.a * 255).round();
  for (var i = 0; i < mask.data.length; i++) {
    if (mask.data[i] != 0) {
      rgba[i * 4] = r;
      rgba[i * 4 + 1] = g;
      rgba[i * 4 + 2] = b;
      rgba[i * 4 + 3] = a;
    }
  }
  final completer = Completer<ui.Image>();
  ui.decodeImageFromPixels(
      rgba, mask.width, mask.height, ui.PixelFormat.rgba8888, completer.complete);
  return completer.future;
}

/// Shows a photo with an optional mask overlay and reports taps in original
/// image pixel coordinates.
class SelectableImage extends StatelessWidget {
  const SelectableImage({
    super.key,
    required this.image,
    this.overlay,
    this.points = const [],
    this.onTap,
  });

  /// The photo, already decoded for display.
  final ui.Image image;

  /// Mask overlay from [maskToOverlay], same size as [image].
  final ui.Image? overlay;

  /// Points to draw as markers.
  final List<SelectPoint> points;

  /// Called with the tap position in image pixels.
  final void Function(Offset imagePoint)? onTap;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(builder: (context, c) {
      final iw = image.width.toDouble(), ih = image.height.toDouble();
      final scale = (c.maxWidth / iw).clamp(0.0, c.maxHeight / ih);
      final size = Size(iw * scale, ih * scale);
      return Center(
        child: GestureDetector(
          onTapUp: (d) => onTap?.call(d.localPosition / scale),
          child: CustomPaint(
            size: size,
            painter: _Painter(image, overlay, points, scale),
          ),
        ),
      );
    });
  }
}

class _Painter extends CustomPainter {
  _Painter(this.image, this.overlay, this.points, this.scale);
  final ui.Image image;
  final ui.Image? overlay;
  final List<SelectPoint> points;
  final double scale;

  @override
  void paint(Canvas canvas, Size size) {
    final dst = Offset.zero & size;
    final src = Rect.fromLTWH(
        0, 0, image.width.toDouble(), image.height.toDouble());
    final paint = Paint()..filterQuality = FilterQuality.medium;
    canvas.drawImageRect(image, src, dst, paint);
    if (overlay != null) canvas.drawImageRect(overlay!, src, dst, paint);
    for (final p in points) {
      final c = Offset(p.x * scale, p.y * scale);
      canvas.drawCircle(c, 9, Paint()..color = const Color(0xFFFFFFFF));
      canvas.drawCircle(
          c,
          6,
          Paint()
            ..color = p.label == PointLabel.positive
                ? const Color(0xFF2E7D32)
                : const Color(0xFFC62828));
    }
  }

  @override
  bool shouldRepaint(_Painter old) =>
      old.image != image || old.overlay != overlay || old.points != points;
}
