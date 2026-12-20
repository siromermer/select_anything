import 'dart:async';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/widgets.dart';

import 'mask.dart';
import 'processing.dart';

/// Converts a [SelectionMask] to a tinted overlay image for display.
Future<ui.Image> maskToOverlay(
  SelectionMask mask, {
  Color color = const Color(0x8833AAFF),
}) {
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
    rgba,
    mask.width,
    mask.height,
    ui.PixelFormat.rgba8888,
    completer.complete,
  );
  return completer.future;
}

/// Shows a photo with an optional mask overlay. Reports taps, or a dragged
/// box when [drawBox] is true, in original image pixel coordinates.
class SelectableImage extends StatefulWidget {
  const SelectableImage({
    super.key,
    required this.image,
    this.overlay,
    this.points = const [],
    this.box,
    this.drawBox = false,
    this.onTap,
    this.onBoxDrawn,
  });

  /// The photo, already decoded for display.
  final ui.Image image;

  /// Mask overlay from [maskToOverlay], same size as [image].
  final ui.Image? overlay;

  /// Points to draw as markers.
  final List<SelectPoint> points;

  /// Box prompt to draw, in image pixels.
  final Rect? box;

  /// When true, dragging draws a box instead of tapping points.
  final bool drawBox;

  /// Called with the tap position in image pixels.
  final void Function(Offset imagePoint)? onTap;

  /// Called when the user finishes dragging a box, in image pixels.
  final void Function(Rect imageBox)? onBoxDrawn;

  @override
  State<SelectableImage> createState() => _SelectableImageState();
}

class _SelectableImageState extends State<SelectableImage> {
  Offset? _dragStart;
  Rect? _dragBox;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, c) {
        final iw = widget.image.width.toDouble();
        final ih = widget.image.height.toDouble();
        final scale = (c.maxWidth / iw).clamp(0.0, c.maxHeight / ih);
        final size = Size(iw * scale, ih * scale);
        Offset toImage(Offset p) => Offset(
          (p.dx / scale).clamp(0.0, iw),
          (p.dy / scale).clamp(0.0, ih),
        );
        return Center(
          child: GestureDetector(
            onTapUp: widget.drawBox
                ? null
                : (d) => widget.onTap?.call(toImage(d.localPosition)),
            onPanStart: widget.drawBox
                ? (d) => setState(() {
                    _dragStart = toImage(d.localPosition);
                    _dragBox = Rect.fromPoints(_dragStart!, _dragStart!);
                  })
                : null,
            onPanUpdate: widget.drawBox
                ? (d) => setState(
                    () => _dragBox = Rect.fromPoints(
                      _dragStart!,
                      toImage(d.localPosition),
                    ),
                  )
                : null,
            onPanEnd: widget.drawBox
                ? (_) {
                    final b = _dragBox;
                    setState(() {
                      _dragStart = null;
                      _dragBox = null;
                    });
                    if (b != null && b.width > 4 && b.height > 4) {
                      widget.onBoxDrawn?.call(b);
                    }
                  }
                : null,
            child: CustomPaint(
              size: size,
              painter: _Painter(
                widget.image,
                widget.overlay,
                widget.points,
                _dragBox ?? widget.box,
                scale,
              ),
            ),
          ),
        );
      },
    );
  }
}

class _Painter extends CustomPainter {
  _Painter(this.image, this.overlay, this.points, this.box, this.scale);
  final ui.Image image;
  final ui.Image? overlay;
  final List<SelectPoint> points;
  final Rect? box;
  final double scale;

  @override
  void paint(Canvas canvas, Size size) {
    final dst = Offset.zero & size;
    final src = Rect.fromLTWH(
      0,
      0,
      image.width.toDouble(),
      image.height.toDouble(),
    );
    final paint = Paint()..filterQuality = FilterQuality.medium;
    canvas.drawImageRect(image, src, dst, paint);
    if (overlay != null) canvas.drawImageRect(overlay!, src, dst, paint);
    if (box != null) {
      final r = Rect.fromLTRB(
        box!.left * scale,
        box!.top * scale,
        box!.right * scale,
        box!.bottom * scale,
      );
      canvas.drawRect(
        r,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 4
          ..color = const Color(0xFFFFFFFF),
      );
      canvas.drawRect(
        r,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2
          ..color = const Color(0xFF3F51B5),
      );
    }
    for (final p in points) {
      final c = Offset(p.x * scale, p.y * scale);
      final positive = p.label == PointLabel.positive;
      canvas.drawCircle(c, 11, Paint()..color = const Color(0xFFFFFFFF));
      canvas.drawCircle(
        c,
        8,
        Paint()
          ..color = positive
              ? const Color(0xFF2E7D32)
              : const Color(0xFFC62828),
      );
      // Plus or minus sign so the marker reads without colour.
      final sign = Paint()
        ..color = const Color(0xFFFFFFFF)
        ..strokeWidth = 2;
      canvas.drawLine(c.translate(-4, 0), c.translate(4, 0), sign);
      if (positive) {
        canvas.drawLine(c.translate(0, -4), c.translate(0, 4), sign);
      }
    }
  }

  @override
  bool shouldRepaint(_Painter old) =>
      old.image != image ||
      old.overlay != overlay ||
      old.points != points ||
      old.box != box;
}
