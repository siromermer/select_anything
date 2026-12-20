import 'dart:typed_data';

/// A binary mask at image resolution: 255 = selected, 0 = not selected.
class SelectionMask {
  SelectionMask(this.width, this.height, this.data)
      : assert(data.length == width * height);

  /// An empty mask.
  factory SelectionMask.empty(int width, int height) =>
      SelectionMask(width, height, Uint8List(width * height));

  final int width;
  final int height;
  final Uint8List data;

  /// Model confidence for this mask (predicted IoU), if known.
  double? score;

  bool operator [](int i) => data[i] != 0;

  /// Number of selected pixels.
  int get area {
    var n = 0;
    for (final v in data) {
      if (v != 0) n++;
    }
    return n;
  }

  bool get isEmpty => area == 0;

  /// Tight bounding box as (left, top, right, bottom), exclusive right/bottom.
  /// Null when the mask is empty.
  (int, int, int, int)? get bounds {
    var l = width, t = height, r = -1, b = -1;
    for (var y = 0; y < height; y++) {
      final row = y * width;
      for (var x = 0; x < width; x++) {
        if (data[row + x] != 0) {
          if (x < l) l = x;
          if (x > r) r = x;
          if (y < t) t = y;
          if (y > b) b = y;
        }
      }
    }
    return r < 0 ? null : (l, t, r + 1, b + 1);
  }

  /// Grows the selection by [radius] pixels (square structuring element).
  /// Useful before erasing so object edges and shadows are covered.
  SelectionMask dilate(int radius) {
    if (radius <= 0) return this;
    // Separable max filter: horizontal pass then vertical pass.
    final tmp = Uint8List(width * height);
    for (var y = 0; y < height; y++) {
      final row = y * width;
      var lastOn = -1 << 30;
      // Forward sweep records distance to last "on" pixel to the left.
      final left = Int32List(width);
      for (var x = 0; x < width; x++) {
        if (data[row + x] != 0) lastOn = x;
        left[x] = x - lastOn;
      }
      var nextOn = 1 << 30;
      for (var x = width - 1; x >= 0; x--) {
        if (data[row + x] != 0) nextOn = x;
        if (left[x] <= radius || nextOn - x <= radius) tmp[row + x] = 255;
      }
    }
    final out = Uint8List(width * height);
    final up = Int32List(height);
    for (var x = 0; x < width; x++) {
      var lastOn = -1 << 30;
      for (var y = 0; y < height; y++) {
        if (tmp[y * width + x] != 0) lastOn = y;
        up[y] = y - lastOn;
      }
      var nextOn = 1 << 30;
      for (var y = height - 1; y >= 0; y--) {
        if (tmp[y * width + x] != 0) nextOn = y;
        if (up[y] <= radius || nextOn - y <= radius) out[y * width + x] = 255;
      }
    }
    return SelectionMask(width, height, out)..score = score;
  }

  /// Keeps only the largest 4-connected region.
  SelectionMask largestRegion() {
    final labels = Int32List(width * height);
    final stack = <int>[];
    var bestLabel = 0, bestSize = 0, label = 0;
    for (var i = 0; i < data.length; i++) {
      if (data[i] == 0 || labels[i] != 0) continue;
      label++;
      var size = 0;
      stack.add(i);
      labels[i] = label;
      while (stack.isNotEmpty) {
        final p = stack.removeLast();
        size++;
        final x = p % width, y = p ~/ width;
        void visit(int q) {
          if (data[q] != 0 && labels[q] == 0) {
            labels[q] = label;
            stack.add(q);
          }
        }

        if (x > 0) visit(p - 1);
        if (x < width - 1) visit(p + 1);
        if (y > 0) visit(p - width);
        if (y < height - 1) visit(p + width);
      }
      if (size > bestSize) {
        bestSize = size;
        bestLabel = label;
      }
    }
    final out = Uint8List(width * height);
    if (bestLabel != 0) {
      for (var i = 0; i < out.length; i++) {
        if (labels[i] == bestLabel) out[i] = 255;
      }
    }
    return SelectionMask(width, height, out)..score = score;
  }

  /// Union with another mask of the same size.
  SelectionMask union(SelectionMask other) {
    assert(other.width == width && other.height == height);
    final out = Uint8List(width * height);
    for (var i = 0; i < out.length; i++) {
      out[i] = (data[i] | other.data[i]) != 0 ? 255 : 0;
    }
    return SelectionMask(width, height, out);
  }
}
