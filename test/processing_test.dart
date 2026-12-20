import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:select_anything/select_anything.dart';
import 'package:select_anything/src/processing.dart';

void main() {
  group('promptTensors', () {
    test('scales to 1024 and appends a padding point without a box', () {
      final p = promptTensors(
        points: const [
          SelectPoint(900, 600),
          SelectPoint(10, 20, PointLabel.negative),
        ],
        imageWidth: 1800,
        imageHeight: 1200,
      );
      expect(p.count, 3);
      final want = [512, 512, 10 * 1024 / 1800, 20 * 1024 / 1200, 0, 0];
      for (var i = 0; i < want.length; i++) {
        expect(p.coords[i], closeTo(want[i], 1e-4));
      }
      expect(p.labels, [1, 0, -1]);
    });

    test('uses box corner labels instead of padding', () {
      final p = promptTensors(
        points: const [],
        box: (0, 0, 100, 100),
        imageWidth: 100,
        imageHeight: 100,
      );
      expect(p.labels, [2, 3]);
      expect(p.coords, [0, 0, 1024, 1024]);
    });
  });

  test('decodeMask matches the Python reference on real EdgeTAM output', () {
    // Decoder output for truck.jpg (1800x1200) tapped at (500, 375), exported
    // with tool/export_edgetam.py. Reference upsampled with OpenCV bilinear.
    final raw = File('test/fixtures/truck_lowres_mask.f32').readAsBytesSync();
    final low = raw.buffer.asFloat32List(raw.offsetInBytes, raw.length ~/ 4);
    final mask = decodeMask(
      lowResMasks: Float32List.fromList(low),
      iouPredictions: const [0.7],
      imageWidth: 1800,
      imageHeight: 1200,
    );
    final ref = img.decodePng(
      File('test/fixtures/truck_ref_mask.png').readAsBytesSync(),
    )!;
    var inter = 0, uni = 0;
    for (var y = 0; y < 1200; y++) {
      for (var x = 0; x < 1800; x++) {
        final a = mask.data[y * 1800 + x] != 0;
        final b = ref.getPixel(x, y).r > 127;
        if (a && b) inter++;
        if (a || b) uni++;
      }
    }
    expect(inter / uni, greaterThan(0.99));
    expect(mask.score, 0.7);
  });

  test('decodeMask picks the mask with the best IoU', () {
    final low = Float32List(2 * 4 * 4)..fillRange(16, 32, 1.0);
    final m = decodeMask(
      lowResMasks: low,
      iouPredictions: const [0.1, 0.9],
      imageWidth: 8,
      imageHeight: 8,
      lowResSize: 4,
    );
    expect(m.area, 64);
  });

  group('SelectionMask', () {
    SelectionMask dot(int w, int h, int x, int y) =>
        SelectionMask.empty(w, h)..data[y * w + x] = 255;

    test('dilate grows a square', () {
      final m = dot(9, 9, 4, 4).dilate(2);
      expect(m.area, 25);
      expect(m.bounds, (2, 2, 7, 7));
    });

    test('largestRegion drops small islands', () {
      final m = SelectionMask.empty(10, 1);
      for (final x in [0, 3, 4, 5]) {
        m.data[x] = 255;
      }
      expect(m.largestRegion().area, 3);
      expect(m.largestRegion()[0], isFalse);
    });
  });

  test('cutout crops and makes the background transparent', () {
    final image = img.Image(width: 4, height: 4)
      ..clear(img.ColorRgb8(10, 20, 30));
    final mask = SelectionMask.empty(4, 4)
      ..data[5] = 255
      ..data[6] = 255;
    final out = cutout(image, mask);
    expect((out.width, out.height), (2, 1));
    expect(out.getPixel(0, 0).a, 255);
    expect(out.getPixel(0, 0).r, 10);
  });

  test('MI-GAN mask marks selected pixels as holes', () {
    final m = SelectionMask.empty(2, 1)..data[0] = 255;
    expect(maskToMiGan(m), [0, 255]);
  });

  test('CHW round trip keeps pixels', () {
    final image = img.Image(width: 3, height: 2);
    image.setPixelRgb(2, 1, 1, 2, 3);
    final back = chwUint8ToImage(imageToChwUint8(image), 3, 2);
    final p = back.getPixel(2, 1);
    expect([p.r, p.g, p.b], [1, 2, 3]);
  });
}
