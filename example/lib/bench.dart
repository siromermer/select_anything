// On-device benchmark. Build with `flutter build apk -t lib/bench.dart`,
// put a test photo at <app support dir>/bench.jpg and launch.
// Results are printed with the "BENCH" prefix and shown on screen.
import 'dart:io';

import 'package:image/image.dart' as img;
import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';
import 'package:select_anything/select_anything.dart';

void main() => runApp(const MaterialApp(home: BenchPage()));

class BenchPage extends StatefulWidget {
  const BenchPage({super.key});
  @override
  State<BenchPage> createState() => _BenchPageState();
}

class _BenchPageState extends State<BenchPage> {
  final _lines = <String>[];

  void _log(String s) {
    debugPrint('BENCH $s');
    setState(() => _lines.add(s));
  }

  @override
  void initState() {
    super.initState();
    _run();
  }

  Future<void> _run() async {
    final dir = await getApplicationSupportDirectory();
    final photo = img.decodeImage(
      File('${dir.path}/bench.jpg').readAsBytesSync(),
    )!;
    _log('photo ${photo.width}x${photo.height}');
    // Taps as fractions of the image size.
    const taps = [(0.28, 0.31), (0.6, 0.54), (0.17, 0.75)];
    SelectAnything? lastSa;
    for (final m in SegmentationModel.values) {
      final load = Stopwatch()..start();
      final sa = await SelectAnything.load(
        models: SelectAnythingModels(segmentation: m),
      );
      final loadMs = load.elapsedMilliseconds;
      // Warm-up encode, then timed encodes.
      await sa.setImage(photo);
      final enc = <int>[];
      for (var i = 0; i < 2; i++) {
        final sw = Stopwatch()..start();
        await sa.setImage(photo);
        enc.add(sw.elapsedMilliseconds);
      }
      final dec = <int>[];
      final areas = <int>[];
      for (final (fx, fy) in taps) {
        final sw = Stopwatch()..start();
        final mask = await sa.select([
          SelectPoint(fx * photo.width, fy * photo.height),
        ]);
        dec.add(sw.elapsedMilliseconds);
        areas.add(mask.area);
      }
      _log(
        '${m.id} load=${loadMs}ms encode=${enc.join("/")}ms '
        'select=${dec.join("/")}ms area=${areas.join("/")}',
      );
      if (m == SegmentationModel.edgeTam) {
        lastSa = sa;
        final mask = await sa.select([
          SelectPoint(taps[0].$1 * photo.width, taps[0].$2 * photo.height),
        ]);
        for (var i = 0; i < 2; i++) {
          final sw = Stopwatch()..start();
          final out = await sa.erase(mask);
          _log(
            'erase${i == 0 ? "(cold)" : ""}=${sw.elapsedMilliseconds}ms '
            'mask=${mask.area}px',
          );
          if (i == 1) {
            File('${dir.path}/bench_erased.png')
                .writeAsBytesSync(img.encodePng(out));
          }
        }
      } else {
        await sa.close();
      }
    }
    await lastSa?.close();
    _log('DONE');
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('Benchmark')),
    body: ListView(
      children: [for (final l in _lines) ListTile(title: Text(l))],
    ),
  );
}
