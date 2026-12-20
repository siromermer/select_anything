import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:material_ui/material_ui.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:select_anything/select_anything.dart';

void main() => runApp(const DemoApp());

class DemoApp extends StatelessWidget {
  const DemoApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Select Anything',
    theme: ThemeData(
      brightness: Brightness.dark,
      colorSchemeSeed: Colors.lightBlue,
      useMaterial3: true,
      scaffoldBackgroundColor: Colors.black,
      appBarTheme: const AppBarTheme(backgroundColor: Colors.black),
    ),
    home: const EditorPage(),
  );
}

class EditorPage extends StatefulWidget {
  const EditorPage({super.key});

  @override
  State<EditorPage> createState() => _EditorPageState();
}

class _EditorPageState extends State<EditorPage> {
  static const _maxSide = 2048;

  SelectAnything? _sa;
  SegmentationModel _model = SegmentationModel.edgeTam;
  img.Image? _photo;
  String _status = 'Preparing models…';
  bool _busy = true;

  ui.Image? _display;
  ui.Image? _overlay;
  SelectionMask? _mask;
  final List<SelectPoint> _points = [];
  Rect? _box;
  final List<String> _history = []; // 'point' or 'box', for undo
  _Mode _mode = _Mode.select;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final sa = await SelectAnything.load(
        models: SelectAnythingModels(segmentation: _model),
        onProgress: (spec, got, total) {
          final pct = total == null ? '' : ' %${(got * 100 / total).round()}';
          setState(() => _status = '${spec.fileName} indiriliyor$pct');
        },
      );
      setState(() {
        _sa = sa;
        _busy = false;
        _status = '${_model.label} ready. Pick a photo';
      });
      if (_photo != null) {
        setState(() => _busy = true);
        await _setPhoto(_photo!);
      }
    } catch (e) {
      setState(() {
        _busy = false;
        _status = 'Could not load model: $e';
      });
    }
  }

  Future<void> _switchModel(SegmentationModel m) async {
    if (m == _model) return;
    final old = _sa;
    setState(() {
      _model = m;
      _sa = null;
      _busy = true;
      _status = '${m.label} loading…';
      _points.clear();
      _box = null;
      _history.clear();
      _mask = null;
      _overlay = null;
    });
    await old?.close();
    await _load();
  }

  Future<void> _pick() async {
    final file = await ImagePicker().pickImage(source: ImageSource.gallery);
    if (file == null) return;
    setState(() {
      _busy = true;
      _status = 'Preparing photo…';
    });
    var photo = img.decodeImage(await file.readAsBytes())!;
    photo = img.bakeOrientation(photo);
    if (photo.width > _maxSide || photo.height > _maxSide) {
      photo = photo.width >= photo.height
          ? img.copyResize(photo, width: _maxSide)
          : img.copyResize(photo, height: _maxSide);
    }
    await _setPhoto(photo);
  }

  Future<void> _setPhoto(img.Image photo) async {
    _photo = photo;
    final sw = Stopwatch()..start();
    await _sa!.setImage(photo);
    final display = await _toUiImage(photo);
    setState(() {
      _display = display;
      _overlay = null;
      _mask = null;
      _points.clear();
      _box = null;
      _history.clear();
      _busy = false;
      _status =
          '${_model.label}: photo ready (${sw.elapsedMilliseconds} ms). Tap an object.';
    });
  }

  Future<void> _onTap(Offset p) async {
    if (_busy || _sa == null) return;
    _points.add(
      SelectPoint(
        p.dx,
        p.dy,
        _mode == _Mode.exclude ? PointLabel.negative : PointLabel.positive,
      ),
    );
    _history.add('point');
    await _runSelect();
  }

  Future<void> _onBox(Rect b) async {
    if (_busy || _sa == null) return;
    _history.remove('box');
    _box = b;
    _history.add('box');
    await _runSelect();
  }

  Future<void> _runSelect() async {
    setState(() => _busy = true);
    final sw = Stopwatch()..start();
    final b = _box;
    final mask = await _sa!.select(
      List.of(_points),
      box: b == null ? null : (b.left, b.top, b.right, b.bottom),
    );
    final overlay = mask.isEmpty ? null : await maskToOverlay(mask);
    setState(() {
      _mask = mask;
      _overlay = overlay;
      _busy = false;
      _status = 'Selected (${sw.elapsedMilliseconds} ms)';
    });
  }

  void _undo() {
    if (_history.isEmpty) return;
    if (_history.removeLast() == 'box') {
      _box = null;
    } else {
      _points.removeLast();
    }
    if (_history.isEmpty) {
      _clear();
    } else {
      _runSelect();
    }
  }

  void _clear() {
    setState(() {
      _points.clear();
      _box = null;
      _history.clear();
      _mask = null;
      _overlay = null;
      _status = 'Selection cleared';
    });
  }

  Future<void> _cutout() async {
    final out = _sa!.cutout(_mask!);
    await _showResult('Cut out', out);
  }

  Future<void> _erase() async {
    setState(() {
      _busy = true;
      _status = 'Erasing…';
    });
    try {
      final sw = Stopwatch()..start();
      final out = await _sa!.erase(_mask!);
      setState(() => _status = 'Erased (${sw.elapsedMilliseconds} ms)');
      if (!mounted) return;
      final keep = await _showResult('Erased', out, offerKeep: true);
      if (keep == true) {
        setState(() => _busy = true);
        await _setPhoto(out);
        return;
      }
    } catch (e) {
      setState(() => _status = 'Erase failed: $e');
    }
    setState(() => _busy = false);
  }

  Future<bool?> _showResult(
    String title,
    img.Image image, {
    bool offerKeep = false,
  }) {
    final png = Uint8List.fromList(img.encodePng(image));
    return showDialog<bool>(
      context: context,
      builder: (_) => AlertDialog(
        title: Text(title),
        content: Container(
          color: const Color(0xFF2A2A2A),
          child: Image.memory(png),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Close'),
          ),
          if (offerKeep)
            FilledButton(
              onPressed: () => Navigator.pop(context, true),
              child: const Text('Keep editing'),
            ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final hasMask = _mask != null && !_mask!.isEmpty;
    return Scaffold(
      appBar: AppBar(
        title: const Text(
          'select_anything',
          style: TextStyle(fontFamily: 'monospace', fontSize: 18),
        ),
        actions: [
          PopupMenuButton<SegmentationModel>(
            tooltip: 'Model',
            icon: const Icon(Icons.tune),
            enabled: !_busy,
            initialValue: _model,
            onSelected: _switchModel,
            itemBuilder: (_) => [
              for (final m in SegmentationModel.values)
                CheckedPopupMenuItem(
                  value: m,
                  checked: m == _model,
                  child: Text('${m.label}  (~${m.approxMegabytes} MB)'),
                ),
            ],
          ),
        ],
      ),
      body: Column(
        children: [
          if (_busy) const LinearProgressIndicator(),
          Padding(
            padding: const EdgeInsets.all(8),
            child: Text(
              _status,
              style: const TextStyle(color: Colors.white60, fontSize: 13),
            ),
          ),
          Expanded(
            child: _display == null
                ? Center(
                    child: FilledButton.icon(
                      onPressed: _sa == null || _busy ? null : _pick,
                      icon: const Icon(Icons.photo),
                      label: const Text('Pick a photo'),
                    ),
                  )
                : SelectableImage(
                    image: _display!,
                    overlay: _overlay,
                    points: _points,
                    box: _box,
                    drawBox: _mode == _Mode.box,
                    onTap: _onTap,
                    onBoxDrawn: _onBox,
                  ),
          ),
          if (_display != null)
            SafeArea(
              child: Padding(
                padding: const EdgeInsets.all(8),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    SegmentedButton<_Mode>(
                      segments: const [
                        ButtonSegment(
                          value: _Mode.select,
                          icon: Icon(Icons.touch_app),
                          label: Text('Select'),
                        ),
                        ButtonSegment(
                          value: _Mode.exclude,
                          icon: Icon(Icons.block),
                          label: Text('Exclude'),
                        ),
                        ButtonSegment(
                          value: _Mode.box,
                          icon: Icon(Icons.crop_free),
                          label: Text('Box'),
                        ),
                      ],
                      selected: {_mode},
                      onSelectionChanged: (s) =>
                          setState(() => _mode = s.first),
                    ),
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 6),
                      child: Text(
                        _mode.help,
                        textAlign: TextAlign.center,
                        style: Theme.of(context).textTheme.bodySmall,
                      ),
                    ),
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      alignment: WrapAlignment.center,
                      children: [
                        IconButton(
                          tooltip: 'Undo',
                          onPressed: _history.isEmpty || _busy ? null : _undo,
                          icon: const Icon(Icons.undo),
                        ),
                        IconButton(
                          tooltip: 'Clear',
                          onPressed: _history.isEmpty || _busy ? null : _clear,
                          icon: const Icon(Icons.clear_all),
                        ),
                        FilledButton.tonalIcon(
                          onPressed: hasMask && !_busy ? _cutout : null,
                          icon: const Icon(Icons.content_cut),
                          label: const Text('Cut out'),
                        ),
                        FilledButton.icon(
                          onPressed: hasMask && !_busy ? _erase : null,
                          icon: const Icon(Icons.auto_fix_high),
                          label: const Text('Erase'),
                        ),
                        IconButton(
                          tooltip: 'Another photo',
                          onPressed: _busy ? null : _pick,
                          icon: const Icon(Icons.photo_library),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }
}

enum _Mode {
  select('Tap an object. More taps grow the selection.'),
  exclude('Tap a part you don\'t want and it is removed.'),
  box('Drag to draw a box around the object.');

  const _Mode(this.help);
  final String help;
}

Future<ui.Image> _toUiImage(img.Image image) async {
  final rgba = image
      .convert(numChannels: 4)
      .getBytes(order: img.ChannelOrder.rgba);
  final buffer = await ui.ImmutableBuffer.fromUint8List(rgba);
  final desc = ui.ImageDescriptor.raw(
    buffer,
    width: image.width,
    height: image.height,
    pixelFormat: ui.PixelFormat.rgba8888,
  );
  final codec = await desc.instantiateCodec();
  return (await codec.getNextFrame()).image;
}
