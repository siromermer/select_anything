import 'dart:async';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import 'models.dart';

/// Progress of a model download, in bytes. [total] is null when unknown.
typedef DownloadProgress = void Function(
  ModelSpec spec,
  int received,
  int? total,
);

/// Downloads model files once and keeps them in the app support folder.
class ModelStore {
  ModelStore({Directory? root, http.Client? client})
    : _root = root, // ignore: prefer_initializing_formals
      _client = client ?? http.Client();

  Directory? _root;
  final http.Client _client;

  Future<Directory> _dir(ModelSpec spec) async {
    _root ??= Directory(
      '${(await getApplicationSupportDirectory()).path}/select_anything',
    );
    final dir = Directory('${_root!.path}/${spec.id}');
    if (!dir.existsSync()) dir.createSync(recursive: true);
    return dir;
  }

  /// Whether [spec] is already on disk.
  Future<bool> isCached(ModelSpec spec) async =>
      File('${(await _dir(spec)).path}/${spec.fileName}').existsSync();

  /// Returns the local path of [spec], downloading it first if needed.
  Future<String> ensure(ModelSpec spec, {DownloadProgress? onProgress}) async {
    final dir = await _dir(spec);
    final file = File('${dir.path}/${spec.fileName}');
    if (file.existsSync()) return file.path;

    final part = File('${file.path}.part');
    final response = await _client.send(
      http.Request('GET', Uri.parse(spec.url)),
    );
    if (response.statusCode != 200) {
      throw HttpException(
        'Model download failed (${response.statusCode}) for ${spec.url}',
      );
    }
    final total = response.contentLength ?? spec.approxBytes;
    final sink = part.openWrite();
    var received = 0;
    final digestSink = _DigestSink();
    final hasher = sha256.startChunkedConversion(digestSink);
    try {
      await for (final chunk in response.stream) {
        sink.add(chunk);
        hasher.add(chunk);
        received += chunk.length;
        onProgress?.call(spec, received, total);
      }
    } finally {
      await sink.close();
      hasher.close();
    }
    if (spec.sha256 != null &&
        digestSink.value.toString() != spec.sha256!.toLowerCase()) {
      part.deleteSync();
      throw StateError('Checksum mismatch for ${spec.fileName}');
    }
    part.renameSync(file.path);
    return file.path;
  }

  /// Deletes every cached model.
  Future<void> clear() async {
    _root ??= Directory(
      '${(await getApplicationSupportDirectory()).path}/select_anything',
    );
    if (_root!.existsSync()) _root!.deleteSync(recursive: true);
  }
}

class _DigestSink implements Sink<Digest> {
  late Digest value;
  @override
  void add(Digest data) => value = data;
  @override
  void close() {}
}
