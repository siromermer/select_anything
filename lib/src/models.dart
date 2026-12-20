/// Where a model file comes from and how to verify it.
class ModelSpec {
  const ModelSpec({
    required this.id,
    required this.url,
    required this.fileName,
    this.sha256,
    this.approxBytes,
  });

  /// Stable identifier, also used as the cache sub-folder.
  final String id;

  /// HTTPS URL the file is downloaded from on first use.
  final String url;

  /// File name inside the cache folder.
  final String fileName;

  /// Optional lowercase hex SHA-256. When set, downloads are verified.
  final String? sha256;

  /// Rough size, only used for progress display before headers arrive.
  final int? approxBytes;
}

/// The model set the package needs.
class SelectAnythingModels {
  const SelectAnythingModels({
    required this.encoder,
    required this.decoder,
    required this.inpainter,
  });

  /// EdgeTAM image encoder (1024x1024 input).
  final ModelSpec encoder;

  /// EdgeTAM prompt + mask decoder.
  final ModelSpec decoder;

  /// MI-GAN 512 Places2 ONNX pipeline (uint8 image + mask in, uint8 out).
  final ModelSpec inpainter;

  /// Default hosted models.
  ///
  /// EdgeTAM files are exported with `tool/export_edgetam.py` and attached to
  /// this repository's GitHub release. MI-GAN comes from the authors'
  /// pre-converted pipeline.
  static const defaults = SelectAnythingModels(
    encoder: ModelSpec(
      id: 'edgetam',
      url: '$_releaseBase/edgetam_encoder.onnx',
      fileName: 'edgetam_encoder.onnx',
      approxBytes: 40 * 1024 * 1024,
    ),
    decoder: ModelSpec(
      id: 'edgetam',
      url: '$_releaseBase/edgetam_decoder.onnx',
      fileName: 'edgetam_decoder.onnx',
      approxBytes: 17 * 1024 * 1024,
    ),
    inpainter: ModelSpec(
      id: 'migan',
      url:
          'https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx',
      fileName: 'migan_pipeline_v2.onnx',
      approxBytes: 30 * 1024 * 1024,
    ),
  );

  // Placeholder until the repository and its first release exist.
  static const _releaseBase =
      'https://github.com/OWNER/select_anything/releases/download/models-v1';
}
