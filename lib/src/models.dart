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

/// Segmentation models from the SAM 2 family, exported with
/// `tool/export_onnx.py`. Smaller and lower resolution is faster; larger is
/// more accurate.
enum SegmentationModel {
  /// EdgeTAM (RepViT encoder). Fastest at full resolution. Default.
  edgeTam('edgetam', 'EdgeTAM', 1024, true, 36),

  /// EfficientTAM Tiny at 1024 px.
  efficientTamTi('efficienttam_ti', 'EfficientTAM Ti', 1024, false, 42),

  /// EfficientTAM Small at 1024 px. Most accurate, slowest.
  efficientTamS('efficienttam_s', 'EfficientTAM S', 1024, false, 106),

  /// EfficientTAM Tiny at 512 px. Fastest overall, coarser masks.
  efficientTamTi512(
    'efficienttam_ti_512x512',
    'EfficientTAM Ti 512',
    512,
    false,
    42,
  ),

  /// EfficientTAM Small at 512 px.
  efficientTamS512(
    'efficienttam_s_512x512',
    'EfficientTAM S 512',
    512,
    false,
    106,
  );

  const SegmentationModel(
    this.id,
    this.label,
    this.inputSize,
    this.highResFeatures,
    this.approxMegabytes,
  );

  /// File name prefix and cache folder.
  final String id;

  /// Human-readable name.
  final String label;

  /// Square encoder input size in pixels.
  final int inputSize;

  /// Whether the decoder takes the encoder's two high-res feature maps.
  final bool highResFeatures;

  /// Encoder + decoder download size, roughly.
  final int approxMegabytes;

  /// Side of the decoder's low-res mask output.
  int get lowResSize => inputSize ~/ 4;
}

/// The model set the package needs.
class SelectAnythingModels {
  const SelectAnythingModels({
    this.segmentation = SegmentationModel.edgeTam,
    this.baseUrl = defaultBaseUrl,
    this.inpainter = defaultInpainter,
  });

  /// Which segmentation model to use.
  final SegmentationModel segmentation;

  /// Folder URL that holds `<id>_encoder.onnx` and `<id>_decoder.onnx`.
  final String baseUrl;

  /// MI-GAN 512 Places2 ONNX pipeline (uint8 image + mask in, uint8 out).
  final ModelSpec inpainter;

  ModelSpec get encoder => _spec('encoder', 0.75);
  ModelSpec get decoder => _spec('decoder', 0.25);

  ModelSpec _spec(String part, double share) => ModelSpec(
    id: segmentation.id,
    url: '$baseUrl/${segmentation.id}_$part.onnx',
    fileName: '${segmentation.id}_$part.onnx',
    approxBytes: (segmentation.approxMegabytes * share * 1024 * 1024).round(),
  );

  /// Default hosted models.
  static const defaults = SelectAnythingModels();

  /// GitHub release that hosts the exported segmentation models.
  /// Placeholder until the repository and its first release exist.
  static const defaultBaseUrl =
      'https://github.com/OWNER/select_anything/releases/download/models-v1';

  /// The MI-GAN authors' pre-converted pipeline (MIT).
  static const defaultInpainter = ModelSpec(
    id: 'migan',
    url: 'https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx',
    fileName: 'migan_pipeline_v2.onnx',
    approxBytes: 28 * 1024 * 1024,
  );
}
