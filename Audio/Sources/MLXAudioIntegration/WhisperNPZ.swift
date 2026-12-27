import Foundation
import MLX
import MLXAudioCore

/// The Swift Whisper loader expects safetensors. Preserve mlx-whisper keys and
/// Conv1d layout so its native sanitizer handles both formats identically.
enum WhisperNPZ {
    private static let invalid = LocalSpeech.Failure.invalidModel
    private static let limit = 4 << 30

    /// Bound the total inflation before MLXAudioCore allocates the member buffers.
    /// NumPy may use ZIP64 local headers even when the central directory fits ZIP32.
    private static func checkBudget(_ data: Data) throws {
        let end = data.count - 22
        guard end >= 0 else { throw invalid }
        try data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            func u32(_ pos: Int) -> Int {
                Int(UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: pos, as: UInt32.self)))
            }
            func u16(_ pos: Int) -> Int {
                Int(UInt16(littleEndian: bytes.loadUnaligned(fromByteOffset: pos, as: UInt16.self)))
            }
            guard u32(end) == 0x06054b50, u16(end + 20) == 0,
                (1...4096).contains(u16(end + 10))
            else { throw invalid }
            var offset = u32(end + 16)
            guard offset + u32(end + 12) == end else { throw invalid }
            var total = 0
            for _ in 0..<u16(end + 10) {
                guard offset <= end - 46, u32(offset) == 0x02014b50 else { throw invalid }
                let size = u32(offset + 24)
                total += size
                guard size <= 512 << 20, total <= limit else { throw invalid }
                offset += 46 + u16(offset + 28) + u16(offset + 30) + u16(offset + 32)
            }
            guard offset == end else { throw invalid }
        }
    }

    static func convert(
        _ archive: URL, config: Data, to output: URL, stop: @Sendable () -> Bool = { false }
    ) throws {
        if stop() || Task.isCancelled { throw CancellationError() }
        guard archive.isFileURL, output.isFileURL, !FileManager.default.fileExists(atPath: output.path),
            let json = try JSONSerialization.jsonObject(with: config) as? [String: Any],
            let size = try archive.resourceValues(forKeys: [.fileSizeKey]).fileSize,
            (1...limit).contains(size)
        else { throw invalid }
        let data = try Data(contentsOf: archive, options: .mappedIfSafe)
        try checkBudget(data)
        var weights = try NumpyArchive.load(data: data)
        if stop() || Task.isCancelled { throw CancellationError() }
        weights.removeValue(forKey: "alignment_heads")
        guard let conv = weights["encoder.conv1.weight"], conv.ndim == 3, conv.dim(1) == 3,
            let embedding = weights["decoder.token_embedding.weight"], embedding.ndim == 2,
            weights.values.allSatisfy({ $0.size > 0 && [.float16, .float32, .uint32].contains($0.dtype) })
        else { throw invalid }

        // Some older 4-bit exports packed Linear layers only. MLXAudioSTT
        // also constructs a quantized embedding when quantization is set.
        if let value = json["quantization"], !(value is NSNull) {
            guard let q = value as? [String: Any], let bits = q["bits"] as? Int,
                [4, 8].contains(bits), let group = q["group_size"] as? Int,
                [32, 64, 128].contains(group), (q["mode"] as? String ?? "affine") == "affine"
            else { throw invalid }
            let stem = "decoder.token_embedding"
            if embedding.dtype != .uint32 {
                guard weights[stem + ".scales"] == nil, weights[stem + ".biases"] == nil,
                    embedding.dim(1).isMultiple(of: group)
                else { throw invalid }
                let (packed, scales, biases) = MLX.quantized(embedding, groupSize: group, bits: bits)
                weights[stem + ".weight"] = packed
                weights[stem + ".scales"] = scales
                weights[stem + ".biases"] = biases
            }
            for (key, tensor) in weights where tensor.dtype == .uint32 {
                let prefix = String(key.dropLast("weight".count))
                guard key.hasSuffix(".weight"), tensor.ndim == 2,
                    let scales = weights[prefix + "scales"], scales.ndim == 2,
                    scales.dim(0) == tensor.dim(0), scales.dim(1) * group == tensor.dim(1) * (32 / bits),
                    weights[prefix + "biases"]?.shape == scales.shape
                else { throw invalid }
            }
        } else if weights.values.contains(where: { $0.dtype == .uint32 }) {
            throw invalid
        }
        if stop() || Task.isCancelled { throw CancellationError() }
        try MLX.save(arrays: weights, url: output)
    }
}
