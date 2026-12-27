import Foundation
import MLX
@testable import MLXAudioIntegration
import Testing

struct WhisperNPZTests {
    // Python zipfile (stored), NPY v1 little-endian Float16. Conv [1, 3, 2] = 0...5,
    // embedding [2, 64] = eight repetitions of -8...7.
    private static let fixture = """
        UEsDBBQAAAAAAAAAIQAYULrfjAAAAIwAAAAYAAAAZW5jb2Rlci5jb252MS53ZWlnaHQubnB5k05VTVBZ
        AQB2AHsnZGVzY3InOiAnPGYyJywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsIDMs
        IDIpfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg
        IAoAAAA8AEAAQgBEAEVQSwMEFAAAAAAAAAAhAMeUo6CAAQAAgAEAACIAAABkZWNvZGVyLnRva2VuX2Vt
        YmVkZGluZy53ZWlnaHQubnB5k05VTVBZAQB2AHsnZGVzY3InOiAnPGYyJywgJ2ZvcnRyYW5fb3JkZXIn
        OiBGYWxzZSwgJ3NoYXBlJzogKDIsIDY0KX0gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg
        ICAgICAgICAgICAgICAgICAgICAgICAgIAoAyADHAMYAxQDEAMIAwAC8AAAAPABAAEIARABFAEYARwDI
        AMcAxgDFAMQAwgDAALwAAAA8AEAAQgBEAEUARgBHAMgAxwDGAMUAxADCAMAAvAAAADwAQABCAEQARQBG
        AEcAyADHAMYAxQDEAMIAwAC8AAAAPABAAEIARABFAEYARwDIAMcAxgDFAMQAwgDAALwAAAA8AEAAQgBE
        AEUARgBHAMgAxwDGAMUAxADCAMAAvAAAADwAQABCAEQARQBGAEcAyADHAMYAxQDEAMIAwAC8AAAAPABA
        AEIARABFAEYARwDIAMcAxgDFAMQAwgDAALwAAAA8AEAAQgBEAEUARgBHUEsBAhQDFAAAAAAAAAAhABhQ
        ut+MAAAAjAAAABgAAAAAAAAAAAAAAIABAAAAAGVuY29kZXIuY29udjEud2VpZ2h0Lm5weVBLAQIUAxQA
        AAAAAAAAIQDHlKOggAEAAIABAAAiAAAAAAAAAAAAAACAAcIAAABkZWNvZGVyLnRva2VuX2VtYmVkZGlu
        Zy53ZWlnaHQubnB5UEsFBgAAAAACAAIAlgAAAIICAAAAAA==
        """

    private func withArchive(_ body: (URL, URL) throws -> Void) throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let archive = directory.appendingPathComponent("weights.npz")
        let bytes = try #require(Data(base64Encoded: Self.fixture, options: .ignoreUnknownCharacters))
        try bytes.write(to: archive)
        try body(archive, directory.appendingPathComponent("weights.safetensors"))
    }

    private let plain = Data(#"{"model_type":"whisper"}"#.utf8)

    @Test func preservesMLXLayoutAndPrecision() throws {
        try withArchive { archive, output in
            try WhisperNPZ.convert(archive, config: plain, to: output)
            let weights = try MLX.loadArrays(url: output)
            let conv = try #require(weights["encoder.conv1.weight"])
            #expect(conv.shape == [1, 3, 2])
            #expect(conv.dtype == .float16)
            #expect(conv.asArray(Float.self) == [0, 1, 2, 3, 4, 5])
            let embedding = try #require(weights["decoder.token_embedding.weight"])
            #expect(embedding.shape == [2, 64])
            #expect(embedding.dtype == .float16)
            let expected = (0 ..< 128).map { Float($0 % 16 - 8) }
            #expect(embedding.asArray(Float.self) == expected)
            #expect(!weights.keys.contains("decoder.token_embedding.scales"))
        }
    }

    @Test func quantizesLegacyFloatingEmbeddingOnly() throws {
        let config = Data(#"{"model_type":"whisper","quantization":{"bits":4,"group_size":64}}"#.utf8)
        try withArchive { archive, output in
            try WhisperNPZ.convert(archive, config: config, to: output)
            let weights = try MLX.loadArrays(url: output)
            let embedding = try #require(weights["decoder.token_embedding.weight"])
            #expect(embedding.dtype == .uint32)
            #expect(embedding.shape == [2, 8])
            #expect(weights["decoder.token_embedding.scales"]?.shape == [2, 1])
            #expect(weights["decoder.token_embedding.biases"]?.shape == [2, 1])
            #expect(weights["encoder.conv1.weight"]?.dtype == .float16)
        }
    }

    @Test func rejectsTruncatedZIP() throws {
        try withArchive { archive, output in
            let data = try Data(contentsOf: archive)
            try data.prefix(16).write(to: archive)
            #expect(throws: (any Error).self) {
                try WhisperNPZ.convert(archive, config: plain, to: output)
            }
            #expect(!FileManager.default.fileExists(atPath: output.path))
        }
    }

    @Test func cancellationLeavesNoOutput() throws {
        try withArchive { archive, output in
            #expect(throws: CancellationError.self) {
                try WhisperNPZ.convert(archive, config: plain, to: output, stop: { true })
            }
            #expect(!FileManager.default.fileExists(atPath: output.path))
        }
    }
}
