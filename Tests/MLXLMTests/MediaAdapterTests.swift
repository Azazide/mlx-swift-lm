import Foundation
import MLXMedia
import Testing

struct MediaAdapterTests {
    @Test func nativeAudioNeedsACompatibleProjection() throws {
        let native = Data(#"{"model_type":"gemma4_unified","audio_config":{}}"#.utf8)
        let text = Data(#"{"model_type":"gemma4_unified","audio_config":null}"#.utf8)
        let whisper = Data(#"{"n_vocab":51866,"n_audio_ctx":1500,"n_text_ctx":448}"#.utf8)
        #expect(try MediaCapabilities.inspect(configuration: whisper).task == .transcription)
        let speech = Data(#"{"model_type":"qwen3_asr"}"#.utf8)
        #expect(try MediaCapabilities.inspect(configuration: native).inputs.contains(.audio))
        #expect(try !MediaCapabilities.inspect(configuration: text).inputs.contains(.audio))
        #expect(try MediaCapabilities.inspect(configuration: speech).task == .transcription)
    }

    @Test func audioSpecialistsHaveDistinctTasks() throws {
        for (config, task, input, outputs) in [
            (
                #"{"model_type":"sortformer"}"#, MediaCapabilities.Task.diarization,
                MediaCapabilities.Modality.audio, Set<MediaCapabilities.Modality>([.text])
            ),
            (#"{"model_type":"lfm_audio"}"#, .voiceChat, .audio, [.text, .audio]),
            (#"{"model_version":"DeepFilterNet3"}"#, .denoising, .audio, [.audio]),
            (#"{"model_type":"stable_audio_3"}"#, .soundGeneration, .text, [.audio]),
        ] {
            let result = try MediaCapabilities.inspect(configuration: Data(config.utf8))
            #expect(result == MediaCapabilities(task: task, inputs: [input], outputs: outputs))
        }
    }

    @Test func samplingRespectsTemporalPairsAndBudget() throws {
        #expect(try LocalMedia.frameCount(seconds: 0.1) == 2)
        #expect(try LocalMedia.frameCount(seconds: 100, budget: 7) == 6)
        #expect(try LocalMedia.frameCount(seconds: 3600) == 12)
        #expect(throws: LocalMedia.MediaError.self) { try LocalMedia.frameCount(seconds: .nan) }
        #expect(MediaCapabilities.videoInput("qwen2_5_vl"))
        #expect(MediaCapabilities.videoArchitectures.contains("smolvlm"))
        #expect(!MediaCapabilities.frameArchitectures.contains("smolvlm"))
        #expect(MediaCapabilities.videoArchitectures.contains("gemma4_unified"))
        #expect(!MediaCapabilities.frameArchitectures.contains("gemma4_unified"))
        #expect(!MediaCapabilities.videoInput("unknown"))
    }

    @Test func leasesAndEviction() async throws {
        let manager = ModelManager<String, Int>(budget: 10)
        let value = try await manager.withModel("a", estimatedBytes: 8, load: { 1 }) { value in
            #expect(await !manager.unload("a"))
            return value
        }
        #expect(value == 1)
        let cached = try await manager.withModel("a", estimatedBytes: 8, load: { 2 }) { $0 }
        #expect(cached == 1)
        _ = try await manager.withModel("b", estimatedBytes: 9, load: { 3 }) { $0 }
        #expect(await manager.reservedBytes == 9)
        await manager.unloadUnusedModels()
        #expect(await manager.reservedBytes == 0)
    }
}

#if os(macOS)
extension MediaAdapterTests {
    @Test func visualArgumentsAreLiteral() throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let png = base.appendingPathExtension("png")
        let mp4 = base.appendingPathExtension("mp4")
        let text = "red sky; echo --output another.png"
        let image = try VisualGeneration(.image, prompt: text, output: png)
        #expect(image.arguments.contains(text))
        #expect(image.arguments.last == png.path)
        let movie = try VisualGeneration(.movie, prompt: text, output: mp4)
        #expect(movie.arguments[1] == text)
        #expect(movie.arguments.last == mp4.path)
        #expect(throws: VisualGeneration.Failure.self) {
            try VisualGeneration(.movie, prompt: "--help", output: mp4)
        }
        #expect(throws: VisualGeneration.Failure.self) {
            try VisualGeneration(.image, prompt: text, output: mp4)
        }
    }
}
#endif
