// Copyright © 2026 Apple Inc.

import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

private struct Gemma4UnifiedTestTokenizer: Tokenizer {
    var template: [Int]?
    let vocabularySize: Int = 64
    let bosToken: String? = nil
    let eosToken: String? = nil
    let eosTokenId: Int? = 1
    let unknownToken: String? = nil
    let unknownTokenId: Int? = 0

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        // Keep timestamps and spaces observable regardless of how encoding is chunked.
        (addSpecialTokens ? [1] : []) + text.utf8.map { Int($0) }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map(String.init).joined(separator: " ")
    }

    func convertTokenToId(_ token: String) -> Int? {
        Int(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        String(id)
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        if let template { return template }
        if let parts = messages.last?["content"] as? [[String: String]] {
            let markers: [Int] = parts.compactMap { part in
                switch part["type"] {
                case "audio": return 30
                case "video": return 29
                default: return nil
                }
            }
            return markers + [31, 2]
        }
        return [31, 2]
    }
}

struct Gemma4UnifiedTests {
    @Test(arguments: [4, 280])
    func nativeVideoFramesAndTimestamps(maxTokens: Int) async throws {
        let data = Data(
            """
            {
              "video_token_id": 29, "boi_token_id": 25, "eoi_token_id": 26,
              "audio_token_id": 30, "boa_token_id": 27, "eoa_token_index": 28,
              "patch_size": 2, "pooling_kernel_size": 2, "max_soft_tokens": \(maxTokens)
            }
            """.utf8)
        let config = try JSONDecoder().decode(Gemma4UnifiedProcessorConfiguration.self, from: data)
        let processor = Gemma4UnifiedProcessor(config, tokenizer: Gemma4UnifiedTestTokenizer())
        let image = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 32, height: 32))
        let clip = UserInput.Video.frames([
            .init(image: .ciImage(image), timeStamp: .zero),
            .init(image: .ciImage(image), timeStamp: CMTime(value: 639, timescale: 10)),
        ])
        let withSound = maxTokens == 280
        let audio: [UserInput.Audio] =
            withSound ? [.array(MLXArray.ones([641]).materialized())] : []
        let input = UserInput(chat: [.user("describe", videos: [clip], audios: audio)])
        let prepared = try await processor.prepare(input: input)
        let video = try #require(prepared.video)
        #expect(prepared.image == nil)
        #expect(video.pixels.shape == [2, min(70, maxTokens), 48])
        #expect(video.positionIds?.shape == [2, min(70, maxTokens), 2])
        if withSound {
            #expect(prepared.audio?.features.shape == [1, 2, 640])
        }

        // A square grid fits 8 × 8 valid tokens in a 70-slot frame. Padding has no marker.
        let valid = maxTokens == 280 ? 64 : 4
        let boundary = "\n\n".utf8.map { Int($0) }
        var expected = withSound ? [27, 30, 30, 28] + boundary : []
        for stamp in ["00:00 ", " 01:03 "] {
            expected.append(contentsOf: stamp.utf8.map { Int($0) })
            expected.append(25)
            expected.append(contentsOf: repeatElement(29, count: valid))
            expected.append(26)
        }
        expected += [31, 2]
        #expect(prepared.text.tokens.asArray(Int.self) == expected)

        if withSound {
            // A template may already separate the two placeholders.
            let separated = Gemma4UnifiedTestTokenizer(template: [30] + boundary + [29, 31, 2])
            let replay = Gemma4UnifiedProcessor(config, tokenizer: separated)
            let raw = UserInput(
                prompt: .messages([["role": "user", "content": "describe"]]),
                videos: [clip], audios: audio)
            let repeated = try await replay.prepare(input: raw)
            #expect(repeated.text.tokens.asArray(Int.self) == expected)
        }
    }

    @Test func multipleMoviesKeepTheirOwnSoundtracks() throws {
        let silent = UserInput.Video.frames([])
        let recording = UserInput.Audio.array(MLXArray.ones([640]).materialized())
        var first = silent
        var second = silent
        var a = recording
        var b = recording
        first.soundtrackID = UUID()
        second.soundtrackID = UUID()
        a.soundtrackID = first.soundtrackID
        b.soundtrackID = second.soundtrackID

        func markers(_ videos: [UserInput.Video], _ audios: [UserInput.Audio]) throws -> [String] {
            let message = Chat.Message.user("compare", videos: videos, audios: audios)
            let raw = Gemma4MessageGenerator(includesAudio: true).generate(message: message)
            let parts = try #require(raw["content"] as? [[String: String]])
            #expect(parts.last?["text"] == "compare")
            return parts.compactMap { $0["type"] }.filter { $0 != "text" }
        }

        #expect(try markers([silent, first], [a]) == ["video", "audio", "video"])
        #expect(try markers([first, second], [a, b]) == ["audio", "video", "audio", "video"])
        #expect(
            try markers([first, silent], [a, recording]) == ["audio", "video", "audio", "video"])
        #expect(try markers([first, second], [b, a]) == ["audio", "audio", "video", "video"])
        #expect(try markers([first], [a]) == ["audio", "video"])

        first.source = silent.source
        b.source = recording.source
        #expect(first.soundtrackID == nil)
        #expect(b.soundtrackID == nil)
    }

    @Test func rejectsEmptyVideo() async throws {
        let data = Data(#"{"video_token_id":29}"#.utf8)
        let config = try JSONDecoder().decode(Gemma4UnifiedProcessorConfiguration.self, from: data)
        let processor = Gemma4UnifiedProcessor(config, tokenizer: Gemma4UnifiedTestTokenizer())
        let input = UserInput(chat: [.user("describe", videos: [.frames([])])])
        await #expect(throws: VLMError.self) {
            _ = try await processor.prepare(input: input)
        }
    }

    @Test func rawAudioFramesAndMarkers() async throws {
        let data = Data(#"{"audio_token_id":30,"boa_token_id":27,"eoa_token_index":28}"#.utf8)
        let config = try JSONDecoder().decode(Gemma4UnifiedProcessorConfiguration.self, from: data)
        let processor = Gemma4UnifiedProcessor(config, tokenizer: Gemma4UnifiedTestTokenizer())
        let first = MLXArray.ones([641]).materialized()
        let second = MLXArray.zeros([1]).materialized()
        let input = UserInput(chat: [.user("sound", audios: [.array(first), .array(second)])])
        let prepared = try await processor.prepare(input: input)
        #expect(prepared.text.tokens.asArray(Int.self) == [27, 30, 30, 28, 27, 30, 28, 31, 2])
        let audio = try #require(prepared.audio)
        #expect(audio.features.shape == [1, 3, 640])
        #expect(audio.features.sum().item(Float.self) == 641)
    }

    /// The base model has no audio input, so its prompt must not hold a marker for a clip.
    @Test func baseProcessorLeavesAudioOutOfThePrompt() async throws {
        let config = try JSONDecoder().decode(
            Gemma4ProcessorConfiguration.self,
            from: Data(#"{"processor_class":"Gemma4Processor"}"#.utf8))
        let processor = Gemma4Processor(config, tokenizer: Gemma4UnifiedTestTokenizer())
        let clip = UserInput.Audio.array(MLXArray.ones([640]).materialized())
        let prepared = try await processor.prepare(
            input: UserInput(chat: [.user("sound", audios: [clip])]))
        #expect(prepared.text.tokens.asArray(Int.self) == [31, 2])
    }

    @Test func audioWithoutVideoKeepsLiteralVideoToken() async throws {
        let data = Data(
            #"{"audio_token_id":30,"boa_token_id":27,"eoa_token_index":28,"video_token_id":29}"#
                .utf8)
        let config = try JSONDecoder().decode(Gemma4UnifiedProcessorConfiguration.self, from: data)
        let tokenizer = Gemma4UnifiedTestTokenizer(template: [30, 29, 2])
        let processor = Gemma4UnifiedProcessor(config, tokenizer: tokenizer)
        let audio = UserInput.Audio.array(MLXArray.ones([640]).materialized())
        let input = UserInput(chat: [.user("<|video|>", audios: [audio])])
        let prepared = try await processor.prepare(input: input)
        #expect(prepared.text.tokens.asArray(Int.self) == [27, 30, 28, 29, 2])
    }

    private func decodeConfig(_ json: String) throws -> Gemma4UnifiedConfiguration {
        try JSONDecoder.json5().decode(Gemma4UnifiedConfiguration.self, from: Data(json.utf8))
    }

    private func tinyTextConfig() throws -> Gemma4UnifiedConfiguration {
        try decodeConfig(
            """
            {
              "model_type": "gemma4_unified",
              "vocab_size": 32,
              "image_token_id": 31,
              "audio_token_id": 30,
              "video_token_id": 29,
              "text_config": {
                "model_type": "gemma4_unified_text",
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "intermediate_size": 16,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": 1,
                "head_dim": 8,
                "global_head_dim": 8,
                "vocab_size": 32,
                "vocab_size_per_layer_input": 32,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "sliding_window": 8,
                "sliding_window_pattern": 1,
                "attention_k_eq_v": true,
                "use_double_wide_mlp": false,
                "layer_types": ["full_attention"],
                "tie_word_embeddings": true
              },
              "vision_config": null,
              "audio_config": null
            }
            """)
    }

    @Test("Gemma4 Unified config decodes unified defaults and eoa_token_index")
    func configDecoding() throws {
        let config = try decodeConfig(
            """
            {
              "model_type": "gemma4_unified",
              "eoa_token_index": 258883,
              "text_config": { "model_type": "gemma4_unified_text" },
              "vision_config": { "model_type": "gemma4_unified_vision" },
              "audio_config": { "model_type": "gemma4_unified_audio" }
            }
            """)

        #expect(config.modelType == "gemma4_unified")
        #expect(config.eoaTokenId == 258883)
        #expect(config.textConfiguration.modelType == "gemma4_unified_text")
        #expect(config.textConfiguration.hiddenSize == 3840)
        #expect(config.textConfiguration.numKVSharedLayers == 0)
        #expect(config.textConfiguration.hiddenSizePerLayerInput == 0)
        #expect(config.textConfiguration.attentionKEqV)
        #expect(config.textConfiguration.useBidirectionalAttention == "vision")
        #expect(config.visionConfiguration?.modelPatchSize == 48)
    }

    @Test("Gemma4 Unified text-only prepare chunks prefill")
    func textOnlyPrepareChunksPrefill() throws {
        let model = Gemma4Unified(try tinyTextConfig())
        let cache = try model.newCache(parameters: nil)
        let input = LMInput(tokens: MLXArray([0, 2, 3, 4, 5, 1]).expandedDimensions(axis: 0))

        let result = try model.prepare(
            input, cache: cache, state: nil, prefill: .init(stepSize: 2))

        guard case .logits(let output) = result else {
            Issue.record("Expected text-only Gemma4Unified.prepare to return logits")
            return
        }

        #expect(output.logits.shape == [1, 1, 32])
        #expect(cache.allSatisfy { $0.offset == 6 })
    }

    @Test("Gemma4 Unified text-only prefill is chunk-size invariant")
    func textOnlyPrefillChunkSizeInvariant() throws {
        // Pin the initializer weights. Task-local rather than MLXRandom.seed:
        // tests in this suite run concurrently and share the global RNG.
        let config = try tinyTextConfig()
        let model = withRandomState(MLXRandom.RandomState(seed: 42)) {
            Gemma4Unified(config)
        }
        // Run in f16, as real models do.
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.float16) : $0 }
        let input = LMInput(tokens: MLXArray([0, 2, 3, 4, 5, 1]).expandedDimensions(axis: 0))

        func prefill(windowSize: Int) throws -> (logits: MLXArray, cacheOffsets: [Int]) {
            let cache = try model.newCache(parameters: nil)
            let result = try model.prepare(
                input, cache: cache, state: nil, prefill: .init(stepSize: windowSize))
            guard case .logits(let output) = result else {
                Issue.record("Expected text-only Gemma4Unified.prepare to return logits")
                return (MLXArray.zeros([1, 32]), [])
            }
            return (output.logits[0..., -1, 0...], cache.map { $0.offset })
        }

        let full = try prefill(windowSize: 16)
        let chunked = try prefill(windowSize: 2)
        #expect(full.cacheOffsets == chunked.cacheOffsets)
        #expect(chunked.cacheOffsets.allSatisfy { $0 == 6 })

        let diff = abs(full.logits.asType(.float32) - chunked.logits.asType(.float32)).max()
        eval(diff)

        #expect(
            diff.item(Float.self) < 1e-4,
            "Chunked and single-pass prefill logits differ by \(diff.item(Float.self)).")
    }

    @Test("Gemma4 Unified processor emits model patches and position ids")
    func processorPatchifiesImages() async throws {
        let data = Data(
            """
            {
              "processor_class": "Gemma4UnifiedProcessor",
              "image_token_id": 31,
              "boi_token_id": 28,
              "eoi_token_id": 29,
              "image_processor": {
                "patch_size": 2,
                "pooling_kernel_size": 2,
                "model_patch_size": 4,
                "max_soft_tokens": 4,
                "size": { "height": 8, "width": 8 }
              }
            }
            """.utf8)
        let config = try JSONDecoder.json5().decode(
            Gemma4UnifiedProcessorConfiguration.self, from: data)
        let processor = Gemma4UnifiedProcessor(config, tokenizer: Gemma4UnifiedTestTokenizer())
        let image = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 8, height: 8))

        let input = try await processor.prepare(
            input: UserInput(prompt: "describe", images: [.ciImage(image)]))

        #expect(input.image?.pixels.shape == [1, 4, 48])
        #expect(input.image?.positionIds?.shape == [1, 4, 2])
        #expect(input.text.tokens.asArray(Int32.self) == [28, 31, 31, 31, 31, 29, 2])
    }

    @Test func imageMarkersMatchAttachments() async throws {
        let data = Data(
            #"{"image_token_id":31,"boi_token_id":28,"eoi_token_id":29,"max_soft_tokens":1}"#.utf8)
        let config = try JSONDecoder().decode(Gemma4UnifiedProcessorConfiguration.self, from: data)
        let image = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 48, height: 48))
        let input = UserInput(prompt: "describe", images: [.ciImage(image), .ciImage(image)])
        for markers in [[31, 2], [31, 31, 31, 2]] {
            let tokenizer = Gemma4UnifiedTestTokenizer(template: markers)
            let processor = Gemma4UnifiedProcessor(config, tokenizer: tokenizer)
            await #expect(throws: VLMError.self) {
                _ = try await processor.prepare(input: input)
            }
        }

        let tokenizer = Gemma4UnifiedTestTokenizer(template: [31, 31, 2])
        let processor = Gemma4UnifiedProcessor(config, tokenizer: tokenizer)
        let prepared = try await processor.prepare(input: input)
        #expect(prepared.text.tokens.asArray(Int.self) == [28, 31, 29, 28, 31, 29, 2])
        let text = try await processor.prepare(input: UserInput(prompt: "<|image|><|image|>"))
        #expect(text.text.tokens.asArray(Int.self) == [31, 31, 2])
    }

    @Test("Gemma4 Unified processor resizes images into max soft-token budget")
    func processorResizesImagesIntoSoftTokenBudget() throws {
        let data = Data(
            """
            {
              "processor_class": "Gemma4UnifiedProcessor",
              "image_token_id": 31,
              "boi_token_id": 28,
              "eoi_token_id": 29,
              "image_processor": {
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "model_patch_size": 48,
                "max_soft_tokens": 280,
                "do_resize": true,
                "do_rescale": true,
                "rescale_factor": 0.00392156862745098,
                "size": { "height": 224, "width": 224 }
              }
            }
            """.utf8)
        let config = try JSONDecoder.json5().decode(
            Gemma4UnifiedProcessorConfiguration.self, from: data)
        let processor = Gemma4UnifiedProcessor(config, tokenizer: Gemma4UnifiedTestTokenizer())

        let targetSize = try config.aspectRatioPreservingSize(
            for: CGSize(width: 2174, height: 1356))
        #expect(targetSize == CGSize(width: 1008, height: 624))
        #expect(config.fixedSize == CGSize(width: 768, height: 768))
        #expect(config.doResize)
        #expect(config.doRescale)
        #expect(abs(config.rescaleFactor - (1.0 / 255.0)) < 1e-12)

        let image = CIImage(color: .black).cropped(
            to: CGRect(x: 0, y: 0, width: 2174, height: 1356))
        let imageData = try processor.preprocess(images: [image], processing: nil)

        #expect(imageData.pixels.shape == [1, 280, 6912])
        #expect(imageData.positionIds.shape == [1, 280, 2])
        #expect(imageData.tokenCounts == [273])

        let frame = try #require(imageData.frames.first)
        #expect(frame.t == 1)
        #expect(frame.h == 624)
        #expect(frame.w == 1008)
    }

    @Test("Gemma4 Unified model accepts vision embeddings")
    func modelVisionForward() throws {
        let config = try decodeConfig(
            """
            {
              "model_type": "gemma4_unified",
              "vocab_size": 32,
              "image_token_id": 31,
              "audio_token_id": 30,
              "video_token_id": 29,
              "text_config": {
                "model_type": "gemma4_unified_text",
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "intermediate_size": 16,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": 1,
                "head_dim": 8,
                "global_head_dim": 8,
                "vocab_size": 32,
                "vocab_size_per_layer_input": 32,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "sliding_window": 8,
                "sliding_window_pattern": 1,
                "attention_k_eq_v": true,
                "use_double_wide_mlp": false,
                "layer_types": ["full_attention"],
                "tie_word_embeddings": true
              },
              "vision_config": {
                "model_type": "gemma4_unified_vision",
                "patch_size": 2,
                "pooling_kernel_size": 2,
                "model_patch_size": 4,
                "mm_embed_dim": 8,
                "mm_posemb_size": 4,
                "num_soft_tokens": 4,
                "output_proj_dims": 8
              },
              "audio_config": null
            }
            """)
        let model = Gemma4Unified(config)
        let inputIds = MLXArray([0, 31, 31, 31, 31, 1]).reshaped(1, 6)
        let pixelValues = MLXArray.zeros([1, 4, 48], dtype: .float32)
        let positionIds = MLXArray.zeros([1, 4, 2], dtype: .int32)
        let input = LMInput(
            text: .init(tokens: inputIds),
            image: .init(pixels: pixelValues, positionIds: positionIds)
        )

        let result = try model.prepare(
            input, cache: try model.newCache(parameters: nil), state: nil, prefill: .init())

        guard case .logits(let output) = result else {
            Issue.record("Expected Gemma4Unified.prepare to return logits")
            return
        }
        #expect(output.logits.shape == [1, 6, 32])
    }
}
