// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

/// Llama 4 checks on a tiny random model. The key lists come from the Python mlx-lm reference
/// (`mlx_lm.models.llama4` and `llama4_text`) built with the same configuration.
final class Llama4Tests: XCTestCase {
    private let configJSON = """
        {
            "model_type": "llama4",
            "text_config": {
                "model_type": "llama4_text",
                "attention_bias": false,
                "attention_chunk_size": 8,
                "head_dim": 8,
                "hidden_size": 32,
                "interleave_moe_layer_step": 2,
                "intermediate_size": 16,
                "intermediate_size_mlp": 24,
                "max_position_embeddings": 64,
                "num_attention_heads": 4,
                "num_experts_per_tok": 1,
                "num_hidden_layers": 4,
                "num_key_value_heads": 2,
                "num_local_experts": 4,
                "rms_norm_eps": 1e-05,
                "rope_scaling": {
                    "factor": 8.0,
                    "high_freq_factor": 4.0,
                    "low_freq_factor": 1.0,
                    "original_max_position_embeddings": 16,
                    "rope_type": "llama3"
                },
                "rope_theta": 10000.0,
                "use_qk_norm": true,
                "vocab_size": 50,
                "attn_temperature_tuning": 4,
                "floor_scale": 4,
                "attn_scale": 0.5
            }
        }
        """

    private let textConfigJSON = """
        {
            "model_type": "llama4_text",
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 4,
            "vocab_size": 50,
            "intermediate_size": 16,
            "intermediate_size_mlp": 24,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-05,
            "rope_theta": 10000.0,
            "head_dim": 8,
            "tie_word_embeddings": false,
            "no_rope_layers": [
                1,
                1,
                1,
                0
            ],
            "use_qk_norm": true
        }
        """

    private let pythonKeys: [String] = [
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.feed_forward.down_proj.weight",
        "model.language_model.layers.0.feed_forward.gate_proj.weight",
        "model.language_model.layers.0.feed_forward.up_proj.weight",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.post_attention_layernorm.weight",
        "model.language_model.layers.0.self_attn.k_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",
        "model.language_model.layers.1.feed_forward.experts.down_proj.weight",
        "model.language_model.layers.1.feed_forward.experts.gate_proj.weight",
        "model.language_model.layers.1.feed_forward.experts.up_proj.weight",
        "model.language_model.layers.1.feed_forward.router.weight",
        "model.language_model.layers.1.feed_forward.shared_expert.down_proj.weight",
        "model.language_model.layers.1.feed_forward.shared_expert.gate_proj.weight",
        "model.language_model.layers.1.feed_forward.shared_expert.up_proj.weight",
        "model.language_model.layers.1.input_layernorm.weight",
        "model.language_model.layers.1.post_attention_layernorm.weight",
        "model.language_model.layers.1.self_attn.k_proj.weight",
        "model.language_model.layers.1.self_attn.o_proj.weight",
        "model.language_model.layers.1.self_attn.q_proj.weight",
        "model.language_model.layers.1.self_attn.v_proj.weight",
        "model.language_model.layers.2.feed_forward.down_proj.weight",
        "model.language_model.layers.2.feed_forward.gate_proj.weight",
        "model.language_model.layers.2.feed_forward.up_proj.weight",
        "model.language_model.layers.2.input_layernorm.weight",
        "model.language_model.layers.2.post_attention_layernorm.weight",
        "model.language_model.layers.2.self_attn.k_proj.weight",
        "model.language_model.layers.2.self_attn.o_proj.weight",
        "model.language_model.layers.2.self_attn.q_proj.weight",
        "model.language_model.layers.2.self_attn.v_proj.weight",
        "model.language_model.layers.3.feed_forward.experts.down_proj.weight",
        "model.language_model.layers.3.feed_forward.experts.gate_proj.weight",
        "model.language_model.layers.3.feed_forward.experts.up_proj.weight",
        "model.language_model.layers.3.feed_forward.router.weight",
        "model.language_model.layers.3.feed_forward.shared_expert.down_proj.weight",
        "model.language_model.layers.3.feed_forward.shared_expert.gate_proj.weight",
        "model.language_model.layers.3.feed_forward.shared_expert.up_proj.weight",
        "model.language_model.layers.3.input_layernorm.weight",
        "model.language_model.layers.3.post_attention_layernorm.weight",
        "model.language_model.layers.3.self_attn.k_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.v_proj.weight",
        "model.language_model.norm.weight",
    ]

    private let pythonTextKeys: [String] = [
        "model.embed_tokens.weight",
        "model.layers.0.feed_forward.down_proj.weight",
        "model.layers.0.feed_forward.gate_proj.weight",
        "model.layers.0.feed_forward.up_proj.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.1.feed_forward.down_proj.weight",
        "model.layers.1.feed_forward.gate_proj.weight",
        "model.layers.1.feed_forward.up_proj.weight",
        "model.layers.1.input_layernorm.weight",
        "model.layers.1.post_attention_layernorm.weight",
        "model.layers.1.self_attn.k_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.1.self_attn.v_proj.weight",
        "model.layers.2.feed_forward.down_proj.weight",
        "model.layers.2.feed_forward.gate_proj.weight",
        "model.layers.2.feed_forward.up_proj.weight",
        "model.layers.2.input_layernorm.weight",
        "model.layers.2.post_attention_layernorm.weight",
        "model.layers.2.self_attn.k_proj.weight",
        "model.layers.2.self_attn.o_proj.weight",
        "model.layers.2.self_attn.q_proj.weight",
        "model.layers.2.self_attn.v_proj.weight",
        "model.layers.3.feed_forward.down_proj.weight",
        "model.layers.3.feed_forward.gate_proj.weight",
        "model.layers.3.feed_forward.up_proj.weight",
        "model.layers.3.input_layernorm.weight",
        "model.layers.3.post_attention_layernorm.weight",
        "model.layers.3.self_attn.k_proj.weight",
        "model.layers.3.self_attn.o_proj.weight",
        "model.layers.3.self_attn.q_proj.weight",
        "model.layers.3.self_attn.v_proj.weight",
        "model.norm.weight",
        "output.weight",
    ]

    private func makeModel() throws -> Llama4Model {
        let config = try JSONDecoder().decode(Llama4Configuration.self, from: Data(configJSON.utf8))
        try config.validateModelConfiguration()
        return Llama4Model(config)
    }

    private func makeTextModel() throws -> Llama4TextModel {
        let config = try JSONDecoder().decode(
            Llama4TextOnlyConfiguration.self, from: Data(textConfigJSON.utf8))
        try config.validateModelConfiguration()
        return Llama4TextModel(config)
    }

    private func tokens(_ count: Int) -> MLXArray {
        MLXArray((0 ..< count).map { Int32((7 * $0 + 3) % 50) }).reshaped(1, count)
    }

    func testParameterKeysMatchPythonReference() throws {
        let keys = Set(try makeModel().parameters().flattened().map { $0.0 })
        XCTAssertEqual(keys, Set(pythonKeys))
        let textKeys = Set(try makeTextModel().parameters().flattened().map { $0.0 })
        XCTAssertEqual(textKeys, Set(pythonTextKeys))
    }

    func testRegistered() async throws {
        let creators = LLMTypeRegistry.shared
        for type in ["llama4", "llama4_text"] {
            let data = Data((type == "llama4" ? configJSON : textConfigJSON).utf8)
            _ = try await creators.createModel(configuration: data, modelType: type)
        }
    }

    func testCachedDecodeMatchesFullForwardPastChunkSize() throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 0)) { try makeModel() }
        eval(model)
        let inputs = tokens(24)
        let full = model(inputs, cache: nil)

        let cache = try model.newCache(parameters: nil)
        XCTAssertEqual(cache.count, 4)
        XCTAssertTrue(cache[0] is ChunkedKVCache)
        XCTAssertFalse(cache[3] is ChunkedKVCache)

        var steps = [model(inputs[0..., ..<12], cache: cache)[0..., -1]]
        for i in 12 ..< 24 {
            steps.append(model(inputs[0..., i ..< (i + 1)], cache: cache)[0..., -1])
        }
        let cached = MLX.stacked(steps, axis: 1)
        let expected = full[0..., 11...]
        XCTAssertEqual(cached.shape, expected.shape)
        assertClose(cached, expected, rtol: 1e-3, atol: 1e-4, reducedAtol: 2e-2)
        XCTAssertGreaterThan((cache[0] as! ChunkedKVCache).startPosition, 0)
        XCTAssertTrue(MLX.isFinite(cached).all().item(Bool.self))
    }

    func testSanitizeMapsLlavaLayoutAndSplitsFusedExperts() throws {
        let model = try makeModel()
        let sanitized = model.sanitize(weights: [
            "language_model.model.embed_tokens.weight": MLXArray.zeros([50, 32]),
            "language_model.lm_head.weight": MLXArray.zeros([50, 32]),
            "vision_model.patch_embedding.weight": MLXArray.zeros([2, 2]),
            "multi_modal_projector.linear_1.weight": MLXArray.zeros([2, 2]),
            "model.language_model.layers.1.feed_forward.experts.gate_up_proj":
                MLXArray.zeros([4, 32, 32]),
            "model.language_model.layers.1.feed_forward.experts.down_proj":
                MLXArray.zeros([4, 16, 32]),
        ])
        XCTAssertEqual(
            Set(sanitized.keys),
            [
                "model.language_model.embed_tokens.weight", "lm_head.weight",
                "model.language_model.layers.1.feed_forward.experts.gate_proj.weight",
                "model.language_model.layers.1.feed_forward.experts.up_proj.weight",
                "model.language_model.layers.1.feed_forward.experts.down_proj.weight",
            ])
        let prefix = "model.language_model.layers.1.feed_forward.experts"
        XCTAssertEqual(sanitized["\(prefix).gate_proj.weight"]!.shape, [4, 16, 32])
        XCTAssertEqual(sanitized["\(prefix).down_proj.weight"]!.shape, [4, 32, 16])
    }

    func testChunkedCacheTrimsToValidLength() throws {
        let cache = ChunkedKVCache(chunkSize: 4)
        let kv = MLXArray.ones([1, 1, 10, 2])
        _ = cache.update(keys: kv, values: kv)
        cache.maybeTrimFront()
        XCTAssertEqual(cache.startPosition, 6)
        let (keys, _) = cache.update(
            keys: kv[0..., 0..., ..<1, 0...], values: kv[0..., 0..., ..<1, 0...])
        XCTAssertEqual(keys.dim(2), 5)
        XCTAssertEqual(cache.offset, 11)
        let copy = cache.copy() as! ChunkedKVCache
        XCTAssertEqual(copy.offset, 11)
        XCTAssertEqual(copy.startPosition, 6)
        XCTAssertEqual(copy.state[0].dim(2), 5)
    }

    /// Needs `TEST_RUNNER_LLAMA4_PARITY_DIR`: a directory written by the Python reference with
    /// the same random weights (see the commit message).
    func testLogitsMatchPythonReference() throws {
        guard let dir = ProcessInfo.processInfo.environment["LLAMA4_PARITY_DIR"] else {
            throw XCTSkip("LLAMA4_PARITY_DIR is not set")
        }
        let root = URL(fileURLWithPath: dir)
        let expected = try loadArrays(url: root.appending(path: "expected.safetensors"))
        let model = try makeModel()
        let weights = model.sanitize(
            weights: try loadArrays(url: root.appending(path: "model.safetensors")))
        try model.update(
            parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)

        let inputs = expected["tokens"]!
        let cache = try model.newCache(parameters: nil)
        var steps = [model(inputs[0..., ..<12], cache: cache)[0..., -1]]
        for i in 12 ..< 24 {
            steps.append(model(inputs[0..., i ..< (i + 1)], cache: cache)[0..., -1])
        }
        let got = MLX.stacked(steps)
        let diff = MLX.abs(got - expected["steps"]!).max().item(Float.self)
        XCTAssertLessThan(diff, 1e-3, "max abs logit difference \(diff)")
        let full = MLX.abs(model(inputs, cache: nil) - expected["full"]!).max().item(Float.self)
        XCTAssertLessThan(full, 1e-3, "max abs full-forward logit difference \(full)")

        let text = try makeTextModel()
        let textWeights = text.sanitize(
            weights: try loadArrays(url: root.appending(path: "text_model.safetensors")))
        try text.update(parameters: ModuleParameters.unflattened(textWeights), verify: [.all])
        let textExpected = try loadArrays(url: root.appending(path: "text_expected.safetensors"))
        let textDiff = MLX.abs(text(textExpected["tokens"]!, cache: nil) - textExpected["full"]!)
            .max().item(Float.self)
        XCTAssertLessThan(textDiff, 1e-3, "llama4_text max abs logit difference \(textDiff)")
    }
}
