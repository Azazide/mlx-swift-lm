import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

/// `deepseek_v32` and `glm_moe_dsa`: parameter names, cache layout and, when a fixture
/// directory is set, logits against mlx-lm.
///
/// The fixture comes from running both mlx-lm models with a tiny config and random weights:
/// `<name>.json` (config), `<name>.safetensors` (module layout), `<name>_raw.safetensors`
/// (checkpoint layout), and `<name>_logits.json`. Set `TEST_RUNNER_DSA_FIXTURE_DIR`.
final class DeepseekSparseAttentionTests: XCTestCase {
    private static let common = """
        "vocab_size": 50, "hidden_size": 64, "index_head_dim": 16, "index_n_heads": 4,
        "index_topk": 4, "intermediate_size": 64, "moe_intermediate_size": 32,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 4,
        "n_shared_experts": 1, "n_routed_experts": 8, "routed_scaling_factor": 2.5,
        "kv_lora_rank": 32, "q_lora_rank": 24, "qk_rope_head_dim": 8, "v_head_dim": 16,
        "qk_nope_head_dim": 16, "norm_topk_prob": true, "num_experts_per_tok": 2,
        "first_k_dense_replace": 1, "max_position_embeddings": 256, "rms_norm_eps": 1e-5,
        "attention_bias": false
        """

    private func deepseekConfig() throws -> DeepseekV32Configuration {
        let json = """
            { "model_type": "deepseek_v32", \(Self.common), "n_group": 2, "topk_group": 1,
              "rope_theta": 10000.0 }
            """
        return try JSONDecoder().decode(DeepseekV32Configuration.self, from: Data(json.utf8))
    }

    private func glmConfig() throws -> GlmMoeDsaConfiguration {
        let json = """
            { "model_type": "glm_moe_dsa", \(Self.common), "n_group": 1, "topk_group": 1,
              "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
              "index_topk_freq": 2, "index_skip_topk_offset": 1 }
            """
        return try JSONDecoder().decode(GlmMoeDsaConfiguration.self, from: Data(json.utf8))
    }

    /// The names mlx-lm creates for this config (layer 0 is dense, the others are MoE).
    private func expectedKeys(sharedLayers: Set<Int>) -> Set<String> {
        var keys: Set<String> = [
            "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight",
        ]
        for l in 0 ..< 4 {
            let p = "model.layers.\(l)"
            for name in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                keys.insert("\(p).\(name)")
            }
            for name in [
                "q_a_proj.weight", "q_a_layernorm.weight", "q_b_proj.weight",
                "kv_a_proj_with_mqa.weight", "kv_a_layernorm.weight", "embed_q.weight",
                "unembed_out.weight", "o_proj.weight",
            ] {
                keys.insert("\(p).self_attn.\(name)")
            }
            if !sharedLayers.contains(l) {
                for name in [
                    "wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias",
                    "weights_proj.weight",
                ] {
                    keys.insert("\(p).self_attn.indexer.\(name)")
                }
            }
            let projections = ["gate_proj", "up_proj", "down_proj"]
            if l == 0 {
                projections.forEach { keys.insert("\(p).mlp.\($0).weight") }
            } else {
                keys.insert("\(p).mlp.gate.weight")
                keys.insert("\(p).mlp.gate.e_score_correction_bias")
                projections.forEach {
                    keys.insert("\(p).mlp.switch_mlp.\($0).weight")
                    keys.insert("\(p).mlp.shared_experts.\($0).weight")
                }
            }
        }
        return keys
    }

    private func keys(of model: Module) -> Set<String> {
        Set(model.parameters().flattened().map(\.0))
    }

    func testDeepseekV32ParameterNames() throws {
        let model = DeepseekV32Model(try deepseekConfig())
        XCTAssertEqual(keys(of: model), expectedKeys(sharedLayers: []))
    }

    func testGlmMoeDsaParameterNames() throws {
        let config = try glmConfig()
        XCTAssertEqual(config.indexerTypes, ["full", "shared", "full", "shared"])
        let model = GlmMoeDsaModel(config)
        XCTAssertEqual(keys(of: model), expectedKeys(sharedLayers: [1, 3]))
    }

    func testCacheLayout() throws {
        let deepseek = try DeepseekV32Model(deepseekConfig()).newCache(parameters: nil)
        XCTAssertEqual(deepseek.count, 4)
        XCTAssertEqual(deepseek.compactMap { $0 as? CacheList }.count, 4)
        let model = GlmMoeDsaModel(try glmConfig())
        eval(model)
        let glm = try model.newCache(parameters: nil)
        XCTAssertEqual(glm.count, 4)
        eval(model(MLXArray([1, 2, 3, 4, 5, 6]).reshaped(1, 6), cache: glm))
        // Keys and values, then the indexer keys; shared layers have no indexer cache.
        XCTAssertEqual(glm[0].state.count, 3)
        XCTAssertEqual(glm[1].state.count, 2)
    }

    func testMoeLayersDecodeThroughCache() throws {
        let model = GlmMoeDsaModel(try glmConfig())
        eval(model)
        let cache = try model.newCache(parameters: nil)
        let prompt = model(MLXArray([1, 2, 3, 4, 5, 6, 7]).reshaped(1, 7), cache: cache)
        let next = model(MLXArray([8]).reshaped(1, 1), cache: cache)
        eval(prompt, next)
        XCTAssertEqual(prompt.shape, [1, 7, 50])
        XCTAssertEqual(next.shape, [1, 1, 50])
        XCTAssertEqual((cache[0] as! CacheList)[0].offset, 8)
    }

    // MARK: Parity with mlx-lm

    private func fixtureDirectory() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["DSA_FIXTURE_DIR"] else {
            throw XCTSkip("DSA_FIXTURE_DIR is not set")
        }
        return URL(fileURLWithPath: path)
    }

    private func loadLogits(_ name: String, _ dir: URL) throws -> (
        tokens: [Int32], full: MLXArray, cached: MLXArray
    ) {
        let data = try Data(contentsOf: dir.appendingPathComponent("\(name)_logits.json"))
        let json = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        func array(_ key: String) -> MLXArray {
            let nested = json[key] as! [[[Double]]]
            return MLXArray(
                nested.flatMap { $0.flatMap { $0.map(Float.init) } },
                [
                    nested.count, nested[0].count, nested[0][0].count,
                ])
        }
        return ((json["tokens"] as! [Int]).map(Int32.init), array("full"), array("cached"))
    }

    private func checkParity<M: LanguageModel & Module>(
        name: String, make: (Data) throws -> M,
        sanitize: ([String: MLXArray]) -> [String: MLXArray],
        raw: Bool
    ) throws {
        let dir = try fixtureDirectory()
        let model = try make(Data(contentsOf: dir.appendingPathComponent("\(name).json")))
        let file = raw ? "\(name)_raw.safetensors" : "\(name).safetensors"
        let weights = sanitize(try loadArrays(url: dir.appendingPathComponent(file)))
        XCTAssertEqual(Set(weights.keys), keys(of: model))
        try model.update(
            parameters: ModuleParameters.unflattened(weights),
            verify: [.noUnusedKeys, .shapeMismatch])
        eval(model)

        let (tokens, expectedFull, expectedCached) = try loadLogits(name, dir)
        let inputs = MLXArray(tokens).reshaped(1, tokens.count)
        let full = model(inputs, cache: nil)
        XCTAssertLessThan(abs(full - expectedFull).max().item(Float.self), 2e-4)

        let cache = try model.newCache(parameters: nil)
        var pieces = [model(inputs[0..., ..<8], cache: cache)]
        for i in 8 ..< tokens.count {
            pieces.append(model(inputs[0..., i ..< (i + 1)], cache: cache))
        }
        let cached = concatenated(pieces, axis: 1)
        XCTAssertLessThan(abs(cached - expectedCached).max().item(Float.self), 2e-4)
    }

    func testDeepseekV32MatchesMLXLM() throws {
        for raw in [false, true] {
            try checkParity(
                name: "deepseek_v32",
                make: {
                    let m = DeepseekV32Model(
                        try JSONDecoder().decode(DeepseekV32Configuration.self, from: $0))
                    return m
                },
                sanitize: { [self] in DeepseekV32Model(try! deepseekConfig()).sanitize(weights: $0)
                },
                raw: raw)
        }
    }

    func testGlmMoeDsaMatchesMLXLM() throws {
        for raw in [false, true] {
            try checkParity(
                name: "glm_moe_dsa",
                make: {
                    GlmMoeDsaModel(try JSONDecoder().decode(GlmMoeDsaConfiguration.self, from: $0))
                },
                sanitize: { [self] in GlmMoeDsaModel(try! glmConfig()).sanitize(weights: $0) },
                raw: raw)
        }
    }
}
