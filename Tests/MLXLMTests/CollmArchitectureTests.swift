import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

/// Tiny random models of the architectures the registry gained for the large Hugging Face releases.
final class CollmArchitectureTests: XCTestCase {

    private let deepseek = """
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "moe_intermediate_size": 16,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
        "n_shared_experts": 1, "n_routed_experts": 4, "routed_scaling_factor": 2.8,
        "kv_lora_rank": 16, "q_lora_rank": 16, "qk_rope_head_dim": 8, "v_head_dim": 8,
        "qk_nope_head_dim": 8, "norm_topk_prob": true, "n_group": 1, "topk_group": 1,
        "num_experts_per_tok": 2, "moe_layer_freq": 1, "first_k_dense_replace": 1,
        "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 50000.0,
        "rope_scaling": null, "attention_bias": false
        """

    private func make(_ type: String, _ json: String) async throws -> LanguageModel {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(json.utf8), modelType: type)
        eval(model)
        return model
    }

    /// Runs a prompt and one decode step through the cache; returns the last logits' shape.
    private func run(_ model: LanguageModel) -> [Int] {
        let cache = try! model.newCache(parameters: nil)
        let prompt = MLXArray([1, 2, 3, 4, 5]).reshaped(1, 5)
        let first = model(prompt, cache: cache)
        eval(first)
        let next = model(MLXArray([6]).reshaped(1, 1), cache: cache)
        eval(next)
        XCTAssertEqual(first.shape, [1, 5, 64])
        return next.shape
    }

    func testSeedOSSLoadsAsLlamaWithOutputBias() async throws {
        let json = """
            {"model_type": "seed_oss", "hidden_size": 32, "num_hidden_layers": 2,
             "intermediate_size": 48, "num_attention_heads": 4, "num_key_value_heads": 2,
             "head_dim": 8, "rms_norm_eps": 1e-6, "vocab_size": 64, "attention_bias": true,
             "attention_out_bias": false, "mlp_bias": false, "rope_theta": 10000000.0,
             "rope_scaling": {"rope_type": "default"}, "tie_word_embeddings": false}
            """
        let model = try await make("seed_oss", json)
        XCTAssertEqual(run(model), [1, 1, 64])
        let keys = Set((model as! Module).parameters().flattened().map(\.0))
        XCTAssertTrue(keys.contains("model.layers.0.self_attn.q_proj.bias"))
        XCTAssertFalse(keys.contains("model.layers.0.self_attn.o_proj.bias"))
    }

    func testMiniMaxM2UsesTheMiniMaxModel() async throws {
        let json = """
            {"model_type": "minimax_m2", "hidden_size": 32, "intermediate_size": 16,
             "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 128,
             "num_experts_per_tok": 2, "num_local_experts": 4, "shared_intermediate_size": 0,
             "num_hidden_layers": 2, "rms_norm_eps": 1e-6, "rope_theta": 5000000, "rotary_dim": 4,
             "vocab_size": 64, "head_dim": 8, "use_qk_norm": true, "scoring_func": "sigmoid", "tie_word_embeddings": false}
            """
        let model = try await make("minimax_m2", json)
        XCTAssertTrue(model is MiniMaxModel)
        XCTAssertEqual(run(model), [1, 1, 64])
    }

    private let ernie = """
        {"model_type": "ernie4_5_moe", "hidden_size": 32, "intermediate_size": 48,
         "max_position_embeddings": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
         "num_hidden_layers": 3, "rms_norm_eps": 1e-5, "vocab_size": 64, "rope_theta": 500000,
         "use_bias": false, "tie_word_embeddings": true, "moe_num_experts": 4,
         "moe_layer_start_index": 1, "moe_intermediate_size": 16, "moe_k": 2,
         "moe_layer_interval": 1, "moe_num_shared_experts": 2}
        """

    func testErnie4_5MoERuns() async throws {
        let model = try await make("ernie4_5_moe", ernie)
        XCTAssertEqual(run(model), [1, 1, 64])
        let keys = Set((model as! Module).parameters().flattened().map(\.0))
        XCTAssertTrue(keys.contains("model.layers.0.mlp.gate_proj.weight"))
        XCTAssertTrue(keys.contains("model.layers.1.mlp.switch_mlp.up_proj.weight"))
        XCTAssertTrue(keys.contains("model.layers.1.mlp.shared_experts.down_proj.weight"))
        XCTAssertTrue(keys.contains("model.layers.1.mlp.e_score_correction_bias"))
    }

    func testErnie4_5MoESanitizeStacksExpertsAndDropsMTP() async throws {
        let model = try await make("ernie4_5_moe", ernie) as! Ernie45MoEModel
        var weights: [String: MLXArray] = [
            "model.layers.1.mlp.gate.weight": MLXArray.zeros([4, 32]),
            "model.layers.1.mlp.moe_statics.e_score_correction_bias": MLXArray.zeros([1, 4]),
            "model.mtp_block.0.weight": MLXArray.zeros([1]),
            "lm_head.weight": MLXArray.zeros([64, 32]),
        ]
        for e in 0 ..< 4 {
            for m in ["gate_proj", "up_proj", "down_proj"] {
                weights["model.layers.1.mlp.experts.\(e).\(m).weight"] = MLXArray.zeros([16, 32])
            }
        }
        let out = try model.sanitize(weights: weights)
        XCTAssertEqual(out["model.layers.1.mlp.switch_mlp.gate_proj.weight"]?.shape, [4, 16, 32])
        XCTAssertEqual(out["model.layers.1.mlp.e_score_correction_bias"]?.shape, [4])
        XCTAssertNil(out["model.layers.1.mlp.experts.0.gate_proj.weight"])
        XCTAssertNil(out["model.mtp_block.0.weight"])
        XCTAssertNil(out["lm_head.weight"])
    }

    func testKimiK2LoadsAsDeepseekV3() async throws {
        let json = "{\"model_type\": \"kimi_k2\", \(deepseek)}"
        let model = try await make("kimi_k2", json)
        XCTAssertTrue(model is DeepseekV3Model)
        XCTAssertEqual(run(model), [1, 1, 64])
    }

    func testKimiK25LoadsTextModelFromNestedConfig() async throws {
        let json = """
            {"model_type": "kimi_k25", "tie_word_embeddings": false,
             "text_config": {"model_type": "kimi_k2", \(deepseek)},
             "vision_config": {"hidden_size": 8}}
            """
        let model = try await make("kimi_k25", json)
        XCTAssertEqual(run(model), [1, 1, 64])
        let keys = Set((model as! Module).parameters().flattened().map(\.0))
        XCTAssertTrue(keys.contains("model.language_model.embed_tokens.weight"))
        XCTAssertTrue(keys.contains("lm_head.weight"))
    }

    func testKimiK25SanitizeMapsLlavaLayoutAndDropsVision() async throws {
        let json = """
            {"model_type": "kimi_k25", "text_config": {"model_type": "kimi_k2", \(deepseek)}}
            """
        let model = try await make("kimi_k25", json)
        let weights: [String: MLXArray] = [
            "language_model.model.embed_tokens.weight": MLXArray.zeros([1]),
            "language_model.lm_head.weight": MLXArray.zeros([1]),
            "model.language_model.norm.weight": MLXArray.zeros([1]),
            "vision_tower.encoder.weight": MLXArray.zeros([1]),
            "mm_projector.proj.weight": MLXArray.zeros([1]),
            "model.vision_tower.encoder.weight": MLXArray.zeros([1]),
            "language_model.model.layers.2.mlp.weight": MLXArray.zeros([1]),
        ]
        let out = try model.sanitize(weights: weights)
        XCTAssertEqual(
            Set(out.keys),
            ["model.language_model.embed_tokens.weight", "lm_head.weight",
             "model.language_model.norm.weight"])
    }
}
