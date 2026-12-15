import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

struct KimiLinearTests {
    static let configJSON = """
        {"model_type": "kimi_linear", "vocab_size": 64, "hidden_size": 64,
         "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 2,
         "intermediate_size": 96, "head_dim": 32, "rope_theta": 10000.0, "rms_norm_eps": 1e-5,
         "linear_attn_config": {"kda_layers": [1, 2, 3], "full_attn_layers": [4],
           "num_heads": 2, "head_dim": 32, "short_conv_kernel_size": 4},
         "model_max_length": 1024, "num_experts": 8, "moe_intermediate_size": 32,
         "kv_lora_rank": 32, "tie_word_embeddings": false, "qk_nope_head_dim": 16,
         "qk_rope_head_dim": 8, "v_head_dim": 16, "mla_use_nope": true,
         "num_experts_per_token": 2, "num_shared_experts": 1,
         "moe_router_activation_func": "sigmoid", "moe_renormalize": true,
         "routed_scaling_factor": 2.4, "first_k_dense_replace": 1, "moe_layer_freq": 1,
         "use_grouped_topk": true, "num_expert_group": 2, "topk_group": 1}
        """

    static var tokens: MLXArray { MLXArray([3, 17, 5, 9, 22, 41, 8, 30, 12, 7]).reshaped(1, 10) }

    static func makeModel() throws -> KimiLinearModel {
        let config = try JSONDecoder().decode(
            KimiLinearConfiguration.self, from: Data(configJSON.utf8))
        let model = KimiLinearModel(config)
        eval(model)
        return model
    }

    @Test("Kimi Linear prefill and decode agree with a full forward")
    func chunkedMatchesFull() throws {
        let model = try Self.makeModel()
        let full = model(Self.tokens, cache: nil)

        let cache = try model.newCache(parameters: nil)
        #expect(cache.count == 4)
        #expect(cache[0] is MambaCache && !(cache[3] is MambaCache))
        var parts = [model(Self.tokens[0..., ..<6], cache: cache)]
        for i in 6 ..< 10 {
            parts.append(model(Self.tokens[0..., i ..< (i + 1)], cache: cache))
        }
        let stepped = concatenated(parts, axis: 1)
        eval(full, stepped)
        #expect(full.shape == [1, 10, 64])
        // The GPU multiplies a float32 batch of rows with less precision than a single row, so the
        // chunks and the single steps differ by rounding alone (about 5e-3 on outputs near 2). A
        // wrong recurrence or cache moves the outputs by their own size.
        let diff = abs(full - stepped).max().item(Float.self)
        #expect(diff < 2e-2)
    }

    @Test("Kimi Linear matches the Python reference")
    func matchesPython() throws {
        let dir = URL(
            fileURLWithPath: "/private/tmp/claude-501/s/000744068765/scratchpad/kimilinear")
        let weightsURL = dir.appendingPathComponent("weights.safetensors")
        guard FileManager.default.fileExists(atPath: weightsURL.path) else { return }

        let model = try Self.makeModel()
        let reference = try JSONDecoder().decode(
            [String: [Int]].self, from: Data(contentsOf: dir.appendingPathComponent("keys.json")))
        let params = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        #expect(Set(params.keys) == Set(reference.keys))
        for (key, shape) in reference { #expect(params[key] == shape, "\(key)") }

        let weights = model.sanitize(weights: try loadArrays(url: weightsURL))
        try model.update(
            parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)

        let expected = try loadArrays(url: dir.appendingPathComponent("logits.safetensors"))[
            "full"]!
        let logits = model(Self.tokens, cache: nil)
        let diff = abs(logits - expected).max().item(Float.self)
        print("KimiLinear swift-vs-python max abs diff: \(diff)")
        #expect(diff < 1e-3)

        let cache = try model.newCache(parameters: nil)
        var parts = [model(Self.tokens[0..., ..<6], cache: cache)]
        for i in 6 ..< 10 {
            parts.append(model(Self.tokens[0..., i ..< (i + 1)], cache: cache))
        }
        let stepDiff = abs(concatenated(parts, axis: 1) - expected).max().item(Float.self)
        print("KimiLinear swift chunked-vs-python max abs diff: \(stepDiff)")
        #expect(stepDiff < 1e-3)
    }
}
