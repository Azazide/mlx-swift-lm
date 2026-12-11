// Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/llama4_text/

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Llama4TextOnlyConfiguration: Codable, Sendable {
    var modelType: String = "llama4_text"
    var hiddenSize: Int
    var attentionHeads: Int
    var hiddenLayers: Int
    var vocabularySize: Int
    var intermediateSize: Int
    var intermediateSizeMlp: Int
    var kvHeads: Int
    var rmsNormEps: Float
    var ropeTheta: Float
    var headDim: Int
    var tieWordEmbeddings: Bool
    var noRopeLayers: [Int]
    var useQkNorm: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case attentionHeads = "num_attention_heads"
        case hiddenLayers = "num_hidden_layers"
        case vocabularySize = "vocab_size"
        case intermediateSize = "intermediate_size"
        case intermediateSizeMlp = "intermediate_size_mlp"
        case kvHeads = "num_key_value_heads"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case headDim = "head_dim"
        case tieWordEmbeddings = "tie_word_embeddings"
        case noRopeLayers = "no_rope_layers"
        case useQkNorm = "use_qk_norm"
    }
}

extension Llama4TextOnlyConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        guard noRopeLayers.count >= hiddenLayers else {
            throw ModelFactoryError.invalidConfiguration(
                "no_rope_layers has \(noRopeLayers.count) entries for \(hiddenLayers) layers")
        }
    }
}

class Llama4TextAttention: Module {
    let args: Llama4TextOnlyConfiguration
    let useRope: Bool
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    let rope: RoPE?

    init(_ args: Llama4TextOnlyConfiguration, useRope: Bool) {
        self.args = args
        self.useRope = useRope
        self.scale = pow(Float(args.headDim), -0.5)

        let dim = args.hiddenSize
        self._wq.wrappedValue = Linear(dim, args.attentionHeads * args.headDim, bias: false)
        self._wk.wrappedValue = Linear(dim, args.kvHeads * args.headDim, bias: false)
        self._wv.wrappedValue = Linear(dim, args.kvHeads * args.headDim, bias: false)
        self._wo.wrappedValue = Linear(args.attentionHeads * args.headDim, dim, bias: false)
        self.rope =
            useRope ? RoPE(dimensions: args.headDim, traditional: true, base: args.ropeTheta) : nil
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = wq(x).reshaped(B, L, args.attentionHeads, -1)
        var keys = wk(x).reshaped(B, L, args.kvHeads, -1)
        if args.useQkNorm {
            queries = MLXFast.rmsNorm(queries, weight: MLXArray.mlxNone, eps: args.rmsNormEps)
            keys = MLXFast.rmsNorm(keys, weight: MLXArray.mlxNone, eps: args.rmsNormEps)
        }
        queries = queries.transposed(0, 2, 1, 3)
        keys = keys.transposed(0, 2, 1, 3)
        let values = wv(x).reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)

        if let rope {
            let offset = cache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)
        }

        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)
        return wo(output)
    }
}

class Llama4TextTransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: Llama4TextAttention
    @ModuleInfo(key: "feed_forward") var feedForward: Llama4MLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ args: Llama4TextOnlyConfiguration, useRope: Bool) {
        self._attention.wrappedValue = Llama4TextAttention(args, useRope: useRope)
        self._feedForward.wrappedValue = Llama4MLP(
            dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSizeMlp)
        self._inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let h = x + attention(inputLayerNorm(x), mask: mask, cache: cache)
        return h + feedForward(postAttentionLayerNorm(h))
    }
}

class Llama4TextBackbone: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [Llama4TextTransformerBlock]
    let norm: RMSNorm

    init(_ args: Llama4TextOnlyConfiguration) {
        precondition(args.vocabularySize > 0)
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        self.layers = (0 ..< args.hiddenLayers).map {
            Llama4TextTransformerBlock(args, useRope: args.noRopeLayers[$0] != 0)
        }
        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(inputs)
        let mask = createAttentionMask(h: h, cache: cache?.first)
        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
        }
        return norm(h)
    }
}

/// Text-only Llama 4 (`llama4_text`): dense MLP layers, full attention.
public class Llama4TextModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    let args: Llama4TextOnlyConfiguration
    let model: Llama4TextBackbone

    // Key `output` follows the Python reference.
    @ModuleInfo(key: "output") var output: Linear?

    public init(_ args: Llama4TextOnlyConfiguration) {
        self.args = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.model = Llama4TextBackbone(args)
        if !args.tieWordEmbeddings {
            self._output.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let h = model(inputs, cache: cache)
        if let output {
            return output(h)
        }
        return model.embedTokens.asLinear(h)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights.filter { !$0.key.contains("self_attn.rotary_emb.inv_freq") }
    }

    public var loraLayers: [Module] {
        model.layers
    }
}
