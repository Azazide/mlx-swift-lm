//
//  Ernie4_5MoE.swift
//  mlx-swift-lm
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/ernie4_5_moe

/// An integer, or a list of them (the largest or smallest one counts).
private struct IntOrList: Decodable {
    let values: [Int]

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let single = try? container.decode(Int.self) {
            values = [single]
        } else {
            values = try container.decode([Int].self)
        }
    }
}

public struct Ernie45MoEConfiguration: Codable, Sendable {
    var hiddenSize: Int
    var intermediateSize: Int
    var maxPositionEmbeddings: Int
    var numAttentionHeads: Int
    var numKeyValueHeads: Int
    var numHiddenLayers: Int
    var rmsNormEps: Float
    var vocabularySize: Int
    var ropeTheta: Float
    var useBias: Bool
    var tieWordEmbeddings: Bool
    var headDim: Int?
    var moeNumExperts: Int
    var moeLayerStartIndex: Int
    var moeIntermediateSize: Int
    var moeK: Int
    var moeLayerInterval: Int
    var moeNumSharedExperts: Int
    var moeLayerEndIndex: Int?
    var moeGateAct: String

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case numHiddenLayers = "num_hidden_layers"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case ropeTheta = "rope_theta"
        case useBias = "use_bias"
        case tieWordEmbeddings = "tie_word_embeddings"
        case headDim = "head_dim"
        case moeNumExperts = "moe_num_experts"
        case moeLayerStartIndex = "moe_layer_start_index"
        case moeIntermediateSize = "moe_intermediate_size"
        case moeK = "moe_k"
        case moeLayerInterval = "moe_layer_interval"
        case moeNumSharedExperts = "moe_num_shared_experts"
        case moeLayerEndIndex = "moe_layer_end_index"
        case moeGateAct = "moe_gate_act"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        maxPositionEmbeddings = try c.decode(Int.self, forKey: .maxPositionEmbeddings)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        numKeyValueHeads = try c.decode(Int.self, forKey: .numKeyValueHeads)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        ropeTheta = try c.decode(Float.self, forKey: .ropeTheta)
        useBias = try c.decode(Bool.self, forKey: .useBias)
        tieWordEmbeddings = try c.decode(Bool.self, forKey: .tieWordEmbeddings)
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
        moeNumExperts = try c.decode(Int.self, forKey: .moeNumExperts)
        moeLayerStartIndex =
            try c.decodeIfPresent(IntOrList.self, forKey: .moeLayerStartIndex)?.values.min() ?? 0
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 0
        moeK = try c.decodeIfPresent(Int.self, forKey: .moeK) ?? 1
        moeLayerInterval = try c.decodeIfPresent(Int.self, forKey: .moeLayerInterval) ?? 1
        moeNumSharedExperts = try c.decodeIfPresent(Int.self, forKey: .moeNumSharedExperts) ?? 0
        moeLayerEndIndex = try c.decodeIfPresent(IntOrList.self, forKey: .moeLayerEndIndex)?
            .values.max()
        moeGateAct = try c.decodeIfPresent(String.self, forKey: .moeGateAct) ?? "softmax"
    }
}

class Ernie45MoEBlock: Module, UnaryLayer {
    let k: Int
    let sigmoidGate: Bool

    @ModuleInfo(key: "gate") var gate: Linear
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: Ernie45MLP?

    init(_ args: Ernie45MoEConfiguration) {
        k = args.moeK
        let expertDim =
            args.moeIntermediateSize != 0 ? args.moeIntermediateSize : args.intermediateSize
        switch args.moeGateAct {
        case "softmax": sigmoidGate = false
        case "sigmoid": sigmoidGate = true
        default: fatalError("\(args.moeGateAct) is not a supported moe_gate_act")
        }

        _gate.wrappedValue = Linear(args.hiddenSize, args.moeNumExperts, bias: false)
        _eScoreCorrectionBias.wrappedValue = MLXArray.zeros([args.moeNumExperts])
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize, hiddenDims: expertDim, numExperts: args.moeNumExperts,
            bias: args.useBias)
        if args.moeNumSharedExperts > 0 {
            _sharedExperts.wrappedValue = Ernie45MLP(
                dim: args.hiddenSize, hiddenDim: expertDim * args.moeNumSharedExperts,
                useBias: args.useBias)
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // The router runs in float32 so near-ties pick the reference's experts.
        let logits = gate(x.asType(.float32))
        let gates = sigmoidGate ? sigmoid(logits) : softmax(logits, axis: -1)
        // The bias only ranks the experts; the weights come from the unbiased gates.
        let inds = stopGradient(
            argPartition(-(gates + eScoreCorrectionBias), kth: k - 1, axis: -1)[.ellipsis, ..<k])
        var scores = takeAlong(gates, inds, axis: -1)
        scores = scores / maximum(scores.sum(axis: -1, keepDims: true), 1e-12)

        let y = switchMLP(x, inds)
        var out = weightedExpertSum(y, scores).asType(y.dtype)
        if let sharedExperts {
            out = out + sharedExperts(x)
        }
        return out
    }
}

class Ernie45MoEDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: Ernie45Attention
    let mlp: UnaryLayer & Module

    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm

    init(_ args: Ernie45MoEConfiguration, layerIndex: Int) {
        _attention.wrappedValue = Ernie45Attention(
            dim: args.hiddenSize, heads: args.numAttentionHeads, kvHeads: args.numKeyValueHeads,
            headDim: args.headDim, useBias: args.useBias, ropeTheta: args.ropeTheta,
            maxPositionEmbeddings: args.maxPositionEmbeddings)

        let endIndex = args.moeLayerEndIndex ?? (args.numHiddenLayers - 1)
        if (layerIndex + 1) % args.moeLayerInterval == 0, layerIndex >= args.moeLayerStartIndex,
            layerIndex <= endIndex
        {
            mlp = Ernie45MoEBlock(args)
        } else {
            mlp = Ernie45MLP(
                dim: args.hiddenSize, hiddenDim: args.intermediateSize, useBias: args.useBias)
        }
        _inputLayernorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postAttentionLayernorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let h = x + attention(inputLayernorm(x), mask: mask, cache: cache)
        return h + mlp(postAttentionLayernorm(h))
    }
}

public class Ernie45MoEModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [Ernie45MoEDecoderLayer]
    let norm: RMSNorm

    init(_ args: Ernie45MoEConfiguration) {
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = (0 ..< args.numHiddenLayers).map { Ernie45MoEDecoderLayer(args, layerIndex: $0) }
        norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        var h = embedTokens(inputs)
        let mask = createAttentionMask(h: h, cache: cache?.first)
        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
        }
        return norm(h)
    }
}

public class Ernie45MoEModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    public let model: Ernie45MoEModelInner
    let configuration: Ernie45MoEConfiguration
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: Ernie45MoEConfiguration) {
        configuration = args
        vocabularySize = args.vocabularySize
        kvHeads = Array(repeating: args.numKeyValueHeads, count: args.numHiddenLayers)
        model = Ernie45MoEModelInner(args)
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let out = model(inputs, cache: cache)
        if let lmHead { return lmHead(out) }
        return model.embedTokens.asLinear(out)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        // The multi-token-prediction head is not used.
        let dropped = ["mtp_block.", "mtp_linear_proj.", "mtp_hidden_norm.", "mtp_emb_norm."]
        var weights = weights.filter { key, _ in !dropped.contains { key.contains($0) } }
        weights = filterLMHeadWeights(
            from: weights, tiedWordEmbeddings: configuration.tieWordEmbeddings)

        for l in 0 ..< configuration.numHiddenLayers {
            let prefix = "model.layers.\(l)"
            // Only MoE layers have a gate, and a file may hold only some layers.
            if weights["\(prefix).mlp.gate.weight"] != nil {
                let old = "\(prefix).mlp.moe_statics.e_score_correction_bias"
                let new = "\(prefix).mlp.e_score_correction_bias"
                var bias =
                    weights.removeValue(forKey: old) ?? weights[new]
                    ?? MLXArray.zeros([configuration.moeNumExperts])
                // The checkpoint stores [1, E]; converted weights already have [E].
                if bias.ndim == 2 { bias = bias.squeezed(axis: 0) }
                weights[new] = bias
            }
            for m in ["gate_proj", "down_proj", "up_proj"] {
                for key in ["weight", "scales", "biases", "bias"] {
                    guard weights["\(prefix).mlp.experts.0.\(m).\(key)"] != nil else { continue }
                    let joined = (0 ..< configuration.moeNumExperts).map {
                        weights.removeValue(forKey: "\(prefix).mlp.experts.\($0).\(m).\(key)")!
                    }
                    weights["\(prefix).mlp.switch_mlp.\(m).\(key)"] = MLX.stacked(joined)
                }
            }
        }
        return weights
    }
}

extension Ernie45MoEModel: LoRAModel {
    public var loraLayers: [Module] { model.layers }
}
