// Copyright © 2025 Apple Inc.

// port of https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/glm_moe_dsa

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct GlmMoeDsaConfiguration: Codable, Sendable {
    var modelType: String
    var vocabSize: Int
    var hiddenSize: Int
    var indexHeadDim: Int
    var indexNHeads: Int
    var indexTopk: Int
    var intermediateSize: Int
    var moeIntermediateSize: Int
    var numHiddenLayers: Int
    var numAttentionHeads: Int
    var numKeyValueHeads: Int
    var nSharedExperts: Int?
    var nRoutedExperts: Int?
    var routedScalingFactor: Float
    var kvLoraRank: Int
    var qLoraRank: Int
    var qkRopeHeadDim: Int
    var vHeadDim: Int
    var qkNopeHeadDim: Int
    var topkMethod: String
    var scoringFunc: String
    var normTopkProb: Bool
    var nGroup: Int
    var topkGroup: Int
    var numExpertsPerTok: Int
    var moeLayerFreq: Int
    var firstKDenseReplace: Int
    var maxPositionEmbeddings: Int
    var rmsNormEps: Float
    var ropeParameters: [String: StringOrNumber]
    var attentionBias: Bool
    var indexerRopeInterleave: Bool
    var indexerTypes: [String]

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case indexHeadDim = "index_head_dim"
        case indexNHeads = "index_n_heads"
        case indexTopk = "index_topk"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case nSharedExperts = "n_shared_experts"
        case nRoutedExperts = "n_routed_experts"
        case routedScalingFactor = "routed_scaling_factor"
        case kvLoraRank = "kv_lora_rank"
        case qLoraRank = "q_lora_rank"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case vHeadDim = "v_head_dim"
        case qkNopeHeadDim = "qk_nope_head_dim"
        case topkMethod = "topk_method"
        case scoringFunc = "scoring_func"
        case normTopkProb = "norm_topk_prob"
        case nGroup = "n_group"
        case topkGroup = "topk_group"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeLayerFreq = "moe_layer_freq"
        case firstKDenseReplace = "first_k_dense_replace"
        case maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case ropeParameters = "rope_parameters"
        case attentionBias = "attention_bias"
        case indexerRopeInterleave = "indexer_rope_interleave"
        case indexerTypes = "indexer_types"
        case indexTopkPattern = "index_topk_pattern"
        case indexTopkFreq = "index_topk_freq"
        case indexSkipTopkOffset = "index_skip_topk_offset"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decode(String.self, forKey: .modelType)
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        indexHeadDim = try c.decode(Int.self, forKey: .indexHeadDim)
        indexNHeads = try c.decode(Int.self, forKey: .indexNHeads)
        indexTopk = try c.decode(Int.self, forKey: .indexTopk)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        numKeyValueHeads = try c.decode(Int.self, forKey: .numKeyValueHeads)
        nSharedExperts = try c.decodeIfPresent(Int.self, forKey: .nSharedExperts)
        nRoutedExperts = try c.decodeIfPresent(Int.self, forKey: .nRoutedExperts)
        routedScalingFactor = try c.decode(Float.self, forKey: .routedScalingFactor)
        kvLoraRank = try c.decode(Int.self, forKey: .kvLoraRank)
        qLoraRank = try c.decode(Int.self, forKey: .qLoraRank)
        qkRopeHeadDim = try c.decode(Int.self, forKey: .qkRopeHeadDim)
        vHeadDim = try c.decode(Int.self, forKey: .vHeadDim)
        qkNopeHeadDim = try c.decode(Int.self, forKey: .qkNopeHeadDim)
        topkMethod = try c.decodeIfPresent(String.self, forKey: .topkMethod) ?? "noaux_tc"
        scoringFunc = try c.decodeIfPresent(String.self, forKey: .scoringFunc) ?? "sigmoid"
        normTopkProb = try c.decode(Bool.self, forKey: .normTopkProb)
        nGroup = try c.decode(Int.self, forKey: .nGroup)
        topkGroup = try c.decode(Int.self, forKey: .topkGroup)
        numExpertsPerTok = try c.decode(Int.self, forKey: .numExpertsPerTok)
        moeLayerFreq = try c.decodeIfPresent(Int.self, forKey: .moeLayerFreq) ?? 1
        firstKDenseReplace = try c.decode(Int.self, forKey: .firstKDenseReplace)
        maxPositionEmbeddings = try c.decode(Int.self, forKey: .maxPositionEmbeddings)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        ropeParameters = try c.decode([String: StringOrNumber].self, forKey: .ropeParameters)
        attentionBias = try c.decode(Bool.self, forKey: .attentionBias)
        indexerRopeInterleave =
            try c.decodeIfPresent(Bool.self, forKey: .indexerRopeInterleave) ?? true
        guard ropeParameters["rope_theta"]?.asFloat() != nil else {
            throw DecodingError.dataCorruptedError(
                forKey: .ropeParameters, in: c, debugDescription: "rope_parameters needs rope_theta"
            )
        }

        if let types = try c.decodeIfPresent([String].self, forKey: .indexerTypes) {
            indexerTypes = types
        } else if let pattern = try? c.decodeIfPresent(String.self, forKey: .indexTopkPattern) {
            indexerTypes = try pattern.map {
                switch $0 {
                case "F": "full"
                case "S": "shared"
                default:
                    throw DecodingError.dataCorruptedError(
                        forKey: .indexTopkPattern, in: c,
                        debugDescription: "index_topk_pattern holds F and S")
                }
            }
        } else if let pattern = try? c.decodeIfPresent([String].self, forKey: .indexTopkPattern) {
            indexerTypes = pattern
        } else {
            let freq = max(try c.decodeIfPresent(Int.self, forKey: .indexTopkFreq) ?? 1, 1)
            let offset = try c.decodeIfPresent(Int.self, forKey: .indexSkipTopkOffset) ?? 2
            indexerTypes = (0 ..< numHiddenLayers).map {
                max($0 - offset + 1, 0) % freq == 0 ? "full" : "shared"
            }
        }
        guard indexerTypes.count >= numHiddenLayers else {
            throw DecodingError.dataCorruptedError(
                forKey: .indexerTypes, in: c,
                debugDescription: "indexer types cover fewer layers than num_hidden_layers")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(indexHeadDim, forKey: .indexHeadDim)
        try c.encode(indexNHeads, forKey: .indexNHeads)
        try c.encode(indexTopk, forKey: .indexTopk)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encodeIfPresent(nSharedExperts, forKey: .nSharedExperts)
        try c.encodeIfPresent(nRoutedExperts, forKey: .nRoutedExperts)
        try c.encode(routedScalingFactor, forKey: .routedScalingFactor)
        try c.encode(kvLoraRank, forKey: .kvLoraRank)
        try c.encode(qLoraRank, forKey: .qLoraRank)
        try c.encode(qkRopeHeadDim, forKey: .qkRopeHeadDim)
        try c.encode(vHeadDim, forKey: .vHeadDim)
        try c.encode(qkNopeHeadDim, forKey: .qkNopeHeadDim)
        try c.encode(topkMethod, forKey: .topkMethod)
        try c.encode(scoringFunc, forKey: .scoringFunc)
        try c.encode(normTopkProb, forKey: .normTopkProb)
        try c.encode(nGroup, forKey: .nGroup)
        try c.encode(topkGroup, forKey: .topkGroup)
        try c.encode(numExpertsPerTok, forKey: .numExpertsPerTok)
        try c.encode(moeLayerFreq, forKey: .moeLayerFreq)
        try c.encode(firstKDenseReplace, forKey: .firstKDenseReplace)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(ropeParameters, forKey: .ropeParameters)
        try c.encode(attentionBias, forKey: .attentionBias)
        try c.encode(indexerRopeInterleave, forKey: .indexerRopeInterleave)
        try c.encode(indexerTypes, forKey: .indexerTypes)
    }

    var arguments: DSAArguments {
        DSAArguments(
            vocabSize: vocabSize, hiddenSize: hiddenSize, indexHeadDim: indexHeadDim,
            indexNHeads: indexNHeads, indexTopk: indexTopk, intermediateSize: intermediateSize,
            moeIntermediateSize: moeIntermediateSize, numHiddenLayers: numHiddenLayers,
            numAttentionHeads: numAttentionHeads, numKeyValueHeads: numKeyValueHeads,
            nSharedExperts: nSharedExperts, nRoutedExperts: nRoutedExperts,
            routedScalingFactor: routedScalingFactor, kvLoraRank: kvLoraRank,
            qLoraRank: qLoraRank, qkRopeHeadDim: qkRopeHeadDim, vHeadDim: vHeadDim,
            qkNopeHeadDim: qkNopeHeadDim, topkMethod: topkMethod, normTopkProb: normTopkProb,
            nGroup: nGroup, topkGroup: topkGroup, numExpertsPerTok: numExpertsPerTok,
            moeLayerFreq: moeLayerFreq, firstKDenseReplace: firstKDenseReplace,
            maxPositionEmbeddings: maxPositionEmbeddings, rmsNormEps: rmsNormEps,
            ropeTheta: ropeParameters["rope_theta"]!.asFloat()!, ropeScaling: ropeParameters,
            attentionBias: attentionBias, indexerRopeInterleave: indexerRopeInterleave,
            indexerTypes: Array(indexerTypes.prefix(numHiddenLayers)))
    }
}

public class GlmMoeDsaModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    let args: DSAArguments
    public let model: DSAModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ config: GlmMoeDsaConfiguration) {
        args = config.arguments
        kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        model = DSAModelInner(args)
        _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        lmHead(model(inputs, cache: cache))
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        dsaNewCache(args)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        dsaSanitize(weights, args)
    }

    public var loraLayers: [Module] {
        model.layers
    }

    public var toolCallFormat: ToolCallFormat? { .glm4 }
}
