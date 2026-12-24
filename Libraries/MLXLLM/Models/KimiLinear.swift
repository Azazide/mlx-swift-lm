//
//  KimiLinear.swift
//  mlx-swift-lm
//
//  Port of https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/kimi_linear
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct KimiLinearConfiguration: Codable, Sendable {
    struct LinearAttnConfig: Codable, Sendable {
        var numHeads: Int
        var headDim: Int
        var shortConvKernelSize: Int
        var kdaLayers: [Int]
        var fullAttnLayers: [Int]

        enum CodingKeys: String, CodingKey {
            case numHeads = "num_heads"
            case headDim = "head_dim"
            case shortConvKernelSize = "short_conv_kernel_size"
            case kdaLayers = "kda_layers"
            case fullAttnLayers = "full_attn_layers"
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            numHeads = try c.decode(Int.self, forKey: .numHeads)
            headDim = try c.decode(Int.self, forKey: .headDim)
            shortConvKernelSize =
                try c.decodeIfPresent(Int.self, forKey: .shortConvKernelSize) ?? 4
            kdaLayers = try c.decode([Int].self, forKey: .kdaLayers)
            fullAttnLayers = try c.decodeIfPresent([Int].self, forKey: .fullAttnLayers) ?? []
        }
    }

    var modelType: String
    var vocabularySize: Int
    var hiddenSize: Int
    var hiddenLayers: Int
    var attentionHeads: Int
    var kvHeads: Int
    var intermediateSize: Int
    var headDim: Int
    var rmsNormEps: Float
    var linearAttnConfig: LinearAttnConfig
    var numExperts: Int
    var moeIntermediateSize: Int
    var kvLoraRank: Int
    var tieWordEmbeddings: Bool
    var qkNopeHeadDim: Int?
    var qkRopeHeadDim: Int?
    var vHeadDim: Int?
    var numExpertsPerToken: Int
    var numSharedExperts: Int
    var moeRouterActivationFunc: String
    var moeRenormalize: Bool
    var routedScalingFactor: Float
    var firstKDenseReplace: Int
    var moeLayerFreq: Int
    var numExpertGroup: Int
    var topkGroup: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case intermediateSize = "intermediate_size"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case linearAttnConfig = "linear_attn_config"
        case numExperts = "num_experts"
        case moeIntermediateSize = "moe_intermediate_size"
        case kvLoraRank = "kv_lora_rank"
        case tieWordEmbeddings = "tie_word_embeddings"
        case qkNopeHeadDim = "qk_nope_head_dim"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case vHeadDim = "v_head_dim"
        case numExpertsPerToken = "num_experts_per_token"
        case numSharedExperts = "num_shared_experts"
        case moeRouterActivationFunc = "moe_router_activation_func"
        case moeRenormalize = "moe_renormalize"
        case routedScalingFactor = "routed_scaling_factor"
        case firstKDenseReplace = "first_k_dense_replace"
        case moeLayerFreq = "moe_layer_freq"
        case numExpertGroup = "num_expert_group"
        case topkGroup = "topk_group"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "kimi_linear"
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? attentionHeads
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        headDim = try c.decode(Int.self, forKey: .headDim)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        linearAttnConfig = try c.decode(LinearAttnConfig.self, forKey: .linearAttnConfig)
        numExperts = try c.decode(Int.self, forKey: .numExperts)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        kvLoraRank = try c.decode(Int.self, forKey: .kvLoraRank)
        tieWordEmbeddings =
            try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        qkNopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkNopeHeadDim)
        qkRopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkRopeHeadDim)
        vHeadDim = try c.decodeIfPresent(Int.self, forKey: .vHeadDim)
        numExpertsPerToken =
            try c.decodeIfPresent(Int.self, forKey: .numExpertsPerToken) ?? 1
        numSharedExperts = try c.decodeIfPresent(Int.self, forKey: .numSharedExperts) ?? 0
        moeRouterActivationFunc =
            try c.decodeIfPresent(String.self, forKey: .moeRouterActivationFunc) ?? "sigmoid"
        moeRenormalize = try c.decodeIfPresent(Bool.self, forKey: .moeRenormalize) ?? true
        routedScalingFactor =
            try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 1.0
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 0
        moeLayerFreq = try c.decodeIfPresent(Int.self, forKey: .moeLayerFreq) ?? 1
        numExpertGroup = try c.decodeIfPresent(Int.self, forKey: .numExpertGroup) ?? 1
        topkGroup = try c.decodeIfPresent(Int.self, forKey: .topkGroup) ?? 1
    }

    var nopeDim: Int { qkNopeHeadDim ?? headDim }
    var ropeDim: Int { qkRopeHeadDim ?? 0 }
    var valueDim: Int { vHeadDim ?? headDim }
}

// MARK: - Layers

final class KimiMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(swiGLU(gateProj(x), upProj(x)))
    }
}

/// Depthwise causal conv with a carried `kernel - 1` input state.
final class KimiShortConv1d: Module {
    let kernelSize: Int

    @ModuleInfo(key: "conv") var conv: Conv1d

    init(channels: Int, kernelSize: Int) {
        self.kernelSize = kernelSize
        _conv.wrappedValue = Conv1d(
            inputChannels: channels, outputChannels: channels, kernelSize: kernelSize,
            padding: 0, groups: channels, bias: false)
    }

    func callAsFunction(
        _ x: MLXArray, state: MLXArray, mask: MLXArray?, lengths: MLXArray?
    ) -> (MLXArray, MLXArray) {
        var x = x
        if let mask {
            x = MLX.where(expandedDimensions(mask, axis: -1), x, MLXArray.zeros(like: x))
        }
        let convInput = concatenated([state, x], axis: 1)
        let out = silu(conv(convInput))
        let nKeep = kernelSize - 1
        let newState: MLXArray
        if let lengths {
            let ends = clip(lengths, min: 0, max: x.dim(1))
            let positions = (ends[0..., .newAxis] + MLXArray(0 ..< nKeep))[.ellipsis, .newAxis]
            newState = takeAlong(convInput, positions, axis: 1)
        } else {
            newState = contiguous(convInput[0..., (-nKeep)..., 0...])
        }
        return (out, newState)
    }
}

final class KimiDeltaAttention: Module {
    let numHeads: Int
    let headDim: Int
    let convKernel: Int
    let projectionDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear

    @ModuleInfo(key: "q_conv") var qConv: KimiShortConv1d
    @ModuleInfo(key: "k_conv") var kConv: KimiShortConv1d
    @ModuleInfo(key: "v_conv") var vConv: KimiShortConv1d

    @ModuleInfo(key: "f_a_proj") var fAProj: Linear
    @ModuleInfo(key: "f_b_proj") var fBProj: Linear
    @ModuleInfo(key: "b_proj") var bProj: Linear

    @ModuleInfo(key: "g_a_proj") var gAProj: Linear
    @ModuleInfo(key: "g_b_proj") var gBProj: Linear

    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray

    @ModuleInfo(key: "o_norm") var oNorm: RMSNorm
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ args: KimiLinearConfiguration) {
        let cfg = args.linearAttnConfig
        numHeads = cfg.numHeads
        headDim = cfg.headDim
        convKernel = cfg.shortConvKernelSize
        projectionDim = numHeads * headDim
        scale = pow(Float(headDim), -0.5)
        let hidden = args.hiddenSize

        _qProj.wrappedValue = Linear(hidden, projectionDim, bias: false)
        _kProj.wrappedValue = Linear(hidden, projectionDim, bias: false)
        _vProj.wrappedValue = Linear(hidden, projectionDim, bias: false)

        _qConv.wrappedValue = KimiShortConv1d(channels: projectionDim, kernelSize: convKernel)
        _kConv.wrappedValue = KimiShortConv1d(channels: projectionDim, kernelSize: convKernel)
        _vConv.wrappedValue = KimiShortConv1d(channels: projectionDim, kernelSize: convKernel)

        _fAProj.wrappedValue = Linear(hidden, headDim, bias: false)
        _fBProj.wrappedValue = Linear(headDim, projectionDim, bias: false)
        _bProj.wrappedValue = Linear(hidden, numHeads, bias: false)

        _gAProj.wrappedValue = Linear(hidden, headDim, bias: false)
        _gBProj.wrappedValue = Linear(headDim, projectionDim, bias: false)

        _aLog.wrappedValue = expandedDimensions(
            log(MLXRandom.uniform(low: 1.0, high: 16.0, [numHeads])), axes: [0, 1, 3])
        _dtBias.wrappedValue = MLXArray.zeros([projectionDim])

        _oNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _oProj.wrappedValue = Linear(projectionDim, hidden, bias: false)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: MambaCache?) -> MLXArray {
        let B = x.dim(0)
        let T = x.dim(1)
        let zeros = MLXArray.zeros([B, convKernel - 1, projectionDim], dtype: x.dtype)
        let lengths = cache?.currentLengths

        let (qOut, qState) = qConv(
            qProj(x), state: cache?[0] ?? zeros, mask: mask, lengths: lengths)
        let (kOut, kState) = kConv(
            kProj(x), state: cache?[1] ?? zeros, mask: mask, lengths: lengths)
        let (vOut, vState) = vConv(
            vProj(x), state: cache?[2] ?? zeros, mask: mask, lengths: lengths)

        var q = qOut.reshaped(B, T, numHeads, headDim)
        var k = kOut.reshaped(B, T, numHeads, headDim)
        let v = vOut.reshaped(B, T, numHeads, headDim)

        // rmsNorm adds eps to mean(x^2); the reference l2norm adds it to sum(x^2).
        let qkEps = 1e-6 / Float(headDim)
        q =
            MLXArray(scale * scale).asType(x.dtype)
            * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: qkEps)
        k =
            MLXArray(scale).asType(x.dtype)
            * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: qkEps)

        let a = fBProj(fAProj(x)).reshaped(B, T, numHeads, headDim)
        let b = bProj(x).reshaped(B, T, numHeads)

        let (out, state) = gatedDeltaUpdate(
            q: q, k: k, v: v, a: a, b: b,
            aLog: aLog.reshaped(numHeads, 1),
            dtBias: dtBias.reshaped(numHeads, headDim),
            state: cache?[3],
            mask: mask)

        if let cache {
            cache[0] = qState
            cache[1] = kState
            cache[2] = vState
            cache[3] = state
            cache.advance(T)
        }

        let gate = gBProj(gAProj(x)).reshaped(B, T, numHeads, headDim)
        let normed = oNorm(out.reshaped(B, T, numHeads, headDim)) * sigmoid(gate)
        return oProj(normed.reshaped(B, T, -1))
    }
}

/// MLA without rotary embeddings; the rope slice carries a position-free score term.
final class KimiMLAAttention: Module {
    let numHeads: Int
    let nopeDim: Int
    let ropeDim: Int
    let kvLoraRank: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProj: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "embed_q") var embedQ: Module
    @ModuleInfo(key: "unembed_out") var unembedOut: Module
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ args: KimiLinearConfiguration) {
        numHeads = args.attentionHeads
        nopeDim = args.nopeDim
        ropeDim = args.ropeDim
        kvLoraRank = args.kvLoraRank
        let qHeadDim = nopeDim + ropeDim
        scale = pow(Float(qHeadDim), -0.5)
        let hidden = args.hiddenSize

        _qProj.wrappedValue = Linear(hidden, numHeads * qHeadDim, bias: false)
        _kvAProj.wrappedValue = Linear(hidden, kvLoraRank + ropeDim, bias: false)
        _kvALayerNorm.wrappedValue = RMSNorm(dimensions: kvLoraRank, eps: args.rmsNormEps)
        _embedQ.wrappedValue = MultiLinear(
            inputDims: nopeDim, outputDims: kvLoraRank, numHeads: numHeads)
        _unembedOut.wrappedValue = MultiLinear(
            inputDims: kvLoraRank, outputDims: args.valueDim, numHeads: numHeads)
        _oProj.wrappedValue = Linear(numHeads * args.valueDim, hidden, bias: false)
    }

    private func multiLinear(_ module: Module, _ x: MLXArray) -> MLXArray {
        if let m = module as? MultiLinear { return m(x) }
        return (module as! QuantizedMultiLinear)(x)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        let q = qProj(x).reshaped(B, L, numHeads, nopeDim + ropeDim).transposed(0, 2, 1, 3)
        let qSplit = split(q, indices: [nopeDim], axis: -1)

        let kvSplit = split(kvAProj(x), indices: [kvLoraRank], axis: -1)
        let kPe = kvSplit[1].reshaped(B, L, 1, ropeDim).transposed(0, 2, 1, 3)
        let kvLatent = expandedDimensions(kvALayerNorm(kvSplit[0]), axis: 1)

        // Absorbed form: keys carry [latent, rope slice], values carry the latent.
        let queries = concatenated([multiLinear(embedQ, qSplit[0]), qSplit[1]], axis: -1)
        let keys = concatenated([kvLatent, kPe], axis: -1)

        var output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: kvLatent, cache: cache,
            scale: scale, mask: mask)
        output = multiLinear(unembedOut, output)
        return oProj(output.transposed(0, 2, 1, 3).reshaped(B, L, -1))
    }
}

final class KimiSparseMoE: Module, UnaryLayer {
    let topK: Int
    let numGroups: Int
    let topkGroup: Int
    let routedScalingFactor: Float
    let renormalize: Bool
    let activation: String

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray
    @ModuleInfo(key: "shared_experts") var sharedExperts: KimiMLP?

    init(_ args: KimiLinearConfiguration) {
        topK = args.numExpertsPerToken
        numGroups = args.numExpertGroup
        topkGroup = args.topkGroup
        routedScalingFactor = args.routedScalingFactor
        renormalize = args.moeRenormalize
        activation = args.moeRouterActivationFunc

        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
            numExperts: args.numExperts)
        _eScoreCorrectionBias.wrappedValue = MLXArray.zeros([args.numExperts])
        if args.numSharedExperts > 0 {
            _sharedExperts.wrappedValue = KimiMLP(
                dimensions: args.hiddenSize,
                hiddenDimensions: args.moeIntermediateSize * args.numSharedExperts)
        }
    }

    private func route(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let logits = gate(x)
        let originalScores: MLXArray
        switch activation {
        case "sigmoid": originalScores = sigmoid(logits)
        case "softmax": originalScores = softmax(logits, axis: -1, precise: true)
        default: fatalError("Unsupported MoE router activation '\(activation)'")
        }
        var scores = originalScores + eScoreCorrectionBias.asType(originalScores.dtype)

        if numGroups > 1 {
            scores = unflatten(scores, axis: -1, shape: [numGroups, -1])
            let groupScores = top(scores, k: 2, axis: -1).sum(axis: -1, keepDims: true)
            let k = numGroups - topkGroup
            let groupIdx = argPartition(groupScores, kth: k - 1, axis: -2)[.ellipsis, ..<k, 0...]
            scores = putAlong(scores, stopGradient(groupIdx), values: MLXArray(0.0), axis: -2)
            scores = flattened(scores, start: -2, end: -1)
        }

        let inds = stopGradient(argPartition(-scores, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        var selected = takeAlong(originalScores, inds, axis: -1)
        if topK > 1 && renormalize {
            selected = selected / (selected.sum(axis: -1, keepDims: true) + 1e-20)
        }
        return (inds, selected * routedScalingFactor)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (inds, weights) = route(x)
        let experts = switchMLP(x, inds)
        var y = (experts * expandedDimensions(weights, axis: -1)).sum(axis: -2)
        if let sharedExperts {
            y = y + sharedExperts(x)
        }
        return y
    }
}

final class KimiDecoderLayer: Module {
    let isLinear: Bool

    @ModuleInfo(key: "self_attn") var attention: Module
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ args: KimiLinearConfiguration, layerIdx: Int) {
        isLinear = args.linearAttnConfig.kdaLayers.contains(layerIdx + 1)
        _attention.wrappedValue = isLinear ? KimiDeltaAttention(args) : KimiMLAAttention(args)

        if args.numExperts > 0, layerIdx >= args.firstKDenseReplace,
            layerIdx % args.moeLayerFreq == 0
        {
            _mlp.wrappedValue = KimiSparseMoE(args)
        } else {
            _mlp.wrappedValue = KimiMLP(
                dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
        }

        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?
    ) -> MLXArray {
        let normed = inputLayerNorm(x)
        let y: MLXArray
        if isLinear {
            y = (attention as! KimiDeltaAttention)(
                normed, mask: ssmMask, cache: cache as? MambaCache)
        } else {
            y = (attention as! KimiMLAAttention)(normed, mask: attentionMask, cache: cache)
        }
        let h = x + y
        return h + (mlp as! UnaryLayer)(postAttentionLayerNorm(h))
    }
}

// MARK: - Model

public class KimiLinearModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    let layers: [KimiDecoderLayer]
    let norm: RMSNorm
    let ssmIdx: Int
    let attnIdx: Int

    init(_ args: KimiLinearConfiguration) {
        precondition(args.vocabularySize > 0)
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = (0 ..< args.hiddenLayers).map { KimiDecoderLayer(args, layerIdx: $0) }
        norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        ssmIdx = layers.firstIndex(where: { $0.isLinear }) ?? 0
        attnIdx = layers.firstIndex(where: { !$0.isLinear }) ?? 0
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(inputs)
        let ssmMask = createSSMMask(h: h, cache: cache?[ssmIdx] as? MambaCache)
        let attnMask = createAttentionMask(h: h, cache: cache?[attnIdx])

        for (i, layer) in layers.enumerated() {
            h = layer(
                h, attentionMask: layer.isLinear ? .none : attnMask,
                ssmMask: layer.isLinear ? ssmMask : nil, cache: cache?[i])
        }
        return norm(h)
    }
}

public class KimiLinearModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    public let model: KimiLinearModelInner
    let configuration: KimiLinearConfiguration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: KimiLinearConfiguration) {
        configuration = args
        vocabularySize = args.vocabularySize
        kvHeads = (0 ..< args.hiddenLayers).map { _ in 1 }
        model = KimiLinearModelInner(args)
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let out = model(inputs, cache: cache)
        if let lmHead { return lmHead(out) }
        return model.embedTokens.asLinear(out)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.layers.map { layer in
            if layer.isLinear { return MambaCache(size: 4) }
            return try makeAttentionKVCache(parameters: parameters, start: .deferred)
        }
    }

    public func makeCache() -> [KVCache] {
        model.layers.map { $0.isLinear ? MambaCache(size: 4) : KVCacheSimple() }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var w = weights.filter { !$0.key.hasPrefix("model.mtp") }
        if configuration.tieWordEmbeddings {
            w["lm_head.weight"] = nil
        }
        let args = configuration

        for (l, layer) in model.layers.enumerated() {
            let prefix = "model.layers.\(l)"

            if layer.mlp is KimiSparseMoE {
                let src = "\(prefix).block_sparse_moe"
                let dst = "\(prefix).mlp"
                for (s, d) in [("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")] {
                    for k in ["weight", "scales", "biases"] {
                        guard w["\(src).experts.0.\(s).\(k)"] != nil else { continue }
                        let stacked = (0 ..< args.numExperts).map {
                            w.removeValue(forKey: "\(src).experts.\($0).\(s).\(k)")!
                        }
                        w["\(dst).switch_mlp.\(d).\(k)"] = MLX.stacked(stacked)
                    }
                }
                for name in ["gate_proj", "up_proj", "down_proj"] {
                    for k in ["weight", "scales", "biases"] {
                        let key = "\(src).shared_experts.\(name).\(k)"
                        if let v = w.removeValue(forKey: key) {
                            w["\(dst).shared_experts.\(name).\(k)"] = v
                        }
                    }
                }
                for k in ["weight", "scales", "biases"] {
                    if let v = w.removeValue(forKey: "\(src).gate.\(k)") {
                        w["\(dst).gate.\(k)"] = v
                    }
                }
                if let v = w.removeValue(forKey: "\(src).gate.e_score_correction_bias") {
                    w["\(dst).e_score_correction_bias"] = v
                }
            }

            let attn = "\(prefix).self_attn"
            if layer.isLinear {
                for (s, d) in [
                    ("q_conv1d", "q_conv"), ("k_conv1d", "k_conv"),
                    ("v_conv1d", "v_conv"),
                ] {
                    if var v = w.removeValue(forKey: "\(attn).\(s).weight") {
                        if v.ndim == 3 { v = v.movedAxis(source: 2, destination: 1) }
                        w["\(attn).\(d).conv.weight"] = v
                    }
                }
                if let v = w["\(attn).dt_bias"], v.ndim > 1 {
                    w["\(attn).dt_bias"] = v.reshaped(-1)
                }
            }

            if var v = w.removeValue(forKey: "\(attn).kv_b_proj.weight") {
                let nope = args.nopeDim
                let headDim = nope + args.valueDim
                let quantized = w["\(attn).kv_b_proj.scales"] != nil
                var bits = 0
                var groupSize = 0
                if quantized {
                    let dims = args.kvLoraRank
                    let scales = w.removeValue(forKey: "\(attn).kv_b_proj.scales")!
                    let biases = w.removeValue(forKey: "\(attn).kv_b_proj.biases")!
                    bits = (v.dim(-1) * 32) / dims
                    groupSize = dims / scales.dim(-1)
                    v = dequantized(
                        v, scales: scales, biases: biases, groupSize: groupSize, bits: bits)
                }
                v = v.reshaped(args.attentionHeads, headDim, -1)
                var wk = contiguous(v[0..., ..<nope, 0...].swappedAxes(-1, -2))
                var wv = contiguous(v[0..., nope..., 0...])
                if quantized {
                    let (qk, ks, kb) = MLX.quantized(wk, groupSize: groupSize, bits: bits)
                    let (qv, vs, vb) = MLX.quantized(wv, groupSize: groupSize, bits: bits)
                    w["\(attn).embed_q.scales"] = ks
                    w["\(attn).embed_q.biases"] = kb
                    w["\(attn).unembed_out.scales"] = vs
                    w["\(attn).unembed_out.biases"] = vb
                    wk = qk
                    wv = qv
                }
                w["\(attn).embed_q.weight"] = wk
                w["\(attn).unembed_out.weight"] = wv
            }
        }
        return w
    }
}

extension KimiLinearModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}
