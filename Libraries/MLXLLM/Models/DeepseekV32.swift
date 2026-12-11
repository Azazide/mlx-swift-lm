// Copyright © 2025 Apple Inc.

// port of https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/deepseek_v32

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Shared arguments

/// The settings `deepseek_v32` and `glm_moe_dsa` share. Each model type decodes its own
/// configuration and converts it to this.
struct DSAArguments {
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
    var normTopkProb: Bool
    var nGroup: Int
    var topkGroup: Int
    var numExpertsPerTok: Int
    var moeLayerFreq: Int
    var firstKDenseReplace: Int
    var maxPositionEmbeddings: Int
    var rmsNormEps: Float
    var ropeTheta: Float
    var ropeScaling: [String: StringOrNumber]?
    var attentionBias: Bool
    var indexerRopeInterleave: Bool
    /// Per layer: "full" runs the indexer, "shared" reuses the previous layer's selection.
    var indexerTypes: [String]
}

// MARK: - Configuration

public struct DeepseekV32Configuration: Codable, Sendable {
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
    var ropeTheta: Float
    var ropeScaling: [String: StringOrNumber]?
    var attentionBias: Bool
    var indexerRopeInterleave: Bool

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
        case ropeTheta = "rope_theta"
        case ropeScaling = "rope_scaling"
        case attentionBias = "attention_bias"
        case indexerRopeInterleave = "indexer_rope_interleave"
    }

    // The defaults are the ones of mlx-lm's ModelArgs.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "deepseek_v32"
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 102400
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 4096
        indexHeadDim = try c.decodeIfPresent(Int.self, forKey: .indexHeadDim) ?? 128
        indexNHeads = try c.decodeIfPresent(Int.self, forKey: .indexNHeads) ?? 64
        indexTopk = try c.decodeIfPresent(Int.self, forKey: .indexTopk) ?? 2048
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 11008
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 1407
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 30
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 32
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 32
        nSharedExperts = try c.decodeIfPresent(Int.self, forKey: .nSharedExperts)
        nRoutedExperts = try c.decodeIfPresent(Int.self, forKey: .nRoutedExperts)
        routedScalingFactor =
            try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 1.0
        kvLoraRank = try c.decodeIfPresent(Int.self, forKey: .kvLoraRank) ?? 512
        qLoraRank = try c.decodeIfPresent(Int.self, forKey: .qLoraRank) ?? 1536
        qkRopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkRopeHeadDim) ?? 64
        vHeadDim = try c.decodeIfPresent(Int.self, forKey: .vHeadDim) ?? 128
        qkNopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkNopeHeadDim) ?? 128
        topkMethod = try c.decodeIfPresent(String.self, forKey: .topkMethod) ?? "noaux_tc"
        scoringFunc = try c.decodeIfPresent(String.self, forKey: .scoringFunc) ?? "sigmoid"
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        nGroup = try c.decodeIfPresent(Int.self, forKey: .nGroup) ?? 1
        topkGroup = try c.decodeIfPresent(Int.self, forKey: .topkGroup) ?? 1
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 1
        moeLayerFreq = try c.decodeIfPresent(Int.self, forKey: .moeLayerFreq) ?? 1
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 0
        maxPositionEmbeddings =
            try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 2048
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10000
        ropeScaling = try c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        indexerRopeInterleave =
            try c.decodeIfPresent(Bool.self, forKey: .indexerRopeInterleave) ?? false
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
            ropeTheta: ropeTheta, ropeScaling: ropeScaling, attentionBias: attentionBias,
            indexerRopeInterleave: indexerRopeInterleave,
            indexerTypes: Array(repeating: "full", count: numHiddenLayers))
    }
}

// MARK: - Indexer key cache

/// The keys of one layer's indexer, `[B, 1, N, indexHeadDim]`.
///
/// Cache policy skips it: KV quantization and capacity would break the key positions the
/// selection returns.
final class DSAIndexerKeyCache: BaseKVCache, AuxiliaryKVCache {
    override class var serializedClassName: String? { "MLXLLM.DSAIndexerKeyCache" }

    private static let registration: Void = {
        try! registerKVCacheType(DSAIndexerKeyCache.self)
    }()

    static func register() {
        _ = registration
    }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        guard metaState == [""], state.count <= 1, state.first.map({ $0.ndim == 4 }) ?? true else {
            throw CorruptState()
        }
        let cache = DSAIndexerKeyCache()
        if !state.isEmpty {
            cache.state = state
        }
        return cache
    }

    private struct CorruptState: LocalizedError {
        var errorDescription: String? {
            "Corrupt prompt cache: DSAIndexerKeyCache holds one key array."
        }
    }

    private var keys: MLXArray?
    private let step = 256

    override init() {
        Self.register()
        super.init()
    }

    /// Append `new` `[B, 1, S, D]` and return every key so far.
    func append(_ new: MLXArray) -> MLXArray {
        let previous = offset
        let added = new.dim(2)
        if keys == nil || previous + added > keys!.dim(2) {
            let steps = (step + added - 1) / step
            let grown = MLXArray.zeros(
                [new.dim(0), 1, steps * step, new.dim(3)], dtype: new.dtype)
            if let current = keys {
                keys = concatenated([current[.ellipsis, ..<previous, 0...], grown], axis: 2)
            } else {
                keys = grown
            }
        }
        offset += added
        keys![.ellipsis, previous ..< offset, 0...] = new
        return keys![.ellipsis, ..<offset, 0...]
    }

    override func innerState() -> [MLXArray] {
        [keys].compactMap { $0 }
    }

    override var state: [MLXArray] {
        get {
            guard let keys else { return [] }
            return [offset == keys.dim(2) ? keys : keys[.ellipsis, ..<offset, 0...]]
        }
        set {
            precondition(newValue.count <= 1, "DSAIndexerKeyCache state holds one array")
            keys = newValue.first
            offset = keys?.dim(2) ?? 0
        }
    }

    override var isTrimmable: Bool { true }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        let trimmed = Swift.min(Swift.max(n, 0), offset)
        offset -= trimmed
        return trimmed
    }

    override func copy() -> any KVCache {
        let new = DSAIndexerKeyCache()
        let s = state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        return new
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        preconditionFailure("DSAIndexerKeyCache stores indexer keys; use append(_:)")
    }
}

// MARK: - Layers

/// Scores every cached key for each query and returns the indices of the best `indexTopk`.
final class DSAIndexer: Module {
    let nHeads: Int
    let headDim: Int
    let indexTopk: Int
    let softmaxScale: Float
    let rope: RoPELayer

    @ModuleInfo(key: "wq_b") var wqB: Linear
    @ModuleInfo(key: "wk") var wk: Linear
    @ModuleInfo(key: "k_norm") var kNorm: LayerNorm
    @ModuleInfo(key: "weights_proj") var weightsProj: Linear

    init(_ args: DSAArguments) {
        nHeads = args.indexNHeads
        headDim = args.indexHeadDim
        indexTopk = args.indexTopk
        softmaxScale = pow(Float(args.indexHeadDim), -0.5)
        _wqB.wrappedValue = Linear(args.qLoraRank, nHeads * headDim, bias: false)
        _wk.wrappedValue = Linear(args.hiddenSize, headDim, bias: false)
        _kNorm.wrappedValue = LayerNorm(dimensions: headDim)
        _weightsProj.wrappedValue = Linear(args.hiddenSize, nHeads, bias: false)
        rope = initializeRope(
            dims: args.qkRopeHeadDim, base: args.ropeTheta,
            traditional: args.indexerRopeInterleave, scalingConfig: args.ropeScaling,
            maxPositionEmbeddings: args.maxPositionEmbeddings)
        super.init()
    }

    /// The selected key indices `[B, 1, S, indexTopk]`, or `nil` while the keys fit in the budget.
    func callAsFunction(
        _ x: MLXArray, qr: MLXArray, mask: MLXArray?, cache: DSAIndexerKeyCache?,
        offset: RoPEOffset?
    ) -> MLXArray? {
        let (b, s) = (x.dim(0), x.dim(1))
        var q = wqB(qr).reshaped(b, s, nHeads, headDim).transposed(0, 2, 1, 3)
        var k = kNorm(wk(x)).reshaped(b, 1, s, headDim)
        q = applyRotaryPosition(rope, to: q, offset: offset)
        k = applyRotaryPosition(rope, to: k, offset: offset)
        if let cache {
            k = cache.append(k)
        }
        let n = k.dim(2)
        if n <= indexTopk {
            return nil
        }

        let weights = (weightsProj(x) * (pow(Float(nHeads), -0.5) * softmaxScale))
            .transposed(0, 2, 1)[.ellipsis, .newAxis]
        let keysT = k.swappedAxes(-1, -2)
        var scores: MLXArray
        if s > 1 {
            // One head at a time keeps the `[B, H, S, N]` scores from being built.
            scores = maximum(matmul(q[0..., 0 ..< 1], keysT), 0) * weights[0..., 0 ..< 1]
            for h in 1 ..< nHeads {
                scores =
                    scores
                    + maximum(matmul(q[0..., h ..< (h + 1)], keysT), 0)
                    * weights[0..., h ..< (h + 1)]
            }
        } else {
            scores = (maximum(matmul(q, keysT), 0) * weights).sum(axis: 1, keepDims: true)
        }
        if let mask {
            scores = which(mask, scores, MLXArray(-Float.infinity).asType(scores.dtype))
        }
        return argPartition(scores, kth: n - indexTopk, axis: -1)[.ellipsis, (n - indexTopk)...]
    }
}

/// Multi-head latent attention over the keys the indexer selects.
final class DSAAttention: Module {
    let numHeads: Int
    let qkNopeHeadDim: Int
    let qkRopeHeadDim: Int
    let kvLoraRank: Int
    let qHeadDim: Int
    let scale: Float
    let rope: RoPELayer

    @ModuleInfo(key: "q_a_proj") var qAProj: Linear
    @ModuleInfo(key: "q_a_layernorm") var qALayerNorm: RMSNorm
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "embed_q") var embedQ: Module  // MultiLinear or QuantizedMultiLinear
    @ModuleInfo(key: "unembed_out") var unembedOut: Module  // MultiLinear or QuantizedMultiLinear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "indexer") var indexer: DSAIndexer?

    init(_ args: DSAArguments, hasIndexer: Bool) {
        numHeads = args.numAttentionHeads
        qkNopeHeadDim = args.qkNopeHeadDim
        qkRopeHeadDim = args.qkRopeHeadDim
        kvLoraRank = args.kvLoraRank
        qHeadDim = args.qkNopeHeadDim + args.qkRopeHeadDim

        var scale = pow(Float(qHeadDim), -0.5)
        if let ropeScaling = args.ropeScaling,
            let mscaleAllDim = ropeScaling["mscale_all_dim"]?.asFloat(), mscaleAllDim != 0,
            let factor = ropeScaling["factor"]?.asFloat(), factor > 1
        {
            let s = 0.1 * mscaleAllDim * log(factor) + 1.0
            scale = scale * s * s
        }
        self.scale = scale

        _qAProj.wrappedValue = Linear(
            args.hiddenSize, args.qLoraRank, bias: args.attentionBias)
        _qALayerNorm.wrappedValue = RMSNorm(dimensions: args.qLoraRank, eps: 1e-6)
        _qBProj.wrappedValue = Linear(args.qLoraRank, numHeads * qHeadDim, bias: false)
        _kvAProjWithMqa.wrappedValue = Linear(
            args.hiddenSize, args.kvLoraRank + args.qkRopeHeadDim, bias: args.attentionBias)
        _kvALayerNorm.wrappedValue = RMSNorm(dimensions: args.kvLoraRank, eps: 1e-6)
        _embedQ.wrappedValue = MultiLinear(
            inputDims: args.qkNopeHeadDim, outputDims: args.kvLoraRank, numHeads: numHeads)
        _unembedOut.wrappedValue = MultiLinear(
            inputDims: args.kvLoraRank, outputDims: args.vHeadDim, numHeads: numHeads)
        _oProj.wrappedValue = Linear(
            numHeads * args.vHeadDim, args.hiddenSize, bias: args.attentionBias)
        _indexer.wrappedValue = hasIndexer ? DSAIndexer(args) : nil

        rope = initializeRope(
            dims: args.qkRopeHeadDim, base: args.ropeTheta, traditional: true,
            scalingConfig: args.ropeScaling, maxPositionEmbeddings: args.maxPositionEmbeddings)
        super.init()
    }

    private func apply(_ module: Module, _ x: MLXArray) -> MLXArray {
        if let linear = module as? MultiLinear {
            return linear(x)
        } else if let quantized = module as? QuantizedMultiLinear {
            return quantized(x)
        }
        fatalError("Module must be MultiLinear or QuantizedMultiLinear")
    }

    /// Returns the output and the key selection, which a later layer without an indexer reuses.
    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList?,
        previousSelection: MLXArray?
    ) -> (MLXArray, MLXArray?) {
        let (B, L) = (x.dim(0), x.dim(1))

        let qr = qALayerNorm(qAProj(x))
        let q = qBProj(qr).reshaped(B, L, numHeads, qHeadDim).transposed(0, 2, 1, 3)
        let splitQ = split(q, indices: [qkNopeHeadDim], axis: -1)
        let qNope = splitQ[0]
        var qPe = splitQ[1]
        let splitKv = split(kvAProjWithMqa(x), indices: [kvLoraRank], axis: -1)
        var kPe = splitKv[1].reshaped(B, L, 1, qkRopeHeadDim).transposed(0, 2, 1, 3)
        let kvLatent = expandedDimensions(kvALayerNorm(splitKv[0]), axis: 1)

        let attentionCache = cache?[0]
        let offset = attentionCache?.ropeOffset
        qPe = applyRotaryPosition(rope, to: qPe, offset: offset)
        kPe = applyRotaryPosition(rope, to: kPe, offset: offset)

        var maskArray: MLXArray?
        if case .array(let array) = mask {
            maskArray = array
        }

        var selection = previousSelection
        if let indexer {
            selection = indexer(
                x, qr: qr, mask: maskArray,
                cache: cache.map { $0[1] as! DSAIndexerKeyCache }, offset: offset)
        }

        // Absorbed form: the keys are the latent and the rotary part, the values the latent.
        let queries = concatenated([apply(embedQ, qNope), qPe], axis: -1)
        let state = AttentionKVState.update(
            keys: concatenated([kvLatent, kPe], axis: -1), values: kvLatent,
            cache: attentionCache)

        var output: MLXArray
        if let selection {
            if L == 1, case .regular(let keys, let values) = state {
                // Decode reads only the selected rows.
                let rows = selection.transposed(0, 1, 3, 2)
                let K = selection.dim(-1)
                let selectedKeys = takeAlong(
                    keys, broadcast(rows, to: [B, 1, K, keys.dim(-1)]), axis: 2)
                let selectedValues = takeAlong(
                    values, broadcast(rows, to: [B, 1, K, values.dim(-1)]), axis: 2)
                let selectedMask: MLXFast.ScaledDotProductAttentionMaskMode =
                    maskArray.map { .array(takeAlong($0, selection, axis: -1)) } ?? .none
                output = MLXFast.scaledDotProductAttention(
                    queries: queries, keys: selectedKeys, values: selectedValues, scale: scale,
                    mask: selectedMask)
            } else {
                var shape = selection.shape
                shape[shape.count - 1] = state.sequenceLength
                var allowed = putAlong(
                    MLXArray.zeros(shape, dtype: .bool), selection, values: MLXArray(true),
                    axis: -1)
                if let maskArray {
                    allowed = allowed & maskArray
                }
                output = state.attend(queries: queries, scale: scale, mask: .array(allowed))
            }
        } else {
            output = state.attend(queries: queries, scale: scale, mask: mask)
        }

        output = apply(unembedOut, output).transposed(0, 2, 1, 3).reshaped(B, L, -1)
        return (oProj(output), selection)
    }
}

final class DSAMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ args: DSAArguments, intermediateSize: Int? = nil) {
        let intermediate = intermediateSize ?? args.intermediateSize
        _gateProj.wrappedValue = Linear(args.hiddenSize, intermediate, bias: false)
        _upProj.wrappedValue = Linear(args.hiddenSize, intermediate, bias: false)
        _downProj.wrappedValue = Linear(intermediate, args.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(swiGLU(gateProj(x), upProj(x)))
    }
}

final class DSAGate: Module {
    let topK: Int
    let normTopkProb: Bool
    let routedScalingFactor: Float
    let nGroup: Int
    let topkGroup: Int

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray

    init(_ args: DSAArguments, nRoutedExperts: Int) {
        precondition(args.topkMethod == "noaux_tc", "Unsupported topk method.")
        topK = args.numExpertsPerTok
        normTopkProb = args.normTopkProb
        routedScalingFactor = args.routedScalingFactor
        nGroup = args.nGroup
        topkGroup = args.topkGroup
        _weight.wrappedValue = zeros([nRoutedExperts, args.hiddenSize])
        _eScoreCorrectionBias.wrappedValue = zeros([nRoutedExperts])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let originalScores = sigmoid(x.matmul(weight.T).asType(.float32))
        var selectionScores = originalScores + eScoreCorrectionBias

        if nGroup > 1 {
            selectionScores = unflatten(selectionScores, axis: -1, shape: [nGroup, -1])
            let groupScores = top(selectionScores, k: 2, axis: -1).sum(axis: -1, keepDims: true)
            let k = nGroup - topkGroup
            let groupIdx = argPartition(groupScores, kth: k - 1, axis: -2)[.ellipsis, ..<k, 0...]
            selectionScores = putAlong(
                selectionScores, stopGradient(groupIdx), values: MLXArray(0.0), axis: -2)
            selectionScores = flattened(selectionScores, start: -2, end: -1)
        }

        let inds = stopGradient(
            argPartition(-selectionScores, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        var scores = takeAlong(originalScores, inds, axis: -1)
        if topK > 1, normTopkProb {
            scores = scores / scores.sum(axis: -1, keepDims: true)
        }
        return (inds, scores * routedScalingFactor)
    }
}

final class DSAMoE: Module, UnaryLayer {
    let gate: DSAGate

    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: DSAMLP?

    init(_ args: DSAArguments, nRoutedExperts: Int) {
        gate = DSAGate(args, nRoutedExperts: nRoutedExperts)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
            numExperts: nRoutedExperts)
        if let shared = args.nSharedExperts, shared > 0 {
            _sharedExperts.wrappedValue = DSAMLP(
                args, intermediateSize: args.moeIntermediateSize * shared)
        }
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (inds, scores) = gate(x)
        var y = weightedExpertSum(switchMLP(x, inds), scores).asType(x.dtype)
        if let sharedExperts {
            y = y + sharedExperts(x)
        }
        return y
    }
}

final class DSADecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: DSAAttention
    let mlp: UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ args: DSAArguments, layerIdx: Int) {
        _selfAttn.wrappedValue = DSAAttention(
            args, hasIndexer: args.indexerTypes[layerIdx] != "shared")
        if let nRoutedExperts = args.nRoutedExperts,
            layerIdx >= args.firstKDenseReplace,
            layerIdx % args.moeLayerFreq == 0
        {
            mlp = DSAMoE(args, nRoutedExperts: nRoutedExperts)
        } else {
            mlp = DSAMLP(args)
        }
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList?,
        previousSelection: MLXArray?
    ) -> (MLXArray, MLXArray?) {
        let (r, selection) = selfAttn(
            inputLayerNorm(x), mask: mask, cache: cache, previousSelection: previousSelection)
        let h = x + r
        return (h + mlp(postAttentionLayerNorm(h)), selection)
    }
}

public class DSAModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [DSADecoderLayer]
    let norm: RMSNorm

    init(_ args: DSAArguments) {
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabSize, dimensions: args.hiddenSize)
        layers = (0 ..< args.numHiddenLayers).map { DSADecoderLayer(args, layerIdx: $0) }
        norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(inputs)
        let caches: [CacheList]? = cache?.map {
            guard let list = $0 as? CacheList else {
                preconditionFailure("DSA models need the caches of newCache(parameters:)")
            }
            return list
        }
        // The indexer needs the causal mask as an array.
        let mask = createAttentionMask(h: h, cache: caches?.first?[0], returnArray: true)

        var selection: MLXArray?
        for (i, layer) in layers.enumerated() {
            (h, selection) = layer(
                h, mask: mask, cache: caches?[i], previousSelection: selection)
        }
        return norm(h)
    }
}

// MARK: - Checkpoint conversion

/// Converts a checkpoint to the module layout: drops the multi-token prediction layers,
/// decodes FP8 weights, stacks the experts and splits `kv_b_proj` into `embed_q` and
/// `unembed_out`.
func dsaSanitize(_ weights: [String: MLXArray], _ args: DSAArguments) -> [String: MLXArray] {
    var weights = weights.filter { key, _ in
        let parts = key.split(separator: ".")
        if parts.count >= 3, parts[1] == "layers", let layer = Int(parts[2]),
            layer >= args.numHiddenLayers
        {
            return false
        }
        return !key.contains("rotary_emb.inv_freq")
    }

    func dequant(_ weight: MLXArray, scaleInv: MLXArray) -> MLXArray {
        let bs = 128
        let (m, n) = (weight.dim(0), weight.dim(1))
        let padBottom = (bs - m % bs) % bs
        let padSide = (bs - n % bs) % bs
        var w = fromFP8(weight, dtype: .bfloat16)
        w = padded(w, widths: [.init((0, padBottom)), .init((0, padSide))])
        w = w.reshaped([(m + padBottom) / bs, bs, (n + padSide) / bs, bs])
        w = (w * scaleInv[0..., .newAxis, 0..., .newAxis]).reshaped([m + padBottom, n + padSide])
        return w[0 ..< m, 0 ..< n].asType(.bfloat16)
    }

    var decoded: [String: MLXArray] = [:]
    for (key, value) in weights {
        if key.contains("weight_scale_inv") {
            let weightKey = key.replacingOccurrences(of: "_scale_inv", with: "")
            decoded[weightKey] = dequant(weights[weightKey]!, scaleInv: value)
        } else if decoded[key] == nil {
            decoded[key] = value
        }
    }
    weights = decoded

    for l in 0 ..< args.numHiddenLayers {
        let prefix = "model.layers.\(l)"
        if let nRoutedExperts = args.nRoutedExperts {
            for name in ["gate_proj", "down_proj", "up_proj"] {
                for key in ["weight", "scales", "biases"]
                where weights["\(prefix).mlp.experts.0.\(name).\(key)"] != nil {
                    let joined = (0 ..< nRoutedExperts).map {
                        weights.removeValue(forKey: "\(prefix).mlp.experts.\($0).\(name).\(key)")!
                    }
                    weights["\(prefix).mlp.switch_mlp.\(name).\(key)"] = stacked(joined)
                }
            }
        }

        let attn = "\(prefix).self_attn"
        guard var kvB = weights.removeValue(forKey: "\(attn).kv_b_proj.weight") else { continue }
        let isQuantized = weights["\(attn).kv_b_proj.scales"] != nil
        var bits = 0
        var groupSize = 0
        if isQuantized {
            let scales = weights.removeValue(forKey: "\(attn).kv_b_proj.scales")!
            let biases = weights.removeValue(forKey: "\(attn).kv_b_proj.biases")!
            // Infer the bits and the group size from the shapes.
            bits = (kvB.dim(-1) * 32) / args.kvLoraRank
            groupSize = args.kvLoraRank / scales.dim(-1)
            kvB = dequantized(kvB, scales: scales, biases: biases, groupSize: groupSize, bits: bits)
        }
        kvB = kvB.reshaped(args.numAttentionHeads, args.qkNopeHeadDim + args.vHeadDim, -1)
        var wk = contiguous(kvB[0..., ..<args.qkNopeHeadDim, 0...].swappedAxes(-1, -2))
        var wv = contiguous(kvB[0..., args.qkNopeHeadDim..., 0...])
        if isQuantized {
            let (qWk, wkScales, wkBiases) = MLX.quantized(wk, groupSize: groupSize, bits: bits)
            let (qWv, wvScales, wvBiases) = MLX.quantized(wv, groupSize: groupSize, bits: bits)
            weights["\(attn).embed_q.scales"] = wkScales
            weights["\(attn).unembed_out.scales"] = wvScales
            weights["\(attn).embed_q.biases"] = wkBiases
            weights["\(attn).unembed_out.biases"] = wvBiases
            wk = qWk
            wv = qWv
        }
        weights["\(attn).embed_q.weight"] = wk
        weights["\(attn).unembed_out.weight"] = wv
    }
    return weights
}

/// The caches of the layers: the attention keys, then the indexer keys when the layer has an indexer.
func dsaNewCache(_ args: DSAArguments) -> [KVCache] {
    DSAIndexerKeyCache.register()
    return args.indexerTypes.map { type in
        type == "shared"
            ? CacheList(KVCacheSimple()) : CacheList(KVCacheSimple(), DSAIndexerKeyCache())
    }
}

// MARK: - Model

public class DeepseekV32Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    let args: DSAArguments
    public let model: DSAModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ config: DeepseekV32Configuration) {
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
}
