// Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/llama4/

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct Llama4TextConfiguration: Codable, Sendable {
    var modelType: String = "llama4_text"
    var attentionBias: Bool = false
    var attentionChunkSize: Int
    var headDim: Int?
    var hiddenSize: Int
    var interleaveMoeLayerStep: Int
    var intermediateSize: Int
    var intermediateSizeMlp: Int
    var maxPositionEmbeddings: Int
    var attentionHeads: Int
    var numExpertsPerToken: Int
    var hiddenLayers: Int
    var kvHeads: Int
    var numLocalExperts: Int
    var rmsNormEps: Float
    var ropeScaling: [String: StringOrNumber]?
    var ropeTheta: Float
    var useQkNorm: Bool
    var vocabularySize: Int
    var attnTemperatureTuning: Bool = true
    var floorScale: Int = 8192
    var attnScale: Float = 0.1

    var resolvedHeadDim: Int { headDim ?? (hiddenSize / attentionHeads) }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case attentionBias = "attention_bias"
        case attentionChunkSize = "attention_chunk_size"
        case headDim = "head_dim"
        case hiddenSize = "hidden_size"
        case interleaveMoeLayerStep = "interleave_moe_layer_step"
        case intermediateSize = "intermediate_size"
        case intermediateSizeMlp = "intermediate_size_mlp"
        case maxPositionEmbeddings = "max_position_embeddings"
        case attentionHeads = "num_attention_heads"
        case numExpertsPerToken = "num_experts_per_tok"
        case hiddenLayers = "num_hidden_layers"
        case kvHeads = "num_key_value_heads"
        case numLocalExperts = "num_local_experts"
        case rmsNormEps = "rms_norm_eps"
        case ropeScaling = "rope_scaling"
        case ropeTheta = "rope_theta"
        case useQkNorm = "use_qk_norm"
        case vocabularySize = "vocab_size"
        case attnTemperatureTuning = "attn_temperature_tuning"
        case floorScale = "floor_scale"
        case attnScale = "attn_scale"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "llama4_text"
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        attentionChunkSize = try c.decode(Int.self, forKey: .attentionChunkSize)
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        interleaveMoeLayerStep = try c.decode(Int.self, forKey: .interleaveMoeLayerStep)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        intermediateSizeMlp = try c.decode(Int.self, forKey: .intermediateSizeMlp)
        maxPositionEmbeddings = try c.decode(Int.self, forKey: .maxPositionEmbeddings)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        numExpertsPerToken = try c.decode(Int.self, forKey: .numExpertsPerToken)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        numLocalExperts = try c.decode(Int.self, forKey: .numLocalExperts)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        ropeScaling = try c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
        ropeTheta = try c.decode(Float.self, forKey: .ropeTheta)
        useQkNorm = try c.decode(Bool.self, forKey: .useQkNorm)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        // Checkpoints write this flag as a bool or as an int (4 by default).
        if let flag = try? c.decode(Bool.self, forKey: .attnTemperatureTuning) {
            attnTemperatureTuning = flag
        } else {
            attnTemperatureTuning =
                (try c.decodeIfPresent(Int.self, forKey: .attnTemperatureTuning) ?? 4) != 0
        }
        floorScale = try c.decodeIfPresent(Int.self, forKey: .floorScale) ?? 8192
        attnScale = try c.decodeIfPresent(Float.self, forKey: .attnScale) ?? 0.1
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(attentionBias, forKey: .attentionBias)
        try c.encode(attentionChunkSize, forKey: .attentionChunkSize)
        try c.encodeIfPresent(headDim, forKey: .headDim)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(interleaveMoeLayerStep, forKey: .interleaveMoeLayerStep)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(intermediateSizeMlp, forKey: .intermediateSizeMlp)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(attentionHeads, forKey: .attentionHeads)
        try c.encode(numExpertsPerToken, forKey: .numExpertsPerToken)
        try c.encode(hiddenLayers, forKey: .hiddenLayers)
        try c.encode(kvHeads, forKey: .kvHeads)
        try c.encode(numLocalExperts, forKey: .numLocalExperts)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encodeIfPresent(ropeScaling, forKey: .ropeScaling)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(useQkNorm, forKey: .useQkNorm)
        try c.encode(vocabularySize, forKey: .vocabularySize)
        try c.encode(attnTemperatureTuning, forKey: .attnTemperatureTuning)
        try c.encode(floorScale, forKey: .floorScale)
        try c.encode(attnScale, forKey: .attnScale)
    }
}

extension Llama4TextConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try validateRoPEConfiguration(
            ropeScaling, context: "Llama4TextConfiguration.rope_scaling")
        guard numExpertsPerToken == 1 else {
            throw ModelFactoryError.invalidConfiguration(
                "Llama 4 supports one expert per token, got num_experts_per_tok=\(numExpertsPerToken)"
            )
        }
        guard attentionChunkSize > 0, interleaveMoeLayerStep > 0, floorScale > 0 else {
            throw ModelFactoryError.invalidConfiguration(
                "Llama 4 attention_chunk_size, interleave_moe_layer_step and floor_scale must be positive"
            )
        }
    }
}

/// The multimodal checkpoint's configuration; only the language model runs here.
public struct Llama4Configuration: Codable, Sendable {
    var modelType: String = "llama4"
    var textConfig: Llama4TextConfiguration

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "llama4"
        textConfig = try c.decode(Llama4TextConfiguration.self, forKey: .textConfig)
    }
}

extension Llama4Configuration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try textConfig.validateModelConfiguration()
    }
}

// MARK: - Layers

/// Layers 4, 8, ... use global attention without RoPE; the others use RoPE and chunked attention.
@inline(__always)
func llama4UsesRoPE(layer: Int) -> Bool { (layer + 1) % 4 != 0 }

class Llama4Attention: Module {
    let args: Llama4TextConfiguration
    let useRope: Bool
    let useQkNorm: Bool
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    let rope: RoPELayer?

    init(_ args: Llama4TextConfiguration, layerIdx: Int) {
        self.args = args
        self.useRope = llama4UsesRoPE(layer: layerIdx)
        self.useQkNorm = args.useQkNorm && useRope

        let dim = args.hiddenSize
        let headDim = args.resolvedHeadDim
        self.scale = pow(Float(headDim), -0.5)

        let bias = args.attentionBias
        self._wq.wrappedValue = Linear(dim, args.attentionHeads * headDim, bias: bias)
        self._wk.wrappedValue = Linear(dim, args.kvHeads * headDim, bias: bias)
        self._wv.wrappedValue = Linear(dim, args.kvHeads * headDim, bias: bias)
        self._wo.wrappedValue = Linear(args.attentionHeads * headDim, dim, bias: bias)

        if useRope {
            self.rope = initializeRope(
                dims: headDim, base: args.ropeTheta, traditional: true,
                scalingConfig: args.ropeScaling,
                maxPositionEmbeddings: args.maxPositionEmbeddings)
        } else {
            self.rope = nil
        }
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = wq(x).reshaped(B, L, args.attentionHeads, -1).transposed(0, 2, 1, 3)
        var keys = wk(x).reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)
        let values = wv(x).reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)

        let offset = cache?.ropeOffset
        if let rope {
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)
        }

        if useQkNorm {
            queries = MLXFast.rmsNorm(queries, weight: MLXArray.mlxNone, eps: 1e-6)
            keys = MLXFast.rmsNorm(keys, weight: MLXArray.mlxNone, eps: 1e-6)
        }

        if args.attnTemperatureTuning && !useRope {
            // Python scales positions offset + 1 ... offset + L.
            let offsets: MLXArray
            switch offset ?? .scalar(0) {
            case .scalar(let start): offsets = MLXArray([Int32(start)])
            case .batch(let starts): offsets = starts
            }
            let scales = batchedLlama4AttentionScale(
                offsets: offsets + 1, length: L, beta: args.attnScale,
                maxPositionEmbeddings: args.floorScale)
            queries = (queries * scales).asType(queries.dtype)
        }

        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)
        return wo(output)
    }
}

class Llama4MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        self._gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        self._down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        self._up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(swiGLU(gate(x), up(x)))
    }
}

class Llama4MoE: Module, UnaryLayer {
    let topK: Int

    @ModuleInfo(key: "experts") var experts: SwitchGLU
    @ModuleInfo(key: "router") var router: Linear
    @ModuleInfo(key: "shared_expert") var sharedExpert: Llama4MLP

    init(_ args: Llama4TextConfiguration) {
        self.topK = args.numExpertsPerToken
        self._experts.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize, hiddenDims: args.intermediateSize,
            numExperts: args.numLocalExperts)
        self._router.wrappedValue = Linear(args.hiddenSize, args.numLocalExperts, bias: false)
        self._sharedExpert.wrappedValue = Llama4MLP(
            dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let logits = router(x)
        let indices = MLX.stopGradient(
            MLX.argPartition(-logits, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        let scores = MLX.sigmoid(MLX.takeAlong(logits, indices, axis: -1).asType(.float32))
            .asType(x.dtype)
        let out = experts(x * scores, indices).squeezed(axis: 2)
        return out + sharedExpert(x)
    }
}

class Llama4TransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: Llama4Attention
    @ModuleInfo(key: "feed_forward") var feedForward: Module & UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ args: Llama4TextConfiguration, layerIdx: Int) {
        self._attention.wrappedValue = Llama4Attention(args, layerIdx: layerIdx)
        let step = args.interleaveMoeLayerStep
        if layerIdx % step == step - 1 {
            self._feedForward.wrappedValue = Llama4MoE(args)
        } else {
            self._feedForward.wrappedValue = Llama4MLP(
                dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSizeMlp)
        }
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

// MARK: - Language model

class Llama4TextModelInner: Module {
    let args: Llama4TextConfiguration

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [Llama4TransformerBlock]
    let norm: RMSNorm

    init(_ args: Llama4TextConfiguration) {
        precondition(args.vocabularySize > 0)
        self.args = args
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        self.layers = (0 ..< args.hiddenLayers).map { Llama4TransformerBlock(args, layerIdx: $0) }
        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    /// Causal mask limited to the attention chunk of each query.
    private func chunkMask(length: Int, cache: [KVCache]?) -> MLXArray {
        let first = cache?.first
        let start = (first as? ChunkedKVCache)?.startPosition ?? 0
        let offset = first?.offset ?? 0
        let end = offset + length
        let chunk = Int32(args.attentionChunkSize)
        let linds = MLXArray(Int32(start) ..< Int32(end))
        let rinds = MLXArray(Int32(offset) ..< Int32(end))[0..., .newAxis]
        let blockPos = MLX.abs(MLX.floorDivide(linds, chunk) - MLX.floorDivide(rinds, chunk))
        return (blockPos .== 0) & (linds .<= rinds)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        var h = embedTokens(inputs)

        if let cache {
            for (i, c) in cache.enumerated() where llama4UsesRoPE(layer: i) {
                (c as? ChunkedKVCache)?.maybeTrimFront()
            }
        }
        let localMask = MLXFast.ScaledDotProductAttentionMaskMode.array(
            chunkMask(length: h.dim(1), cache: cache))
        let globalMask = createAttentionMask(h: h, cache: cache?[safe: 3])

        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: llama4UsesRoPE(layer: i) ? localMask : globalMask, cache: cache?[i])
        }
        return norm(h)
    }
}

extension Array {
    fileprivate subscript(safe index: Int) -> Element? {
        indices.contains(index) ? self[index] : nil
    }
}

class Llama4Backbone: Module {
    @ModuleInfo(key: "language_model") var languageModel: Llama4TextModelInner

    init(_ args: Llama4TextConfiguration) {
        self._languageModel.wrappedValue = Llama4TextModelInner(args)
        super.init()
    }
}

/// Text-only Llama 4, loaded from a multimodal `llama4` checkpoint (vision weights are dropped).
public class Llama4Model: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    let args: Llama4TextConfiguration
    let model: Llama4Backbone

    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ config: Llama4Configuration) {
        let args = config.textConfig
        self.args = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.model = Llama4Backbone(args)
        self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        lmHead(model.languageModel(inputs, cache: cache))
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try (0 ..< args.hiddenLayers).map { i in
            if llama4UsesRoPE(layer: i) {
                return ChunkedKVCache(chunkSize: args.attentionChunkSize)
            }
            return try makeAttentionKVCache(parameters: parameters, start: .deferred)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = [String: MLXArray]()
        for (key, value) in weights {
            if key.contains("vision_model") || key.contains("vision_tower")
                || key.contains("multi_modal_projector")
            {
                continue
            }
            result[llama4FromLlavaLayout(key)] = value
        }

        for l in 0 ..< args.hiddenLayers {
            let prefix = "model.language_model.layers.\(l).feed_forward.experts"
            if let fused = result.removeValue(forKey: "\(prefix).gate_up_proj") {
                let parts = MLX.split(fused, parts: 2, axis: -1)
                result["\(prefix).gate_proj.weight"] = parts[0].swappedAxes(1, 2)
                result["\(prefix).up_proj.weight"] = parts[1].swappedAxes(1, 2)
            }
            if let down = result.removeValue(forKey: "\(prefix).down_proj") {
                result["\(prefix).down_proj.weight"] = down.swappedAxes(1, 2)
            }
        }
        return result
    }

    public var loraLayers: [Module] {
        model.languageModel.layers
    }
}

/// Maps a key of the LLaVA layout to the current layout.
func llama4FromLlavaLayout(_ key: String) -> String {
    if key.hasPrefix("language_model.lm_head.") {
        return String(key.dropFirst("language_model.".count))
    }
    if key.hasPrefix("language_model.model.") {
        return "model.language_model." + key.dropFirst("language_model.model.".count)
    }
    return key
}
