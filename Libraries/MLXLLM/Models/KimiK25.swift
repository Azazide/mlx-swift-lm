//
//  KimiK25.swift
//  mlx-swift-lm
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/kimi_k25
// The language model of Kimi K2.5 (a DeepSeek V3 text model); the vision tower is dropped.

public struct KimiK25Configuration: Codable, Sendable {
    var textConfig: DeepseekV3Configuration

    enum CodingKeys: String, CodingKey {
        case textConfig = "text_config"
    }
}

/// Holds the text model at `model.language_model`, where the checkpoint names it.
class KimiK25Inner: Module {
    @ModuleInfo(key: "language_model") var languageModel: DeepseekV3ModelInner

    init(_ config: DeepseekV3Configuration) {
        _languageModel.wrappedValue = DeepseekV3ModelInner(config: config)
    }
}

public class KimiK25Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    let config: DeepseekV3Configuration
    let model: KimiK25Inner
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ args: KimiK25Configuration) {
        config = args.textConfig
        kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        model = KimiK25Inner(config)
        _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        lmHead(model.languageModel(inputs, cache: cache))
    }

    /// The name of a key of the LLaVA layout, as transformers names it now.
    private static func fromLlavaLayout(_ key: String) -> String {
        if key.hasPrefix("language_model.lm_head.") {
            return String(key.dropFirst("language_model.".count))
        }
        if key.hasPrefix("language_model.model.") {
            return "model.language_model." + key.dropFirst("language_model.model.".count)
        }
        if key.hasPrefix("vision_tower.") || key.hasPrefix("multi_modal_projector.") {
            return "model." + key
        }
        return key
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let encoders = ["vision_tower", "vision_model", "multi_modal_projector", "mm_projector"]
        var kept: [String: MLXArray] = [:]
        for (key, value) in weights {
            let name = Self.fromLlavaLayout(key)
            let bare = name.hasPrefix("model.") ? String(name.dropFirst("model.".count)) : name
            if encoders.contains(where: { bare.hasPrefix($0) }) { continue }
            kept[name] = value
        }
        return DeepseekV3Model.sanitize(
            weights: kept, args: config, prefix: "model.language_model.")
    }

    public var loraLayers: [Module] { model.languageModel.layers }
}
