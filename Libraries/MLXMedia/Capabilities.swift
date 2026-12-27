import Foundation

/// Conservative capabilities of the built-in media adapters, independent of chat UI.
public struct MediaCapabilities: Sendable, Equatable {
    public enum Task: String, Sendable {
        case chat, transcription, synthesis, diarization, denoising, voiceChat, soundGeneration
    }
    public enum Modality: String, Sendable { case text, image, audio, video }

    public let task: Task
    public let inputs: Set<Modality>
    public let outputs: Set<Modality>

    public static let videoArchitectures: Set<String> = [
        "qwen2_vl", "qwen2_5_vl", "lfm3_vl", "smolvlm",
        "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "qwen3_8", "qwen3_8_moe",
        "qwen4_moe", "qwen4_exp", "gemma4", "gemma4_unified",
    ]

    /// These processors can represent a short movie as ordered stills.
    public static let frameArchitectures: Set<String> = [
        "gemma3"
    ]

    public static func videoInput(_ architecture: String) -> Bool {
        videoArchitectures.contains(architecture) || frameArchitectures.contains(architecture)
    }

    public init(task: Task, inputs: Set<Modality>, outputs: Set<Modality>) {
        self.task = task
        self.inputs = inputs
        self.outputs = outputs
    }

    /// Inspect config.json only. This does not check the weights or load a model.
    public static func inspect(configuration: Data) throws -> Self {
        struct Config: Decodable {
            struct Audio: Decodable {
                let audio_samples_per_token: Int?
                let output_proj_dims: Int?
            }
            struct Vision: Decodable {}
            let model_type: String?
            let model_version: String?
            let n_vocab: Int?
            let n_audio_ctx: Int?
            let n_text_ctx: Int?
            let audio_config: Audio?
            let vision_config: Vision?
            let tts_model_type: String?
        }
        let config = try JSONDecoder().decode(Config.self, from: configuration)
        let whisper = config.n_vocab != nil && config.n_audio_ctx != nil && config.n_text_ctx != nil
        if config.model_type == nil, config.model_version == "DeepFilterNet3" {
            return Self(task: .denoising, inputs: [.audio], outputs: [.audio])
        }
        guard let architecture = config.model_type ?? (whisper ? "whisper" : nil) else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: [], debugDescription: "Missing model_type"))
        }
        switch architecture {
        case "sortformer":
            return Self(task: .diarization, inputs: [.audio], outputs: [.text])
        case "lfm_audio":
            return Self(task: .voiceChat, inputs: [.audio], outputs: [.text, .audio])
        case "stable_audio_3":
            return Self(task: .soundGeneration, inputs: [.text], outputs: [.audio])
        case "qwen3_asr", "whisper":
            return Self(task: .transcription, inputs: [.audio], outputs: [.text])
        case "qwen3_tts" where config.tts_model_type == "custom_voice":
            return Self(task: .synthesis, inputs: [.text], outputs: [.audio])
        default:
            var inputs: Set<Modality> = [.text]
            if config.vision_config != nil {
                inputs.insert(.image)
                if videoInput(architecture) { inputs.insert(.video) }
            }
            if config.model_type == "gemma4_unified", let audio = config.audio_config,
                (audio.audio_samples_per_token ?? 640) == 640,
                (audio.output_proj_dims ?? 640) == 640
            {
                inputs.insert(.audio)
            }
            return Self(task: .chat, inputs: inputs, outputs: [.text])
        }
    }
}
