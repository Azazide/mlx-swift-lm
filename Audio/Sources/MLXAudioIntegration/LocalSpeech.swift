import AVFoundation
import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT
import MLXAudioTTS

/// Offline adapters. The caller supplies an existing local checkpoint and a writable scratch directory.
public enum LocalSpeech {
    public enum Failure: Error {
        case invalidModel, invalidInput, invalidAudio, audioTooLong, noSpeech, invalidOutput
    }

    final class Snapshot: Sendable {
        let view: URL
        let convertedBytes: Int

        init(view: URL, convertedBytes: Int) {
            self.view = view
            self.convertedBytes = convertedBytes
        }

        deinit { try? FileManager.default.removeItem(at: view) }
    }

    static func snapshot(
        _ source: URL, scratch: URL, subdirectories: [String],
        allowWhisper: Bool = false, stop: @Sendable () -> Bool = { false }
    ) throws -> Snapshot {
        guard source.isFileURL, scratch.isFileURL else { throw Failure.invalidModel }
        try Task.checkCancellation()
        let manager = FileManager.default
        // The library generates a tokenizer and can clear a malformed cache. Only give it
        // a disposable view, never the original checkpoint.
        let view = scratch.appendingPathComponent(UUID().uuidString)
        try manager.createDirectory(
            at: view, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        var complete = false
        var convertedBytes = 0
        defer { if !complete { try? manager.removeItem(at: view) } }
        for sub in subdirectories {
            if stop() || Task.isCancelled { throw CancellationError() }
            let dir = source.appendingPathComponent(sub)
            let target = view.appendingPathComponent(sub)
            if !sub.isEmpty {
                try manager.createDirectory(at: target, withIntermediateDirectories: false)
            }
            guard
                try dir.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]).isDirectory
                    == true,
                try dir.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink != true
            else { throw Failure.invalidModel }
            let files = try manager.contentsOfDirectory(
                at: dir, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
            let archives = files.filter { ["weights.npz", "model.npz"].contains($0.lastPathComponent) }
            let tensors = files.contains { $0.pathExtension == "safetensors" }
            if allowWhisper, let archive = archives.first {
                guard !tensors, archives.count == 1,
                    !files.contains(where: { $0.lastPathComponent.hasSuffix(".safetensors.index.json") }),
                    try archive.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true,
                    try archive.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink != true,
                    whisperTokenizer(for: source) != nil
                else { throw Failure.invalidModel }
                try WhisperNPZ.convert(
                    archive, config: Data(contentsOf: dir.appendingPathComponent("config.json")),
                    to: target.appendingPathComponent("weights.safetensors"), stop: stop)
                let attrs = try manager.attributesOfItem(atPath: target.appendingPathComponent("weights.safetensors").path)
                guard let size = (attrs[.size] as? NSNumber)?.intValue, size > 0 else { throw Failure.invalidModel }
                convertedBytes = size + size / 4 + (32 << 20)
            } else if !tensors { throw Failure.invalidModel }
            for file in files where ["json", "txt", "safetensors"].contains(file.pathExtension) {
                let info = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
                guard info.isRegularFile == true, info.isSymbolicLink != true else {
                    throw Failure.invalidModel
                }
                try manager.createSymbolicLink(
                    at: target.appendingPathComponent(file.lastPathComponent),
                    withDestinationURL: file)
            }
        }
        complete = true
        return Snapshot(view: view, convertedBytes: convertedBytes)
    }

    static func validateSpeechFile(_ file: URL) throws {
        let audio = try AVAudioFile(forReading: file)
        let format = audio.processingFormat
        guard audio.length > 0, format.channelCount <= 2, format.sampleRate >= 8000,
            format.sampleRate <= 48000
        else { throw Failure.invalidAudio }
        guard Double(audio.length) <= format.sampleRate * 300 else { throw Failure.audioTooLong }
    }

    public static func speechSamples(_ file: URL, rate: Int = 16000) throws -> MLXArray {
        guard file.isFileURL, (8000...48000).contains(rate) else { throw Failure.invalidInput }
        try validateSpeechFile(file)
        return try loadAudioArray(from: file, sampleRate: rate).1
    }

    /// Pass the spoken language for multilingual Whisper recordings. Qwen3-ASR detects it independently.
    public static func transcribe(
        _ file: URL, model folder: URL, scratch: URL = FileManager.default.temporaryDirectory,
        cache: SpeechModelCache? = nil, key: TranscriptCache.Key? = nil, language: String? = nil,
        stop: @Sendable () -> Bool = { false }
    ) async throws -> String {
        if stop() || Task.isCancelled { throw CancellationError() }
        let samples = try speechSamples(file)
        return try await transcribe(
            samples: samples, model: folder, scratch: scratch, cache: cache, key: key, language: language, stop: stop)
    }

    /// Prepared PCM can come directly from a movie without writing a temporary WAV.
    public static func transcribe(
        samples: MLXArray, model folder: URL, scratch: URL = FileManager.default.temporaryDirectory,
        cache: SpeechModelCache? = nil, key: TranscriptCache.Key? = nil, language: String? = nil,
        stop: @Sendable () -> Bool = { false }
    ) async throws -> String {
        if stop() || Task.isCancelled { throw CancellationError() }
        guard samples.ndim == 1, samples.size > 0 else { throw Failure.invalidAudio }
        guard samples.size <= 4_800_000 else { throw Failure.audioTooLong }
        // ASR can invent words on digital silence. Keep quiet, nonzero recordings.
        let peak = samples.abs(stream: .cpu).max(stream: .cpu).item(Float.self)
        guard peak.isFinite else { throw Failure.invalidAudio }
        guard peak > 0 else { throw Failure.noSpeech }
        let pcm = samples.materialized()
        let models = cache ?? SpeechModelCache(budget: 0)
        return try await models.resident.withRecognizer(
            folder: folder, scratch: scratch, expected: key?.model, stop: stop,
            load: {
                try await loadRecognizer(folder, scratch: scratch, stop: stop)
            },
            perform: { recognizer in
                if stop() || Task.isCancelled { throw CancellationError() }
                return try await recognizer.recognize(pcm, language: language)
            })
    }

    static func loadRecognizer(
        _ folder: URL, scratch: URL, stop: @Sendable () -> Bool = { false }
    ) async throws -> SpeechRecognizer {
        let snapshot = try Self.snapshot(
            folder, scratch: scratch, subdirectories: [""], allowWhisper: true, stop: stop)
        let view = snapshot.view
        if stop() || Task.isCancelled { throw CancellationError() }
        let config = try JSONSerialization.jsonObject(
            with: Data(contentsOf: view.appendingPathComponent("config.json"))) as? [String: Any]
        let decoder: SpeechRecognizer.Decoder
        switch config?["model_type"] as? String {
        case "whisper", nil:
            try prepareWhisper(folder, in: view)
            decoder = .whisper(try await WhisperModel.fromDirectory(view))
        case "qwen3_asr":
            try prepareQwenTokenizer(folder, in: view)
            if stop() || Task.isCancelled { throw CancellationError() }
            decoder = .qwen(try await Qwen3ASRModel.fromModelDirectory(view))
        default: throw Failure.invalidModel
        }
        return SpeechRecognizer(snapshot: snapshot, decoder: decoder)
    }

    static func loadVoice(_ source: URL, scratch: URL) async throws -> (Snapshot, Qwen3TTSModel) {
        let snapshot = try Self.snapshot(source, scratch: scratch, subdirectories: ["", "speech_tokenizer"])
        let view = snapshot.view
        let config =
            try JSONSerialization.jsonObject(
                with: Data(contentsOf: view.appendingPathComponent("config.json")))
            as? [String: Any]
        guard config?["tts_model_type"] as? String == "custom_voice" else {
            throw Failure.invalidModel
        }
        if ["vocab.json", "merges.txt", "tokenizer_config.json"].allSatisfy({
            FileManager.default.fileExists(atPath: view.appendingPathComponent($0).path)
        }) {
            try prepareQwenTokenizer(source, in: view, profile: .tts)
        }
        try Task.checkCancellation()
        let model = try await Qwen3TTSModel.fromModelDirectory(view)
        return (snapshot, model)
    }

    public static func synthesize(
        _ text: String, model source: URL, to output: URL, voice: String = "Vivian",
        language: String = "Auto", scratch: URL = FileManager.default.temporaryDirectory
    ) async throws {
        guard output.isFileURL, text.count <= 600,
            !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { throw Failure.invalidInput }
        let (snapshot, model) = try await loadVoice(source, scratch: scratch)
        defer { withExtendedLifetime(snapshot) {} }
        let view = snapshot.view
        let audio = try await model.generate(
            text: text, voice: voice, refAudio: nil, refText: nil, language: language,
            generationParameters: model.defaultGenerationParameters)
        let samples = audio.asArray(Float.self)
        guard !samples.isEmpty, samples.allSatisfy({ $0.isFinite }) else {
            throw Failure.invalidOutput
        }
        let wav = view.appendingPathComponent("speech.wav")
        try AudioUtils.writeWavFile(
            samples: samples, sampleRate: model.sampleRate, fileURL: wav)
        try Task.checkCancellation()
        try FileManager.default.copyItem(at: wav, to: output)
    }
}
