import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTS
import MLXAudioTTS
import MLXAudioVAD

/// Mono PCM. Output rate depends on the model.
public struct GeneratedAudio: Sendable {
    public let samples: [Float]
    public let sampleRate: Int

    init(_ audio: MLXArray, rate: Int) throws {
        try Task.checkCancellation()
        guard audio.ndim == 1 else { throw LocalSpeech.Failure.invalidOutput }
        try self.init(samples: audio.asArray(Float.self), rate: rate)
    }

    init(samples pcm: [Float], rate: Int) throws {
        guard rate > 0, !pcm.isEmpty, pcm.allSatisfy({ $0.isFinite }) else {
            throw LocalSpeech.Failure.invalidOutput
        }
        samples = pcm
        sampleRate = rate
    }

    public func writeWAV(to url: URL) throws {
        guard url.isFileURL else { throw LocalSpeech.Failure.invalidOutput }
        let fm = FileManager.default
        // The destination directory may be the only writable location in a sandbox.
        let work = url.deletingLastPathComponent().appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: work, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? fm.removeItem(at: work) }
        let tmp = work.appendingPathComponent("sound.wav")
        try AudioUtils.writeWavFile(samples: samples, sampleRate: sampleRate, fileURL: tmp)
        try fm.copyItem(at: tmp, to: url)
    }
}

extension LocalSpeech {
    public static func sound(
        _ prompt: String, model folder: URL, seconds: Double = 10, steps: Int = 8,
        seed: UInt64 = .random(in: 0...UInt64(UInt32.max))
    ) async throws -> GeneratedAudio {
        guard folder.isFileURL, (1...30).contains(seconds), (1...50).contains(steps),
            !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, prompt.count <= 600
        else { throw Failure.invalidInput }
        try Task.checkCancellation()
        let model = try await StableAudio3Model.fromModelDirectory(folder)
        try Task.checkCancellation()
        let audio = try model.generate(text: prompt, options: .init(duration: seconds, steps: steps, seed: seed))
        // Stable Audio returns [frames, channels]. Downmix before writing mono PCM.
        guard audio.ndim == 2, audio.dim(1) == 2 else { throw Failure.invalidOutput }
        return try GeneratedAudio(audio.mean(axis: 1), rate: model.sampleRate)
    }

    public static func speakers(_ file: URL, model folder: URL) async throws -> [DiarizationSegment] {
        guard folder.isFileURL else { throw Failure.invalidInput }
        try Task.checkCancellation()
        let pcm = try speechSamples(file)
        let model = try SortformerModel.fromModelDirectory(folder)
        let result = try await model.generate(audio: pcm)
        try Task.checkCancellation()
        return result.segments
    }

    static func denoiseSamples(_ file: URL, rate: Int) throws -> [Float] {
        guard file.isFileURL, (8000 ... 48000).contains(rate) else { throw Failure.invalidInput }
        try validateSpeechFile(file)
        let (sourceRate, audio) = try loadAudioArray(from: file)
        var samples = audio.asArray(Float.self)
        try repairCrackle(&samples, rate: sourceRate)
        try repairClicks(&samples)
        try repairSpreadClicks(&samples, rate: sourceRate)
        let pcm = try resampleAudio(samples, from: sourceRate, to: rate)
        guard !pcm.isEmpty, pcm.allSatisfy({ $0.isFinite }) else { throw Failure.invalidAudio }
        return pcm
    }

    public static func denoise(_ file: URL, model folder: URL) throws -> GeneratedAudio {
        guard folder.isFileURL, file.isFileURL else { throw Failure.invalidInput }
        try Task.checkCancellation()
        let model = try DeepFilterNetModel.fromLocal(folder)
        let pcm = try denoiseSamples(file, rate: model.sampleRate)
        let enhanced = try model.enhance(MLXArray(pcm))
        guard enhanced.ndim == 1 else { throw Failure.invalidOutput }
        var samples = enhanced.asArray(Float.self)
        try preserveSpeech(pcm, filtered: &samples, rate: model.sampleRate)
        return try GeneratedAudio(samples: samples, rate: model.sampleRate)
    }

    /// Speaker numbers start at one. Overlapping segments retain their original timestamps.
    public static func speakerTimeline(_ segments: [DiarizationSegment]) throws -> String {
        guard !segments.isEmpty else { throw Failure.noSpeech }
        var rows = ["start_seconds\tend_seconds\tspeaker"]
        let locale = Locale(identifier: "en_US_POSIX")
        for segment in segments {
            guard segment.start.isFinite, segment.end.isFinite, segment.start >= 0,
                segment.end >= segment.start, (0..<Int.max).contains(segment.speaker)
            else { throw Failure.invalidOutput }
            rows.append(
                String(format: "%.3f\t%.3f\t", locale: locale, segment.start, segment.end)
                    + String(segment.speaker + 1))
        }
        return rows.joined(separator: "\n") + "\n"
    }

    /// One optional previous exchange for a follow-up. Each question is limited to 30 seconds.
    public struct VoiceTurn: Sendable {
        public let recording: URL
        public let response: String

        public init(recording: URL, response: String) {
            self.recording = recording
            self.response = response
        }
    }

    static func voiceSamples(_ url: URL) throws -> MLXArray {
        let pcm = try speechSamples(url)
        guard pcm.size <= 480_000 else { throw Failure.audioTooLong }
        guard pcm.size >= 1600 else { throw Failure.invalidAudio }
        let peak = pcm.abs(stream: .cpu).max(stream: .cpu).item(Float.self)
        guard peak.isFinite else { throw Failure.invalidAudio }
        guard peak > 0 else { throw Failure.noSpeech }
        return pcm
    }

    public static func reply(
        to file: URL, model folder: URL, previous: VoiceTurn? = nil, maximumTokens: Int = 1024
    ) async throws -> (text: String, speech: GeneratedAudio) {
        guard folder.isFileURL, (1...2048).contains(maximumTokens) else { throw Failure.invalidInput }
        try Task.checkCancellation()
        let pcm = try voiceSamples(file)
        let prior = try previous.map { try voiceSamples($0.recording) }
        if let previous {
            guard !previous.response.isEmpty, previous.response.utf8.count <= 8192,
                !previous.response.contains("<|")
            else { throw Failure.invalidInput }
        }
        let model = try await LFM2AudioModel.fromModelDirectory(folder)
        guard let processor = model.processor else { throw Failure.invalidModel }
        let chat = ChatState(processor: processor)
        chat.newTurn(role: "system")
        chat.addText("Respond with interleaved text and speech audio.")
        chat.endTurn()
        if let prior, let previous {
            chat.newTurn(role: "user")
            chat.addAudio(prior, sampleRate: 16000)
            chat.endTurn()
            chat.newTurn(role: "assistant")
            chat.addText(previous.response)
            chat.endTurn()
        }
        chat.newTurn(role: "user")
        chat.addAudio(pcm, sampleRate: 16000)
        chat.endTurn()
        chat.newTurn(role: "assistant")
        var words = [Int]()
        var codes = [MLXArray]()
        for try await (token, mode) in model.generateInterleaved(
            textTokens: chat.getTextTokens(), audioFeatures: chat.getAudioFeatures(),
            modalities: chat.getModalities(), config: .init(maxNewTokens: maximumTokens)
        ) {
            try Task.checkCancellation()
            if mode == .text {
                let id = token.item(Int.self)
                if id != lfmTextEndToken { words.append(id) }
            } else if mode == .audioOut, token[0].item(Int.self) != lfmAudioEOSToken {
                codes.append(token)
            }
        }
        guard !codes.isEmpty else { throw Failure.noSpeech }
        let decoder = try LFM2AudioDetokenizer.fromPretrained(modelPath: folder)
        let input = stacked(codes, axis: 0).transposed(1, 0).expandedDimensions(axis: 0)
        return (processor.decodeText(words), try GeneratedAudio(decoder(input)[0], rate: 24000))
    }
}
