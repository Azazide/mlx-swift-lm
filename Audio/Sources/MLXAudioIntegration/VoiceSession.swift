import Foundation
import MLX
import MLXAudioTTS

/// A local, half-duplex conversation. Supply fixed checkpoint directories and
/// an existing, private scratch directory that lives until unload(). Serially
/// await append/finish/speak. Use interrupt() for barge-in from another task.
/// Weights are pinned for this session. Call unload() before replacing files.
public actor VoiceSession {
    public enum State: Sendable, Equatable { case idle, listening, recognizing, speaking }
    public private(set) var state: State = .idle

    private let asr: URL?
    private let tts: URL?
    private let scratch: URL
    private let interval: Int
    private var recognizer: SpeechRecognizer?
    private var synthesizer: Synthesizer?
    private var samples = [Float]()
    private var lastDecode = 0
    private var pace = 0
    private var start = 0
    private var prefix = ""
    private var previous = ""
    private var epoch: UInt64 = 0
    private var cancel: (@Sendable () -> Void)?

    /// partialInterval is in seconds, clamped to 0.5...5.
    public init(
        asr: URL? = nil, tts: URL? = nil, scratch: URL = FileManager.default.temporaryDirectory,
        partialInterval: Double = 1.0
    ) {
        self.asr = asr
        self.tts = tts
        self.scratch = scratch
        interval = Int(16_000 * (partialInterval.isFinite ? min(5, max(0.5, partialInterval)) : 1))
    }

    /// Append normalized mono 16 kHz PCM. A non-nil hypothesis replaces the
    /// entire provisional transcript. A recording is limited to sixty seconds.
    public func append(_ samples: [Float], language: String? = nil) async throws -> String? {
        try Task.checkCancellation()
        guard asr != nil, cancel == nil, state == .idle || state == .listening else {
            throw LocalSpeech.Failure.invalidInput
        }
        guard samples.count <= 960_000 - self.samples.count else {
            throw LocalSpeech.Failure.audioTooLong
        }
        guard samples.allSatisfy({ $0.isFinite }) else { throw LocalSpeech.Failure.invalidAudio }
        guard !samples.isEmpty else { return nil }
        self.samples += samples
        state = .listening
        guard self.samples.count - lastDecode >= max(interval, pace) else { return nil }
        lastDecode = self.samples.count
        let began = ContinuousClock.now
        let text = try await hypothesis(final: false, language: language)
        // If the decoder cannot keep up, coalesce partials rather than
        // queueing a new decode for every second of captured audio.
        let elapsed = began.duration(to: .now).components
        let seconds = Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
        pace = Int(min(5, seconds * 1.2) * 16_000)
        guard !text.isEmpty, text != previous else { return nil }
        previous = text
        return text
    }

    /// Re-decode the full recording, including any partial window boundaries.
    public func finish(language: String? = nil) async throws -> String {
        try Task.checkCancellation()
        guard state == .listening else { throw LocalSpeech.Failure.invalidInput }
        let text = try await hypothesis(final: true, language: language)
        return try SpeechRecognizer.checkedTranscript(text)
    }

    private func hypothesis(final: Bool, language: String?) async throws -> String {
        guard let asr else { throw LocalSpeech.Failure.invalidInput }
        let pcm = final ? samples : Array(samples[start...])
        if !pcm.contains(where: { $0 != 0 }) {
            if final { reset() }
            return ""
        }
        state = .recognizing
        let (model, result) = try await run { [recognizer, scratch] in
            let model: SpeechRecognizer
            if let recognizer {
                model = recognizer
            } else {
                model = try await LocalSpeech.loadRecognizer(asr, scratch: scratch)
            }
            let text = try await model.voiceTranscript(pcm, language: language, final: final)
            return (model, text)
        }
        recognizer = model
        if final {
            reset()
            return result
        }
        state = .listening
        let text = [prefix, result].filter { !$0.isEmpty }.joined(separator: " ")
        // Prefer committing a partial at a pause. Bound repeated work even
        // during uninterrupted dictation. Only the final pass is authoritative.
        if pcm.count >= 12 * 16_000
            || pcm.count >= 8 * 16_000 && pcm.suffix(3200).allSatisfy({ abs($0) < 0.01 })
        {
            start = samples.count
            prefix = text
        }
        return text
    }

    private struct Synthesizer: Sendable {
        let snapshot: LocalSpeech.Snapshot
        let model: Qwen3TTSModel

        static func load(_ folder: URL, scratch: URL) async throws -> Self {
            let (snapshot, model) = try await LocalSpeech.loadVoice(folder, scratch: scratch)
            return Self(snapshot: snapshot, model: model)
        }

        func primeDecoder() async throws {
            try Task.checkCancellation()
            var parameters = model.defaultGenerationParameters
            parameters.maxTokens = 4
            let stream = model.generateStream(
                text: "OK.", voice: "Vivian", refAudio: nil, refText: nil, language: "Auto",
                generationParameters: parameters, streamingInterval: 0.32)
            // Qwen3 emits 1,920 samples per codec frame at 24 kHz.
            let limit = 4 * 1920
            var remaining = limit
            for try await event in stream {
                try Task.checkCancellation()
                guard case .audio(let audio) = event else { continue }
                guard audio.size > 0, audio.size <= remaining,
                    audio.asArray(Float.self).allSatisfy({ $0.isFinite })
                else { throw LocalSpeech.Failure.invalidOutput }
                remaining -= audio.size
            }
            try Task.checkCancellation()
            guard remaining < limit else { throw LocalSpeech.Failure.invalidOutput }
        }
    }

    /// Load the voice while another task generates the reply. The session
    /// stays idle. Await completion before calling speak or speakStream.
    /// With warmUp enabled, a cold load also primes the decoder with up to
    /// four codec frames. No audio is delivered. Interrupting discards the load.
    public func prepareSpeech(warmUp: Bool = false) async throws {
        guard let tts, state == .idle, cancel == nil else { throw LocalSpeech.Failure.invalidInput }
        try Task.checkCancellation()
        if synthesizer != nil { return }
        synthesizer = try await run { [scratch] in
            let loaded = try await Synthesizer.load(tts, scratch: scratch)
            if warmUp { try await loaded.primeDecoder() }
            return loaded
        }
    }

    /// Read append-only text deltas until next returns nil. A completed
    /// phrase is synthesized before pulling another delta. Both callbacks
    /// must cooperate with cancellation, including when waiting for data.
    ///
    ///     try await session.prepareSpeech()
    ///     try await session.speakStream(next: { try await reply.nextDelta() }) { pcm, rate in
    ///         try await player.enqueue(pcm, sampleRate: rate)
    ///     }
    ///
    /// Call interrupt() from another task to discard buffered text.
    public func speakStream(
        voice: String = "Vivian", language: String = "Auto",
        next: @escaping @Sendable () async throws -> String?,
        onChunk: @escaping @Sendable ([Float], Int) async throws -> Void
    ) async throws {
        guard let tts, state == .idle, cancel == nil else { throw LocalSpeech.Failure.invalidInput }
        try Task.checkCancellation()
        state = .speaking
        var buffer = VoiceTextBuffer()
        while true {
            let delta = try await run(next)
            let phrases = delta.map { buffer.append($0) } ?? buffer.finish()
            for phrase in phrases {
                try await play(phrase, tts: tts, voice: voice, language: language, onChunk: onChunk)
            }
            if delta == nil { break }
        }
        state = .idle
    }

    /// Emit successive, non-overlapping mono PCM chunks and their sample
    /// rate. The callback can throw to abort. No WAV header is included.
    public func speak(
        _ text: String, voice: String = "Vivian", language: String = "Auto",
        onChunk: @escaping @Sendable ([Float], Int) async throws -> Void
    ) async throws {
        guard let tts, state == .idle, cancel == nil, text.count <= 600,
            !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { throw LocalSpeech.Failure.invalidInput }
        try Task.checkCancellation()
        state = .speaking
        try await play(text, tts: tts, voice: voice, language: language, onChunk: onChunk)
        state = .idle
    }

    private func play(
        _ text: String, tts: URL, voice: String, language: String,
        onChunk: @escaping @Sendable ([Float], Int) async throws -> Void
    ) async throws {
        synthesizer = try await run { [synthesizer, scratch] in
            let loaded: Synthesizer
            if let synthesizer {
                loaded = synthesizer
            } else {
                loaded = try await Synthesizer.load(tts, scratch: scratch)
            }
            try Task.checkCancellation()
            let model = loaded.model
            let stream = model.generateStream(
                text: text, voice: voice, refAudio: nil, refText: nil, language: language,
                generationParameters: model.defaultGenerationParameters, streamingInterval: 0.32)
            var emitted = false
            for try await event in stream {
                try Task.checkCancellation()
                guard case .audio(let audio) = event else { continue }
                let chunk = audio.asArray(Float.self)
                guard !chunk.isEmpty, chunk.allSatisfy({ $0.isFinite }), model.sampleRate > 0 else {
                    throw LocalSpeech.Failure.invalidOutput
                }
                try await onChunk(chunk, model.sampleRate)
                emitted = true
            }
            try Task.checkCancellation()
            guard emitted else { throw LocalSpeech.Failure.invalidOutput }
            return loaded
        }
    }

    private func run<T: Sendable>(
        _ work: @escaping @Sendable () async throws -> T
    ) async throws -> T {
        let turn = epoch
        let task = Task {
            try Task.checkCancellation()
            return try await work()
        }
        cancel = { task.cancel() }
        do {
            let value = try await withTaskCancellationHandler {
                try await task.value
            } onCancel: {
                task.cancel()
            }
            guard turn == epoch, !Task.isCancelled else { throw CancellationError() }
            cancel = nil
            return value
        } catch {
            if turn != epoch { throw CancellationError() }
            interrupt()
            throw error
        }
    }

    private func reset() {
        samples = []
        start = 0
        lastDecode = 0
        pace = 0
        prefix = ""
        previous = ""
        state = .idle
    }

    /// Discard the recording and cancel active generation. A cancelled
    /// decoder may still be unwinding in the dependency, so retire that
    /// instance rather than sharing its mutable state with the next turn.
    public func interrupt() {
        epoch &+= 1
        cancel?()
        cancel = nil
        if state == .speaking { synthesizer = nil }
        if state == .recognizing { recognizer = nil }
        reset()
    }

    public func unload() {
        interrupt()
        recognizer = nil
        synthesizer = nil
    }
}
