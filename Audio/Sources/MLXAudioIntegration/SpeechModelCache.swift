import Dispatch
import Foundation
import MLX
import MLXAudioSTT
import MLXModelCache

/// Keep one recognizer warm across recordings. The scratch directory supplied
/// to transcribe must outlive this cache. Oversized models run once without retention.
public final class SpeechModelCache: Sendable {
    let resident: SpeechResidency<SpeechRecognizer>

    public init(
        budget: Int = min(2 << 30, Int(ProcessInfo.processInfo.physicalMemory / 8)),
        idleTimeout: Duration = .seconds(60)
    ) {
        resident = SpeechResidency(budget: budget, idleTimeout: idleTimeout)
    }

    /// Release idle weights immediately. An active lease releases them on completion.
    public func unload() async {
        await resident.unload()
    }
}

private final class PressureMonitor {
    private let source = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical])

    init(_ handler: @escaping @Sendable () -> Void) {
        source.setEventHandler(handler: handler)
        source.resume()
    }

    deinit { source.cancel() }
}

/// Serialize inference, including cold starts and one-shot loads. A switched
/// checkpoint must not overlap a previous recognizer's allocations.
actor SpeechResidency<Model: Sendable> {
    private let manager: ModelManager<SpeechFingerprint, Model>
    private let idleTimeout: Duration
    private var idle: Task<Void, Never>?
    private var pressure: PressureMonitor?
    private var current: SpeechFingerprint?
    private var scope: URL?
    private var busy = false
    private var generation: UInt64 = 0

    init(budget: Int, idleTimeout: Duration) {
        manager = ModelManager(budget: budget)
        self.idleTimeout = idleTimeout
    }

    func unload() async {
        generation &+= 1
        idle?.cancel()
        idle = nil
        current = nil
        scope = nil
        await manager.unloadUnusedModels()
    }

    private func scheduleExpiry(_ model: SpeechFingerprint, epoch: UInt64) {
        let deadline = ContinuousClock.now.advanced(by: idleTimeout)
        idle = Task { [weak self] in
            while !Task.isCancelled {
                let next = min(deadline, ContinuousClock.now.advanced(by: .seconds(5)))
                do { try await Task.sleep(until: next, clock: .continuous) } catch { return }
                if next == deadline || (try? SpeechFingerprint(folder: model.folder)) != model {
                    await self?.expire(epoch)
                    return
                }
            }
        }
    }

    private func expire(_ epoch: UInt64) async {
        if !busy && generation == epoch { await unload() }
    }

    func withRecognizer<T: Sendable>(
        folder: URL, scratch: URL, expected: SpeechFingerprint?, stop: @Sendable () -> Bool,
        load: @Sendable () async throws -> Model,
        perform: @Sendable (Model) async throws -> (result: T, residentBytes: Int)
    ) async throws -> T {
        while busy {
            if stop() { throw CancellationError() }
            try await Task.sleep(for: .milliseconds(20))
        }
        if stop() || Task.isCancelled { throw CancellationError() }
        busy = true
        defer { busy = false }
        idle?.cancel()
        if pressure == nil {
            pressure = PressureMonitor { [weak self] in Task { await self?.unload() } }
        }
        do {
            let model = try SpeechFingerprint(folder: folder)
            guard expected == nil || expected == model else { throw LocalSpeech.Failure.invalidModel }
            if current != model || scope != scratch { await unload() }
            generation &+= 1
            let epoch = generation
            let budget = await manager.budget
            let output: (result: T, residentBytes: Int)
            if model.estimatedBytes <= budget && idleTimeout > .zero {
                output = try await manager.withModel(
                    model, estimatedBytes: model.estimatedBytes, load: load, perform: perform)
            } else {
                output = try await perform(load())
            }
            if stop() || Task.isCancelled { throw CancellationError() }
            guard try SpeechFingerprint(folder: folder) == model else { throw LocalSpeech.Failure.invalidModel }
            if generation == epoch && max(output.residentBytes, model.estimatedBytes) <= budget && idleTimeout > .zero {
                current = model
                scope = scratch
                scheduleExpiry(model, epoch: epoch)
            } else {
                await unload()
            }
            return output.result
        } catch {
            await unload()
            throw error
        }
    }
}

/// MLX model instances never cross the actor boundary. Keep their disposable
/// tokenizer and converted weights alive until the final lease ends.
actor SpeechRecognizer {
    enum Decoder {
        case whisper(WhisperModel)
        case qwen(Qwen3ASRModel)
    }

    let snapshot: LocalSpeech.Snapshot
    private let decoder: Decoder

    init(snapshot: LocalSpeech.Snapshot, decoder: sending Decoder) {
        self.snapshot = snapshot
        self.decoder = decoder
    }

    func recognize(_ samples: MaterializedArray, language: String? = nil) throws -> (result: String, residentBytes: Int) {
        try Task.checkCancellation()
        let text: String
        switch decoder {
        case .whisper(let model):
            // The pinned tokenizer omits the language token for nil. Set it per
            // recording so the next lease can use a different language.
            text = model.generate(
                audio: samples, generationParameters: .init(language: Self.languageCode(language), chunkDuration: 30)
            ).text
        case .qwen(let model):
            text = model.generate(audio: samples, maxTokens: 1024, chunkDuration: 30).text
        }
        return (try Self.checkedTranscript(text), snapshot.convertedBytes)
    }

    func voiceTranscript(_ pcm: [Float], language: String?, final: Bool) async throws -> String {
        try Task.checkCancellation()
        let audio = MLXArray(pcm)
        let text: String
        switch decoder {
        case .whisper(let model):
            text = model.generate(
                audio: audio, generationParameters: .init(language: Self.languageCode(language), chunkDuration: 30)
            ).text
        case .qwen(let model):
            var result = ""
            for try await event in model.generateStream(
                audio: audio, maxTokens: final ? 1024 : 192, chunkDuration: 30)
            {
                try Task.checkCancellation()
                if case .result(let output) = event { result = output.text }
            }
            text = result
        }
        try Task.checkCancellation()
        return (try? Self.checkedTranscript(text)) ?? ""
    }

    static func languageCode(_ language: String?) -> String? {
        guard let tag = language?.trimmingCharacters(in: .whitespacesAndNewlines) else { return nil }
        let code = tag.prefix { $0 != "-" && $0 != "_" }
        return code.isEmpty ? nil : code.lowercased()
    }

    /// A punctuation-only hypothesis must never become a message or enter the transcript cache.
    static func checkedTranscript(_ text: String) throws -> String {
        guard text.contains(where: { $0.isLetter || $0.isNumber }) else {
            throw LocalSpeech.Failure.noSpeech
        }
        return text
    }
}
