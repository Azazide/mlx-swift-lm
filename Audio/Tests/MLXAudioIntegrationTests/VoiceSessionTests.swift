import Foundation
import Testing

@testable import MLXAudioIntegration

struct VoiceSessionTests {
    @Test func silentTurnsDoNotLoadWeightsOrLeakIntoTheNextRecording() async throws {
        let session = VoiceSession(
            asr: FileManager.default.temporaryDirectory, partialInterval: 0.5)
        let empty = try await session.append([])
        #expect(empty == nil)
        #expect(await session.state == .idle)
        for _ in 0 ..< 2 {
            let partial = try await session.append([Float](repeating: 0, count: 16_000))
            #expect(partial == nil)
            #expect(await session.state == .listening)
            await #expect(throws: LocalSpeech.Failure.noSpeech) {
                try await session.finish()
            }
            #expect(await session.state == .idle)
        }
    }

    @Test func interruptionClearsPCMAndRejectsOverlappingSpeech() async throws {
        let root = FileManager.default.temporaryDirectory
        let session = VoiceSession(asr: root, tts: root)
        _ = try await session.append([0.2])
        await #expect(throws: LocalSpeech.Failure.invalidInput) {
            try await session.speak("hello") { _, _ in Issue.record("Unexpected speech") }
        }
        #expect(await session.state == .listening)
        await session.interrupt()
        #expect(await session.state == .idle)
        _ = try await session.append([0])
        await #expect(throws: LocalSpeech.Failure.noSpeech) {
            try await session.finish()
        }
        await session.unload()
        #expect(await session.state == .idle)
    }

    @Test func validatesBoundsBeforeLoadingModels() async throws {
        let root = FileManager.default.temporaryDirectory
        let session = VoiceSession(asr: root, tts: root, partialInterval: .nan)
        await #expect(throws: LocalSpeech.Failure.invalidAudio) {
            try await session.append([.nan])
        }
        await #expect(throws: LocalSpeech.Failure.invalidInput) {
            try await session.speak(String(repeating: "a", count: 601)) { _, _ in }
        }
        _ = try await session.append([Float](repeating: 0, count: 960_000))
        await #expect(throws: LocalSpeech.Failure.audioTooLong) {
            try await session.append([0])
        }
        await session.unload()
        #expect(await session.state == .idle)
    }

    @Test func failedLoadReturnsToIdle() async throws {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        let session = VoiceSession(asr: missing, tts: missing)
        _ = try await session.append([0.1])
        await #expect(throws: (any Error).self) { try await session.finish() }
        #expect(await session.state == .idle)
        await #expect(throws: (any Error).self) { try await session.speak("Hi") { _, _ in } }
        #expect(await session.state == .idle)
    }
}
