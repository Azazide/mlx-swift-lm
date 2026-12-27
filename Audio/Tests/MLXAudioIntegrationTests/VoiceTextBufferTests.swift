import Foundation
import Testing

@testable import MLXAudioIntegration

struct VoiceTextBufferTests {
    @Test func firstSentenceAndTailAreEmittedOnce() {
        var buffer = VoiceTextBuffer()
        #expect(buffer.append("First") == [])
        #expect(buffer.append(" sentence.") == ["First sentence."])
        #expect(buffer.append(" Дальше! Еще? Хвост") == ["Дальше!", "Еще?"])
        #expect(buffer.finish() == ["Хвост"])
        #expect(buffer.finish().isEmpty)
    }

    @Test func fragmentedDecimalsAndAbbreviations() {
        var buffer = VoiceTextBuffer()
        #expect(buffer.append("Dr.") == [])
        #expect(buffer.append(" Smith measured 3.") == [])
        #expect(buffer.append("14 m today.") == ["Dr. Smith measured 3.14 m today."])
        #expect(buffer.append("В г. Москве, т.е. здесь.") == ["В г. Москве, т.е. здесь."])
        #expect(buffer.append("See example.org.") == ["See example.org."])
        #expect(buffer.append("Number 12.") == [])
        #expect(buffer.finish() == ["Number 12."])
    }

    @Test func skipsSplitFencesAndUnclosedCode() {
        for fence in ["```", "~~~"] {
            let text =
                "Before\n" + fence + "swift\nprint(42).\n" + fence + "\nAfter!\n" + fence
                + "hidden."
            var buffer = VoiceTextBuffer()
            let output = text.flatMap { buffer.append(String($0)) } + buffer.finish()
            #expect(output == ["Before", "After!"])
        }
    }

    @Test func boundsPhrasesWithoutLosingScalars() {
        let input = String(repeating: "e\u{301}\u{1F469}\u{200D}\u{1F4BB}中", count: 280)
        var buffer = VoiceTextBuffer()
        let early = input.unicodeScalars.flatMap { buffer.append(String($0)) }
        #expect(!early.isEmpty)
        let result = early + buffer.finish()
        #expect(result.joined().utf8.elementsEqual(input.utf8))
        #expect(result.allSatisfy { $0.count <= 600 && $0.utf8.count <= 2400 })
        let huge = "a" + String(repeating: "\u{301}", count: 1300)
        let pieces = buffer.append(huge) + buffer.finish()
        #expect(pieces.joined().utf8.elementsEqual(huge.utf8))
        #expect(pieces.allSatisfy { $0.utf8.count <= 2400 })
    }

    @Test func interruptWhileWaitingForText() async throws {
        let session = VoiceSession(tts: FileManager.default.temporaryDirectory)
        do {
            try await session.speakStream(
                next: {
                    await session.interrupt()
                    return "Discard me."
                }, onChunk: { _, _ in Issue.record("Unexpected audio") })
            Issue.record("Expected interruption")
        } catch is CancellationError {}
        #expect(await session.state == .idle)
    }

    @Test func cancelledWarmUpStaysIdle() async throws {
        let session = VoiceSession(tts: FileManager.default.temporaryDirectory)
        let cancelled = await Task {
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                try await session.prepareSpeech(warmUp: true)
            } catch is CancellationError {
                return true
            } catch {}
            return false
        }.value
        #expect(cancelled)
        #expect(await session.state == .idle)
    }

    @Test func emptyStreamAndFailedPreparationStayIdle() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let session = VoiceSession(tts: url)
        try await session.speakStream(next: { nil }) { _, _ in Issue.record("Unexpected audio") }
        #expect(await session.state == .idle)
        await #expect(throws: (any Error).self) { try await session.prepareSpeech() }
        #expect(await session.state == .idle)
    }
}
