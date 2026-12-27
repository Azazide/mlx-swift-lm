import Foundation
import Testing
@testable import MLXAudioIntegration

struct WhisperTranscriptTests {
    @Test func languageIsPerRecordingAndSeparatesTranscriptKeys() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = dir.appendingPathComponent("model")
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let cache = TranscriptCache()
        func key(_ language: String?) async throws -> TranscriptCache.Key {
            try await cache.key(clip: Data([1]), type: "wav", folder: model, scope: dir, thread: "chat", language: language)
        }
        let en = try await key("en")
        let ru = try await key("ru-RU")
        let unspecified = try await key(nil)
        #expect(try await key(" EN_us ") == en)
        #expect(try await key("ru") == ru)
        #expect(try await key(" ") == unspecified)
        await cache.save("hello", for: en)
        await cache.save("привет", for: ru)
        #expect(await cache.lookup(unspecified) == nil)
        #expect(await cache.lookup(en) == "hello")
        #expect(await cache.lookup(ru) == "привет")
    }

    @Test func punctuationAloneIsNotSpeech() throws {
        for text in ["", "  ", ".", " …?! ", "。", "؟"] {
            #expect(throws: LocalSpeech.Failure.noSpeech) {
                try SpeechRecognizer.checkedTranscript(text)
            }
        }
        for text in ["Hello.", "Привет!", "你好。", "١٢٣", " 42 "] {
            #expect(try SpeechRecognizer.checkedTranscript(text) == text)
        }
    }
}
