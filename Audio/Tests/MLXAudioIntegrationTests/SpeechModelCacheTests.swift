import Foundation
@testable import MLXAudioIntegration
import Testing

struct SpeechModelCacheTests {
    private struct Fixture: Sendable {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        var folder: URL { root.appendingPathComponent("model") }
        var revision: URL { root.appendingPathComponent(".revision") }
        var scratch: URL { root.appendingPathComponent("scratch") }
        let cache: SpeechResidency<LocalSpeech.Snapshot>

        init(budget: Int = 64 << 20, idle: Duration = .seconds(60)) throws {
            cache = SpeechResidency(budget: budget, idleTimeout: idle)
            for dir in [folder, scratch] {
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            }
            try Data(#"{"model_type":"qwen3_asr"}"#.utf8).write(to: folder.appendingPathComponent("config.json"))
            try Data([1]).write(to: folder.appendingPathComponent("weights.safetensors"))
            try Data([1]).write(to: revision)
        }

        func use(
            expected: SpeechFingerprint? = nil, bytes: Int = 0, stop: @Sendable () -> Bool = { false }
        ) async throws -> URL {
            try await cache.withRecognizer(
                folder: folder, scratch: scratch, expected: expected, stop: stop,
                load: { try LocalSpeech.snapshot(folder, scratch: scratch, subdirectories: [""]) },
                perform: { snapshot in (snapshot.view, bytes) })
        }

        func clean() { try? FileManager.default.removeItem(at: root) }
    }

    @Test func qwenTokenizerStaysInTheSnapshot() throws {
        let f = try Fixture()
        defer { f.clean() }
        let fm = FileManager.default
        let config = #"{"added_tokens_decoder":{"10":{"content":"<end>","special":true},"2":{"content":"<a>"}}}"#
        try Data(config.utf8).write(to: f.folder.appendingPathComponent("tokenizer_config.json"))
        try Data(#"{"a":0,"b":1,"\u00e9":2,"e\u0301":3}"#.utf8).write(to: f.folder.appendingPathComponent("vocab.json"))
        try Data("#version: 0.2\na b\n".utf8).write(to: f.folder.appendingPathComponent("merges.txt"))
        let original = f.folder.appendingPathComponent("tokenizer.json")
        let snapshot = try LocalSpeech.snapshot(f.folder, scratch: f.scratch, subdirectories: [""])
        defer { withExtendedLifetime(snapshot) {} }
        let output = snapshot.view.appendingPathComponent("tokenizer.json")
        try LocalSpeech.prepareQwenTokenizer(f.folder, in: snapshot.view)
        #expect(!fm.fileExists(atPath: original.path))
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: output)) as? NSDictionary
        let tokens = try #require(json?["added_tokens"] as? [[String: Any]])
        #expect(tokens.compactMap { $0["id"] as? Int } == [2, 10])
        #expect(tokens[1]["special"] as? Bool == true)
        let model = try #require(json?["model"] as? NSDictionary)
        #expect(model["merges"] as? [String] == ["a b"])
        let vocab = try #require(model["vocab"] as? NSDictionary)
        #expect(vocab.count == 4)
        #expect(vocab["\u{e9}"] as? Int == 2)
        #expect(vocab["e\u{301}"] as? Int == 3)

        try fm.removeItem(at: output)
        try fm.createSymbolicLink(at: output, withDestinationURL: f.revision)
        #expect(throws: (any Error).self) {
            try LocalSpeech.prepareQwenTokenizer(f.folder, in: snapshot.view)
        }
        #expect(try Data(contentsOf: f.revision) == Data([1]))
        try Data("existing".utf8).write(to: original)
        let supplied = try LocalSpeech.snapshot(f.folder, scratch: f.scratch, subdirectories: [""])
        #expect(throws: Never.self) { try LocalSpeech.prepareQwenTokenizer(f.folder, in: supplied.view) }
        #expect(try Data(contentsOf: original) == Data("existing".utf8))
    }

    @Test func qwenVoiceAndRecognitionUseDifferentTokenRules() throws {
        let f = try Fixture()
        defer { f.clean() }
        let config =
            #"{"added_tokens_decoder":{"2":{"content":"x"},"3":{"content":"y","special":false}}}"#
        try Data(config.utf8).write(to: f.folder.appendingPathComponent("tokenizer_config.json"))
        try Data(#"{"a":0,"b":1}"#.utf8).write(to: f.folder.appendingPathComponent("vocab.json"))
        try Data("a b".utf8).write(to: f.folder.appendingPathComponent("merges.txt"))
        for profile in [LocalSpeech.QwenTokenizerProfile.asr, .tts] {
            let snapshot = try LocalSpeech.snapshot(
                f.folder, scratch: f.scratch, subdirectories: [""])
            defer { withExtendedLifetime(snapshot) {} }
            try LocalSpeech.prepareQwenTokenizer(f.folder, in: snapshot.view, profile: profile)
            let url = snapshot.view.appendingPathComponent("tokenizer.json")
            let raw = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
            let json = try #require(raw as? [String: Any])
            let tokens = try #require(json["added_tokens"] as? [[String: Any]])
            #expect(tokens.compactMap { $0["special"] as? Bool } == [profile == .tts, false])
            let model = try #require(json["model"] as? [String: Any])
            if profile == .tts {
                #expect(json["normalizer"] is NSNull)
                #expect(model["ignore_merges"] as? Bool == false)
            } else {
                #expect((json["normalizer"] as? [String: String])?["type"] == "NFC")
                #expect(model["ignore_merges"] == nil)
            }
        }
    }

    @Test func reuseAndRevisionInvalidation() async throws {
        let f = try Fixture()
        defer { f.clean() }
        let first = try await f.use()
        let second = try await f.use()
        #expect(first == second)
        #expect(FileManager.default.fileExists(atPath: first.path))
        let before = try SpeechFingerprint(folder: f.folder)
        try Data([2]).write(to: f.revision)
        do {
            _ = try await f.use(expected: before)
            Issue.record("A stale transcript key must not select new weights")
        } catch LocalSpeech.Failure.invalidModel {}
        #expect(!FileManager.default.fileExists(atPath: first.path))
        let next = try await f.use()
        #expect(next != first)
        await f.cache.unload()
        #expect(!FileManager.default.fileExists(atPath: next.path))
    }

    @Test func oversizedAndConvertedSnapshotsAreNotRetained() async throws {
        for budget in [0, 64 << 20] {
            let f = try Fixture(budget: budget)
            defer { f.clean() }
            let url = try await f.use(bytes: 128 << 20)
            #expect(!FileManager.default.fileExists(atPath: url.path))
        }
    }

    @Test func cancellationAndConcurrentRequests() async throws {
        let f = try Fixture()
        defer { f.clean() }
        do {
            _ = try await f.use(stop: { true })
            Issue.record("Cancellation must be observed before loading")
        } catch is CancellationError {}
        async let a = f.use()
        async let b = f.use()
        let (first, second) = try await (a, b)
        #expect(first == second)
        await f.cache.unload()
    }

    @Test func pressureDuringUseEvictsOnReturn() async throws {
        let f = try Fixture()
        defer { f.clean() }
        let url = try await f.cache.withRecognizer(
            folder: f.folder, scratch: f.scratch, expected: nil, stop: { false },
            load: { try LocalSpeech.snapshot(f.folder, scratch: f.scratch, subdirectories: [""]) },
            perform: { snapshot in
                await f.cache.unload()
                #expect(FileManager.default.fileExists(atPath: snapshot.view.path))
                return (snapshot.view, 0)
            })
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    @Test func idleEvictionCleansScratch() async throws {
        let f = try Fixture(idle: .milliseconds(30))
        defer { f.clean() }
        let first = try await f.use()
        for _ in 0..<100 {
            if !FileManager.default.fileExists(atPath: first.path) { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(!FileManager.default.fileExists(atPath: first.path))
    }
}
