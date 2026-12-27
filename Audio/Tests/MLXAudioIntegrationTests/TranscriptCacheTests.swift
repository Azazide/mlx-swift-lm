import Foundation
@testable import MLXAudioIntegration
import Testing

struct TranscriptCacheTests {
    private struct Fixture {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        var folder: URL { root.appendingPathComponent("asr-test/qwen3-asr") }
        var revision: URL { folder.deletingLastPathComponent().appendingPathComponent(".revision") }
        var scope: URL { root.appendingPathComponent("cache") }

        func prepare() throws {
            for dir in [folder, scope] {
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            }
            try Data(#"{"model_type":"qwen3_asr"}"#.utf8).write(to: folder.appendingPathComponent("config.json"))
            try Data("weights".utf8).write(to: folder.appendingPathComponent("model.safetensors"))
            try Data(String(repeating: "a", count: 40).utf8).write(to: revision)
        }

        func files() throws -> [URL] {
            try FileManager.default.subpathsOfDirectory(atPath: scope.path)
                .filter { $0.hasSuffix(".transcript") }
                .map { scope.appendingPathComponent($0) }
        }

        func key(
            _ cache: TranscriptCache, thread: String? = "first", clip: String = "clip", type: String = "wav"
        ) async throws -> TranscriptCache.Key {
            try await cache.key(clip: Data(clip.utf8), type: type, folder: folder, scope: scope, thread: thread)
        }
    }

    @Test func compressedRecordsKeepCleanupMetadataAndBoundDecoding() async throws {
        let f = Fixture()
        defer { try? FileManager.default.removeItem(at: f.root) }
        try f.prepare()
        let cache = TranscriptCache()
        let key = try await f.key(cache)
        let text = (1...48).map { "Заметка №\($0). После разговора проверим расшифровку и сохраним ответ в чате." }.joined(separator: "\n")
        await cache.save(text, for: key)
        let file = try #require(try f.files().first)
        let data = try Data(contentsOf: file)
        let size = data.withUnsafeBytes { Int(UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self))) }
        let header = try JSONSerialization.jsonObject(with: data[8..<(8 + size)]) as? [String: [String: String]]
        #expect(header?["__metadata__"]?["1.collm.thread"] == "first")
        #expect(header?["__metadata__"]?["codec"] == "lz4")
        #expect(data.count < text.utf8.count)
        print("ASR UTF8=\(text.utf8.count) payload=\(data.count - size - 8) record=\(data.count)")
        #expect(await TranscriptCache().lookup(key) == text)
        try data.prefix(8 + size + 1).write(to: file)
        #expect(await cache.lookup(key) == nil)
        let limit = String(repeating: "я", count: 64 * 1024)
        await cache.save(limit, for: key)
        await cache.save(limit + "!", for: key)
        #expect(await cache.lookup(key) == limit)
        #expect(await cache.forget(thread: "first", in: f.scope) == 1)
    }

    @Test func persistsPrivatelyAndSeparatesThreads() async throws {
        let f = Fixture()
        defer { try? FileManager.default.removeItem(at: f.root) }
        try f.prepare()
        let cache = TranscriptCache()
        let first = try await f.key(cache)
        await cache.save("first transcript", for: first)
        let files = try f.files()
        try #require(files.count == 1)
        let file = files[0]
        #expect(file.lastPathComponent.range(of: "^asr-[0-9a-f]{64}\\.transcript$", options: .regularExpression) != nil)
        let attributes = try FileManager.default.attributesOfItem(atPath: file.path)
        let mode = try #require(attributes[.posixPermissions] as? NSNumber)
        #expect(mode.intValue & 0o777 == 0o600)

        let reopened = TranscriptCache()
        let restored = try await f.key(reopened)
        let other = try await f.key(reopened, thread: "second")
        let differentClip = try await f.key(reopened, clip: "other")
        let differentType = try await f.key(reopened, type: "mp3")
        #expect(await reopened.lookup(restored) == "first transcript")
        #expect(await reopened.lookup(other) == nil)
        #expect(await reopened.lookup(differentClip) == nil)
        #expect(await reopened.lookup(differentType) == nil)
    }

    @Test func forgetRejectsLateWritesAndPreservesOtherThreads() async throws {
        let f = Fixture()
        defer { try? FileManager.default.removeItem(at: f.root) }
        try f.prepare()
        let cache = TranscriptCache()
        let old = try await f.key(cache)
        let other = try await f.key(cache, thread: "second")
        await cache.save("obsolete", for: old)
        await cache.save("unrelated", for: other)
        let removed = await cache.forget(thread: "first", in: f.scope)
        #expect(removed > 0)
        await cache.save("late result", for: old)
        #expect(await cache.lookup(old) == nil)
        #expect(try f.files().count == 1)

        let reopened = TranscriptCache()
        let missing = try await f.key(reopened)
        let retained = try await f.key(reopened, thread: "second")
        #expect(await reopened.lookup(missing) == nil)
        #expect(await reopened.lookup(retained) == "unrelated")

        let fresh = try await f.key(cache)
        await cache.save("current", for: fresh)
        await cache.save("even later result", for: old)
        #expect(await cache.lookup(fresh) == "current")
        let finalReader = TranscriptCache()
        let finalKey = try await f.key(finalReader)
        #expect(await finalReader.lookup(finalKey) == "current")
    }

    @Test func revisionChangesInvalidateTheSameClip() async throws {
        let f = Fixture()
        defer { try? FileManager.default.removeItem(at: f.root) }
        try f.prepare()
        let cache = TranscriptCache()
        let before = try await f.key(cache)
        await cache.save("before", for: before)
        try Data(String(repeating: "b", count: 40).utf8).write(to: f.revision)
        let after = try await f.key(cache)
        #expect(before != after)
        #expect(await cache.lookup(after) == nil)
        let reopened = TranscriptCache()
        let fresh = try await f.key(reopened)
        #expect(await reopened.lookup(fresh) == nil)
    }

    @Test func anonymousEntriesRespectMemoryCapacityWithoutWritingFiles() async throws {
        let f = Fixture()
        defer { try? FileManager.default.removeItem(at: f.root) }
        try f.prepare()
        let cache = TranscriptCache(capacity: 1)
        let first = try await f.key(cache, thread: nil)
        let second = try await f.key(cache, thread: "", clip: "other")
        await cache.save("temporary", for: first)
        #expect(await cache.lookup(first) == "temporary")
        await cache.save("next", for: second)
        #expect(await cache.lookup(second) == "next")
        #expect(await cache.lookup(first) == nil)
        #expect(try f.files().isEmpty)
        let reopened = TranscriptCache()
        let fresh = try await f.key(reopened, thread: "", clip: "other")
        #expect(await reopened.lookup(fresh) == nil)
    }

    @Test func corruptOrSubstitutedFilesAreMisses() async throws {
        let f = Fixture()
        defer { try? FileManager.default.removeItem(at: f.root) }
        try f.prepare()
        let cache = TranscriptCache()
        let first = try await f.key(cache)
        let second = try await f.key(cache, thread: "second")
        await cache.save("first transcript", for: first)
        let initial = try f.files()
        let firstFile = try #require(initial.first)
        await cache.save("other transcript", for: second)
        let both = try f.files()
        let secondFile = try #require(both.first { $0 != firstFile })
        try Data(contentsOf: secondFile).write(to: firstFile)
        try Data([0xff, 0, 0xff]).write(to: secondFile)

        let reopened = TranscriptCache()
        let swapped = try await f.key(reopened)
        let corrupt = try await f.key(reopened, thread: "second")
        #expect(await reopened.lookup(swapped) == nil)
        #expect(await reopened.lookup(corrupt) == nil)
    }

    @Test func refusesSymlinkToAnOtherwiseValidRecord() async throws {
        let f = Fixture()
        defer { try? FileManager.default.removeItem(at: f.root) }
        try f.prepare()
        let cache = TranscriptCache()
        let key = try await f.key(cache)
        await cache.save("private", for: key)
        let saved = try f.files()
        let file = try #require(saved.first)
        let outside = f.root.appendingPathComponent("outside")
        try FileManager.default.moveItem(at: file, to: outside)
        try FileManager.default.createSymbolicLink(at: file, withDestinationURL: outside)
        let reopened = TranscriptCache()
        let fresh = try await f.key(reopened)
        #expect(await reopened.lookup(fresh) == nil)
        #expect(FileManager.default.fileExists(atPath: outside.path))
    }
}
