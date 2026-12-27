import Compression
import CryptoKit
import Darwin
import Foundation

/// Bounded speech-to-text cache. Supply a private, existing directory as scope.
/// Only named conversations persist. Anonymous requests stay in this actor.
public actor TranscriptCache {
    public struct Key: Hashable, Sendable {
        let model: SpeechFingerprint
        fileprivate let hash: String
        fileprivate let scope: URL
        fileprivate let thread: String?
        fileprivate let generation: UInt64
        fileprivate var name: String { "asr-\(hash).transcript" }
    }

    private let capacity: Int
    private var generation: UInt64 = 0
    private var memory: [(Key, String)] = []
    private static let maxBytes = 128 * 1024
    private static let threadField = "1.collm.thread"

    public init(capacity: Int = 64) {
        self.capacity = max(1, capacity)
    }

    private static func hex(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }

    /// Include the decoder settings, clip bytes, model and external tokenizer revision.
    /// Do not hash gigabytes of model data on every chat turn.
    public func key(
        clip: Data, type: String, folder: URL, scope: URL, thread: String? = nil, language: String? = nil
    ) throws -> Key {
        guard folder.isFileURL, scope.isFileURL else { throw LocalSpeech.Failure.invalidInput }
        let id = thread.flatMap { $0.isEmpty || $0.utf8.count > 512 ? nil : $0 }
        var digest = SHA256()
        func field(_ value: String) {
            digest.update(data: Data("\(value.utf8.count):\(value)".utf8))
        }
        field("asr-v2-16k-mono-30s-1024")
        field(id ?? "")
        field(type)
        field(scope.path)
        if let code = SpeechRecognizer.languageCode(language) { field("language=" + code) }
        digest.update(data: Data(SHA256.hash(data: clip)))
        let model = try SpeechFingerprint(folder: folder)
        for value in model.fields { field(value) }
        return Key(model: model, hash: Self.hex(digest.finalize()), scope: scope, thread: id, generation: generation)
    }

    public static func isCacheFile(_ name: String) -> Bool {
        guard name.utf8.count == 79, name.hasPrefix("asr-"), name.hasSuffix(".transcript") else { return false }
        return name.utf8.dropFirst(4).prefix(64).allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    public func lookup(_ key: Key) -> String? {
        guard key.generation == generation else { return nil }
        guard let thread = key.thread else {
            guard let index = memory.firstIndex(where: { $0.0 == key }) else { return nil }
            memory.append(memory.remove(at: index))
            return memory.last?.1
        }
        guard let directory = Directory(key.scope),
            let (header, payload) = directory.read(key.name),
            header[Self.threadField] == thread, header["key"] == key.hash,
            let bytes = Self.decoded(payload, codec: header["codec"]),
            header["sha256"] == Self.hex(SHA256.hash(data: bytes)),
            let text = String(data: bytes, encoding: .utf8), (try? SpeechRecognizer.checkedTranscript(text)) != nil
        else { return nil }
        return text
    }

    /// The length-prefixed JSON header remains readable by the application's thread cleanup.
    /// Reserve more than the 14 bytes added by the codec field, or keep the legacy record.
    private static func compressed(_ bytes: Data) -> Data? {
        guard bytes.count >= 256 else { return nil }
        let limit = bytes.count - 16
        var output = Data(count: limit)
        let count = output.withUnsafeMutableBytes { destination in
            bytes.withUnsafeBytes { source in
                compression_encode_buffer(
                    destination.bindMemory(to: UInt8.self).baseAddress!, limit,
                    source.bindMemory(to: UInt8.self).baseAddress!, bytes.count, nil, COMPRESSION_LZ4)
            }
        }
        return count > 0 ? output.prefix(count) : nil
    }

    private static func decoded(_ bytes: Data, codec: String?) -> Data? {
        guard let codec else { return bytes }
        guard codec == "lz4", !bytes.isEmpty else { return nil }
        // A full destination can mean truncation. One extra byte distinguishes the exact limit.
        var output = Data(count: maxBytes + 1)
        let count = output.withUnsafeMutableBytes { destination in
            bytes.withUnsafeBytes { source in
                compression_decode_buffer(
                    destination.bindMemory(to: UInt8.self).baseAddress!, maxBytes + 1,
                    source.bindMemory(to: UInt8.self).baseAddress!, bytes.count, nil, COMPRESSION_LZ4)
            }
        }
        return count > 0 && count <= maxBytes ? output.prefix(count) : nil
    }

    /// Disk failures are cache misses. Never fail a transcription for lack of cache space.
    public func save(_ text: String, for key: Key) {
        guard key.generation == generation, !text.isEmpty, text.utf8.count <= Self.maxBytes else { return }
        guard let thread = key.thread else {
            memory.removeAll { $0.0 == key }
            if memory.count >= capacity { memory.removeFirst() }
            memory.append((key, text))
            return
        }
        let body = Data(text.utf8)
        let packed = Self.compressed(body)
        var fields = [Self.threadField: thread, "key": key.hash, "sha256": Self.hex(SHA256.hash(data: body))]
        if packed != nil { fields["codec"] = "lz4" }
        guard let header = try? JSONSerialization.data(withJSONObject: ["__metadata__": fields]),
            header.count <= 4096, let directory = Directory(key.scope)
        else { return }
        var length = UInt64(header.count).littleEndian
        var data = withUnsafeBytes(of: &length) { Data($0) }
        data.append(header)
        data.append(packed ?? body)
        guard directory.write(data, for: key) else { return }
        let older = directory.files.filter { $0 != key.name }
        if older.count >= capacity {
            let sorted = older.map { ($0, directory.modified($0)) }.sorted { $0.1 > $1.1 }
            for (name, _) in sorted.dropFirst(capacity - 1) { _ = directory.remove(name) }
        }
    }

    /// Invalidate outstanding keys as well, so an in-flight recognition cannot undo deletion.
    @discardableResult
    public func forget(thread: String, in scope: URL) -> Int {
        guard !thread.isEmpty else { return 0 }
        generation &+= 1
        memory.removeAll()
        guard let directory = Directory(scope) else { return 0 }
        var count = 0
        for name in directory.files where directory.read(name, touch: false)?.0[Self.threadField] == thread {
            if directory.remove(name) { count += 1 }
        }
        return count
    }

    private final class Directory {
        let fd: Int32
        let url: URL

        init?(_ url: URL) {
            guard url.isFileURL else { return nil }
            let handle = open(url.path, O_DIRECTORY | O_NOFOLLOW | O_RDONLY | O_CLOEXEC)
            guard handle >= 0 else { return nil }
            var info = stat()
            guard fstat(handle, &info) == 0, info.st_uid == geteuid(), info.st_mode & 0o022 == 0 else {
                close(handle)
                return nil
            }
            self.fd = handle
            self.url = url
        }

        deinit { close(fd) }

        var files: [String] {
            let names = (try? FileManager.default.contentsOfDirectory(atPath: url.path)) ?? []
            return names.filter(TranscriptCache.isCacheFile)
        }

        func modified(_ name: String) -> Double {
            var info = stat()
            guard fstatat(fd, name, &info, AT_SYMLINK_NOFOLLOW) == 0 else { return 0 }
            return Double(info.st_mtimespec.tv_sec) + Double(info.st_mtimespec.tv_nsec) / 1e9
        }

        func remove(_ name: String) -> Bool { unlinkat(fd, name, 0) == 0 }

        func write(_ data: Data, for key: Key) -> Bool {
            let tmp = ".asr-\(TranscriptCache.hex(SHA256.hash(data: Data(UUID().uuidString.utf8)))).partial"
            let descriptor = openat(fd, tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard descriptor >= 0 else { return false }
            let file = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
            do {
                try file.write(contentsOf: data)
                try file.close()
                if renameat(fd, tmp, fd, key.name) == 0 { return true }
            } catch {}
            _ = remove(tmp)
            return false
        }

        func read(_ name: String, touch: Bool = true) -> ([String: String], Data)? {
            let descriptor = openat(fd, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
            guard descriptor >= 0 else { return nil }
            let file = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
            defer { try? file.close() }
            var info = stat()
            guard fstat(descriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
                info.st_nlink == 1, info.st_uid == geteuid(), info.st_mode & 0o077 == 0,
                info.st_size > 8, info.st_size <= 8 + 4096 + TranscriptCache.maxBytes,
                let data = try? file.read(upToCount: Int(info.st_size)), data.count == info.st_size
            else { return nil }
            let size = data.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
            guard size > 0, size <= 4096, 8 + Int(size) < data.count else { return nil }
            let start = 8 + Int(size)
            guard data.count - start <= TranscriptCache.maxBytes,
                let object = try? JSONSerialization.jsonObject(with: data[8..<start]) as? [String: [String: String]],
                let header = object["__metadata__"]
            else { return nil }
            if touch { _ = futimes(descriptor, nil) }
            return (header, data.suffix(from: start))
        }
    }
}

/// Shared identity for decoded transcripts and resident recognizers.
struct SpeechFingerprint: Hashable, Sendable {
    let folder: URL
    let fields: [String]
    let estimatedBytes: Int

    init(folder: URL) throws {
        self.folder = folder
        var fields = [String]()
        var weights = 0
        let fm = FileManager.default
        let revision = folder.deletingLastPathComponent().appendingPathComponent(".revision")
        if let attrs = try? fm.attributesOfItem(atPath: revision.path),
            attrs[.type] as? FileAttributeType == .typeRegular,
            let bytes = (attrs[.size] as? NSNumber)?.intValue, bytes <= 128
        {
            fields.append(try Data(contentsOf: revision).base64EncodedString())
        }
        var roots = [folder]
        if let tokenizer = LocalSpeech.whisperTokenizer(for: folder), tokenizer != folder {
            roots.append(tokenizer)
        }
        for root in roots {
            guard try fm.attributesOfItem(atPath: root.path)[.type] as? FileAttributeType == .typeDirectory else {
                throw LocalSpeech.Failure.invalidModel
            }
            fields.append(root.path)
            for name in try fm.contentsOfDirectory(atPath: root.path).sorted() {
                let url = root.appendingPathComponent(name)
                guard ["npz", "safetensors", "json", "txt"].contains(url.pathExtension) else { continue }
                let attrs = try fm.attributesOfItem(atPath: url.path)
                let stamp = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
                let inode = (attrs[.systemFileNumber] as? NSNumber)?.uint64Value ?? 0
                let size = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
                guard attrs[.type] as? FileAttributeType == .typeRegular else {
                    throw LocalSpeech.Failure.invalidModel
                }
                if ["npz", "safetensors"].contains(url.pathExtension) {
                    guard size <= UInt64(Int.max / 4 - weights) else { throw LocalSpeech.Failure.invalidModel }
                    weights += Int(size)
                }
                fields.append(name)
                fields.append("\(inode):\(size):\(stamp)")
            }
        }
        self.fields = fields
        // Reserve headroom for the tokenizer and non-weight tensors.
        estimatedBytes = weights + weights / 4 + (32 << 20)
    }
}
