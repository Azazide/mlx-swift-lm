#if os(macOS)
import Foundation

/// The byte-level CLIP vocabulary used by Stable Diffusion 1.x.
struct ImagePrompt {
    private let vocabulary: [String: Int]
    private let ranks: [String: Int]
    private typealias Failure = NativeImageGeneration.Failure

    init(vocabulary: Data, merges: String) throws {
        let ids = try JSONDecoder().decode([String: Int].self, from: vocabulary)
        guard ids["<|startoftext|>"] == 49406, ids["<|endoftext|>"] == 49407,
            ids.values.allSatisfy({ (0...49407).contains($0) })
        else { throw Failure.invalidModel }
        self.vocabulary = ids
        var pairs = [String: Int]()
        for line in merges.split(whereSeparator: \.isNewline) {
            if line.hasPrefix("#version:") { continue }
            let parts = line.split(whereSeparator: \.isWhitespace)
            guard parts.count == 2 else { throw Failure.invalidModel }
            let key = parts.joined(separator: " ")
            if pairs[key] == nil { pairs[key] = pairs.count }
        }
        self.ranks = pairs
    }

    private static let symbols: [String] = {
        var next = 256
        return (0...255).map { byte in
            switch byte {
            case 33...126, 161...172, 174...255:
                return String(UnicodeScalar(byte)!)
            default:
                defer { next += 1 }
                return String(UnicodeScalar(next)!)
            }
        }
    }()

    func tokens(_ text: String) throws -> [Float] {
        let normalized = text.precomposedStringWithCanonicalMapping.lowercased()
        let regex = try NSRegularExpression(
            pattern: #"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"#)
        var result: [Float] = [49406]
        for match in regex.matches(in: normalized, range: NSRange(normalized.startIndex..., in: normalized)) {
            guard let range = Range(match.range, in: normalized) else { throw Failure.invalidInput }
            var parts = normalized[range].utf8.map { Self.symbols[Int($0)] }
            guard !parts.isEmpty else { continue }
            parts[parts.count - 1] += "</w>"
            // CLIP merges every occurrence of the lowest-ranked adjacent pair together.
            while parts.count > 1 {
                var rank = Int.max
                var index = 0
                for i in 1..<parts.count {
                    if let candidate = ranks[parts[i - 1] + " " + parts[i]], candidate < rank {
                        rank = candidate
                        index = i
                    }
                }
                if rank == Int.max { break }
                var merged = [String]()
                var i = 0
                while i < parts.count {
                    if i + 1 < parts.count, parts[i] == parts[index - 1], parts[i + 1] == parts[index] {
                        merged.append(parts[i] + parts[i + 1])
                        i += 2
                    } else {
                        merged.append(parts[i])
                        i += 1
                    }
                }
                parts = merged
            }
            for part in parts {
                guard let token = vocabulary[part] else { throw Failure.invalidModel }
                result.append(Float(token))
                if result.count == 76 { break }
            }
            if result.count == 76 { break }
        }
        result += repeatElement(Float(49407), count: 77 - result.count)
        return result
    }
}
#endif
