import Foundation

/// Turns append-only model deltas into speech-sized phrases. Pass visible
/// response text only. Each result is at most 600 characters and 2400 UTF-8
/// bytes. Create a fresh buffer for each reply.
public struct VoiceTextBuffer: Sendable {
    private var text = ""
    private var fence: Character?
    private var marker: Character?
    private var run = 0
    private var numericPeriod = false

    private static let abbreviations: Set<String> = [
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "fig", "no",
        "г", "ул", "д", "им", "стр", "руб", "мин", "сек", "т", "др", "см", "рис",
    ]

    public init() {}

    /// Returns only newly completed phrases. Fenced code is omitted even
    /// when the delimiter arrives one character at a time.
    public mutating func append(_ delta: String) -> [String] {
        var phrases = [String]()
        for index in delta.indices {
            let ch = delta[index]
            if ch == marker {
                run += 1
                if run == 3 {
                    if fence == nil {
                        flush(into: &phrases)
                        fence = ch
                    } else if fence == ch {
                        fence = nil
                    }
                }
                continue
            }
            resolveMarker()
            if ch == "`" || ch == "~" {
                marker = ch
                run = 1
                continue
            }
            guard fence == nil else { continue }

            if numericPeriod {
                numericPeriod = false
                if !ch.isNumber { flush(into: &phrases) }
            }
            if ch.isWhitespace {
                if ch.isNewline || text.count >= 96 {
                    flush(into: &phrases)
                } else if !text.isEmpty, text.last != " " {
                    text.append(" ")
                }
                continue
            }

            if ch == "." {
                let word = text.suffix(24).split(separator: " ").last ?? ""
                let next = delta.index(after: index)
                numericPeriod = text.last?.isNumber == true
                let abbreviated =
                    word.last?.isLetter == true
                    && (word.split(separator: ".").allSatisfy { $0.count == 1 }
                        || Self.abbreviations.contains(word.lowercased()))
                text.append(ch)
                if !numericPeriod && !abbreviated
                    && (next == delta.endIndex || !delta[next].isLetter)
                {
                    flush(into: &phrases)
                }
            } else {
                text.append(ch)
                if "!?。！？…".contains(ch) || text.count >= 60 && ",;:，；".contains(ch) {
                    flush(into: &phrases)
                }
            }
            // Keep the last grapheme open for combining marks from the next delta.
            if text.count > 180 || text.utf8.count > 2400 {
                let tail = text.removeLast()
                let pending = numericPeriod
                flush(into: &phrases)
                numericPeriod = pending
                text.append(tail)
                if text.utf8.count > 2400 { flush(into: &phrases) }
            }
        }
        return phrases
    }

    /// Drain any remaining prose exactly once. Unclosed fences stay silent.
    public mutating func finish() -> [String] {
        resolveMarker()
        var phrases = [String]()
        flush(into: &phrases)
        return phrases
    }

    private mutating func resolveMarker() {
        if let marker, run < 3, fence == nil {
            text += String(repeating: marker, count: run)
        }
        marker = nil
        run = 0
    }

    private mutating func flush(into phrases: inout [String]) {
        defer {
            text = ""
            numericPeriod = false
        }
        let phrase = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !phrase.allSatisfy({ $0.isPunctuation || $0.isWhitespace }) else { return }
        if phrase.utf8.count <= 2400 {
            phrases.append(phrase)
            return
        }
        // A single pathological grapheme can exceed the entire byte budget.
        var part = ""
        for scalar in phrase.unicodeScalars {
            if part.utf8.count + scalar.utf8.count > 2400 {
                phrases.append(part)
                part = ""
            }
            part.unicodeScalars.append(scalar)
        }
        if !part.isEmpty { phrases.append(part) }
    }
}
