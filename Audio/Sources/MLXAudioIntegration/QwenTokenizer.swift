import Foundation

extension LocalSpeech {
    enum QwenTokenizerProfile { case asr, tts }

    /// Match mlx-audio-swift ea001a1 without ASR's atomic replacement directory
    /// or the TTS writer's sort of every vocabulary key on each cold load.
    static func prepareQwenTokenizer(
        _ source: URL, in view: URL, profile: QwenTokenizerProfile = .asr
    ) throws {
        let fm = FileManager.default
        let output = view.appendingPathComponent("tokenizer.json")
        let existing = source.appendingPathComponent("tokenizer.json")
        if let attrs = try? fm.attributesOfItem(atPath: existing.path) {
            guard attrs[.type] as? FileAttributeType == .typeRegular,
                output.resolvingSymlinksInPath().path == existing.resolvingSymlinksInPath().path
            else { throw Failure.invalidModel }
            return
        }
        func read(_ name: String) throws -> Data {
            let file = source.appendingPathComponent(name)
            let attrs = try fm.attributesOfItem(atPath: file.path)
            guard attrs[.type] as? FileAttributeType == .typeRegular,
                let size = (attrs[.size] as? NSNumber)?.intValue, (1...(16 << 20)).contains(size)
            else { throw Failure.invalidModel }
            return try Data(contentsOf: file)
        }
        guard let config = try JSONSerialization.jsonObject(with: read("tokenizer_config.json")) as? [String: Any],
            // Swift String keys merge canonically equivalent spellings with distinct token IDs.
            let vocab = try JSONSerialization.jsonObject(with: read("vocab.json")) as? NSDictionary,
            vocab.count > 0, vocab.objectEnumerator().allSatisfy({ $0 is Int }),
            let rules = try String(data: read("merges.txt"), encoding: .utf8)
        else { throw Failure.invalidModel }

        let extra = config["added_tokens_decoder"] as? [String: [String: Any]] ?? [:]
        let tokens = try extra.keys.compactMap(Int.init).sorted().map { id -> [String: Any] in
            guard let item = extra[String(id)], let text = item["content"] as? String else {
                throw Failure.invalidModel
            }
            var token: [String: Any] = ["content": text, "id": id]
            for flag in ["special", "normalized", "lstrip", "rstrip", "single_word"] {
                token[flag] = item[flag] as? Bool ?? (profile == .tts && flag == "special")
            }
            return token
        }
        let merges = rules.split(whereSeparator: \.isNewline).filter { !$0.hasPrefix("#") }.map(String.init)
        let expression = [
            #"(?i:'s|'t|'re|'ve|'m|'ll|'d)"#, #"[^\r\n\p{L}\p{N}]?\p{L}+"#, #"\p{N}{1,3}"#,
            #" ?[^\s\p{L}\p{N}]+[\r\n]*"#, #"\s*[\r\n]+"#, #"\s+(?!\S)"#, #"\s+"#,
        ].joined(separator: "|")
        let split: [String: Any] = [
            "type": "Split", "behavior": "Isolated", "invert": false, "pattern": ["Regex": expression],
        ]
        func byteLevel(_ decoding: Bool) -> [String: Any] {
            ["type": "ByteLevel", "trim_offsets": true, "use_regex": decoding, "add_prefix_space": decoding]
        }
        var model: [String: Any] = [
            "type": "BPE", "merges": merges, "vocab": vocab,
            "dropout": NSNull(), "unk_token": NSNull(), "byte_fallback": false,
            "fuse_unk": false, "continuing_subword_prefix": "", "end_of_word_suffix": "",
        ]
        if profile == .tts { model["ignore_merges"] = false }
        let normalizer: Any = profile == .tts ? NSNull() : ["type": "NFC"]
        let tokenizer: [String: Any] = [
            "version": "1.0", "added_tokens": tokens, "model": model, "decoder": byteLevel(true),
            "normalizer": normalizer, "truncation": NSNull(), "padding": NSNull(),
            "post_processor": NSNull(),
            "pre_tokenizer": ["type": "Sequence", "pretokenizers": [split, byteLevel(false)]] as [String: Any],
        ]
        try JSONSerialization.data(withJSONObject: tokenizer).write(to: output, options: .withoutOverwriting)
    }
}
