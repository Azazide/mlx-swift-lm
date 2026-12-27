import Foundation

extension LocalSpeech {
    /// OpenAI MLX checkpoints use n_vocab and can omit model_type.
    /// Keep tokenizer resolution offline even for weights-only distributions.
    public static func whisperTokenizer(for folder: URL) -> URL? {
        let fm = FileManager.default
        func regular(_ url: URL, _ maxBytes: Int = 16 << 20) -> Bool {
            guard let attrs = try? fm.attributesOfItem(atPath: url.path),
                attrs[.type] as? FileAttributeType == .typeRegular,
                let size = (attrs[.size] as? NSNumber)?.intValue
            else { return false }
            return size > 0 && size <= maxBytes
        }
        let config = folder.appendingPathComponent("config.json")
        guard folder.isFileURL, regular(config), let data = try? Data(contentsOf: config),
            let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            json["model_type"] as? String == "whisper"
                || (json["model_type"] == nil && json["n_audio_ctx"] is Int && json["n_text_ctx"] is Int && json["n_vocab"] is Int)
        else { return nil }
        func complete(_ dir: URL) -> Bool {
            regular(dir.appendingPathComponent("tokenizer.json"))
                && regular(dir.appendingPathComponent("tokenizer_config.json"))
        }
        if complete(folder) { return folder }
        guard let size = (json["vocab_size"] ?? json["n_vocab"]) as? Int, (51864...51866).contains(size) else {
            return nil
        }
        let parent = folder.deletingLastPathComponent()
        var roots = [parent]
        if parent.lastPathComponent.hasPrefix("asr-") {
            roots.append(parent.deletingLastPathComponent())
        }
        for root in roots {
            let shared = root.appendingPathComponent("whisper-tokenizers")
            let dir = shared.appendingPathComponent(String(size))
            guard [root, shared, dir].allSatisfy({
                (try? fm.attributesOfItem(atPath: $0.path)[.type] as? FileAttributeType) == .typeDirectory
            }), complete(dir) else { continue }
            return dir
        }
        return nil
    }

    static func prepareWhisper(_ source: URL, in view: URL) throws {
        guard let assets = whisperTokenizer(for: source) else { throw Failure.invalidModel }
        let fm = FileManager.default
        if assets != source {
            for name in ["tokenizer.json", "tokenizer_config.json", "generation_config.json"] {
                let original = assets.appendingPathComponent(name)
                let target = view.appendingPathComponent(name)
                if name == "generation_config.json" {
                    if fm.fileExists(atPath: target.path) || !fm.fileExists(atPath: original.path) { continue }
                    let attrs = try fm.attributesOfItem(atPath: original.path)
                    guard attrs[.type] as? FileAttributeType == .typeRegular,
                        let bytes = (attrs[.size] as? NSNumber)?.intValue, bytes <= 16 << 20
                    else { throw Failure.invalidModel }
                }
                // Only replace links in the scratch view, never the user's files.
                if fm.fileExists(atPath: target.path) { try fm.removeItem(at: target) }
                try fm.copyItem(at: original, to: target)
            }
        }
        guard fm.fileExists(atPath: view.appendingPathComponent("tokenizer.json").path) else {
            throw Failure.invalidModel
        }
    }
}
