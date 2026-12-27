#if os(macOS)
import Foundation

/// An explicit request to a separately installed Swift generator. On first use
/// the generator may download model weights. Never pass credentials as prompts.
public struct VisualGeneration: Sendable {
    public enum Mode: String, Sendable { case image, movie }
    public enum Failure: Error { case invalidInput, missingExecutable }

    public let executable: String
    public let arguments: [String]

    public init(
        _ mode: Mode, prompt: String, output: URL, image: URL? = nil, lora: URL? = nil
    ) throws {
        let text = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.utf8.count <= 16384, !text.hasPrefix("-"),
            !text.contains("\0"), output.isFileURL,
            output.pathExtension.lowercased() == (mode == .image ? "png" : "mp4"),
            !FileManager.default.fileExists(atPath: output.path)
        else { throw Failure.invalidInput }

        var args: [String]
        switch mode {
        case .image:
            guard lora == nil else { throw Failure.invalidInput }
            executable = "flux2-cli"
            args = [
                "generate", "--model", "black-forest-labs/FLUX.2-klein-4B",
                "--prompt", text, "--width", "512", "--height", "512",
                "--guidance-scale", "1.0", "--steps", "4", "--output", output.path,
            ]
        case .movie:
            executable = "ltx-video"
            args = [
                "generate", text, "-w", "512", "-h", "320", "-f", "33",
                "--transformer-quant", "int4", "--output", output.path,
            ]
        }
        for (option, url) in [("--image", image), ("--lora", lora)] {
            guard let url else { continue }
            guard url.isFileURL, try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true
            else { throw Failure.invalidInput }
            args += [option, url.path]
        }
        arguments = args
    }

    /// No shell, working-directory or PATH resolution. The caller owns process lifetime.
    public func process() throws -> Process {
        guard let path = ["/opt/homebrew/bin", "/usr/local/bin"]
            .map({ $0 + "/" + executable })
            .first(where: { FileManager.default.isExecutableFile(atPath: $0) })
        else { throw Failure.missingExecutable }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = arguments
        process.standardInput = FileHandle.nullDevice
        return process
    }
}
#endif
