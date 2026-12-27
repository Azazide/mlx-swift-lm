# MediaClient on macOS

Run `MediaClient MODEL_DIRECTORY` to inspect a checkpoint. For transcription,
provide a WAV or MP3 file and optionally the spoken language.

```sh
MediaClient /path/to/whisper-tiny english.wav --language en
MediaClient /path/to/whisper-tiny russian.wav --language ru
MediaClient /path/to/qwen3-asr recording.wav
```

Use a two- or three-letter code supported by the Whisper checkpoint. Without
`--language` the example uses the first preferred macOS language. Set the code
explicitly when the recording is in a different language. The pinned Whisper
decoder does not detect it automatically. Qwen3-ASR detects it independently.
The example keeps no transcript cache between runs. See the
[MLXMedia guide](../../Libraries/MLXMedia/README.md#whisper-archives-and-transcript-reuse)
for per-conversation caching and restart behavior.

To add visual exports to a Swift app, use the `MLXMedia` product directly as
shown below. The audio package is optional for this use.

## Install the requested generator

Both generators run as separate processes on Apple Silicon. Install only the ones you need. Put the executable and its matching resource bundles together in `/opt/homebrew/bin` or `/usr/local/bin`, searched in that order. If two bundles share a name, use separate directories to avoid replacing one generator's shaders with the other's.

- [flux2-cli](https://github.com/mzbac/flux2.swift/tree/3dbc03edbbf199df30492e5a5a814228129dd6dd) requires macOS 14 or later. Keep the release archive's adjacent `.bundle` resources. The adapter passes the Hugging Face model ID `black-forest-labs/FLUX.2-klein-4B` to `--model`. It requests a 512 × 512 PNG with four steps and guidance 1.0.
- [ltx-video](https://github.com/VincentGourbin/ltx-video-swift-mlx/tree/a83ae4930cafb155d25381888e5d44c03635db2f) requires macOS 26.3 or later. Upstream recommends at least 32 GB of unified memory for LTX-2.3. Build with Xcode and keep `mlx-swift_Cmlx.bundle` alongside the executable. The adapter uses the CLI's default distilled model with int4 quantization. It requests a silent 512 × 320 MP4 with 33 frames at 24 fps. Both dimensions are multiples of 64 and the frame count follows the required 8n + 1 rule.

Check the generator and model licenses before use. Each CLI manages its own model cache and can download large weights or use inherited Hugging Face credentials. The adapter does not provide an offline guarantee or a custom weights directory. Prompt text appears in process arguments and can appear in CLI logs. Keep sensitive data out of prompts and request consent before launching.

## Export from Swift

Run this synchronous example on a background thread. Use a new path in an existing, app-controlled directory for each export. The caller owns cancellation, timeouts and cleanup of partial files.

```swift
import Foundation
import MLXMedia

func render(_ mode: VisualGeneration.Mode, in directory: URL) throws -> URL {
    let output = directory.appendingPathComponent(UUID().uuidString)
        .appendingPathExtension(mode == .image ? "png" : "mp4")
    let request = try VisualGeneration(mode, prompt: "Clouds over a pine forest", output: output)
    let process = try request.process()
    try process.run()
    process.waitUntilExit()
    guard process.terminationReason == .exit, process.terminationStatus == 0,
        FileManager.default.fileExists(atPath: output.path)
    else { throw CocoaError(.fileWriteUnknown) }
    return output
}
```

Call `render(.image, in: directory)` or `render(.movie, in: directory)`. The initializer also accepts a local image file URL via `image:` for conditioning and a local compatible LoRA file URL via `lora:` for movies. It checks that these files are regular files. The generator validates their contents. Prompts must be nonempty after trimming, fit in 16,384 UTF-8 bytes and contain no NUL or leading hyphen. Existing output paths are rejected when creating a request. Calling `process()` resolves the executable without using a shell or searching PATH. It throws `VisualGeneration.Failure.missingExecutable` if no executable is found.
