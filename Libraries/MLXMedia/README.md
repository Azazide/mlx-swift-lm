# Using media in another Swift app

Link the MLXMedia product from collm-lm. Add MLXLMCommon for chat types.
Use the MLXAudioIntegration product for audio tasks. The upstream-based fork exposes this product through the separate Audio package.
See Examples/MediaClient for a standalone SwiftPM consumer. Use Xcode on Apple silicon
to build the app with the MLX Metal shaders. All checkpoint paths are caller-supplied.

```swift
import MLXLMCommon
import MLXMedia

let info = try MediaCapabilities.inspect(configuration: Data(contentsOf: configURL))
if info.inputs.contains(.video) {
    let clip = try await LocalMedia.movie(movieURL, architecture: architecture)
    let request = UserInput(chat: [.user("Describe the scene", images: clip.images, videos: clip.videos)])
    let prepared = try await container.prepare(input: request)
}
```

Video sampling returns 2–12 images bounded by 448 × 448, without sound. To extract
audio separately use `try await LocalMedia.audio(movieURL, maximumSeconds: 30)`.
Gemma 4 Unified consumes video frames with timestamps and up to 70 visual tokens per frame.
Use LocalMedia.movie to keep the timestamps of decoded frames. For pre-sampled input,
pass up to 32 frames per clip with their timestamps in seconds from the start.
Gemma 4 Unified accepts mono 16 kHz audio via the user message's audios argument
when the checkpoint includes the 640-wide projection and the tokenizer supports
audio markers. Supply one placeholder per clip. Array inputs must already be mono
16 kHz. Audio is limited to 30 seconds per clip. No automatic ASR runs in MLXVLM.

```swift
import MLXAudioIntegration

let text = try await LocalSpeech.transcribe(recording, model: asrFolder, language: "ru")
try await LocalSpeech.synthesize(text, model: ttsFolder, to: newWavURL)
```

Use Qwen3-ASR, Whisper with a local tokenizer, or Qwen3-TTS CustomVoice snapshots.
Whisper can also read tokenizer.json and tokenizer_config.json from a sibling
whisper-tokenizers/<vocabulary size> folder. LocalSpeech.sound, speakers, denoise and
reply use Stable Audio 3, Sortformer, DeepFilterNet and LFM2-Audio respectively. The caller supplies a writable
scratch directory when the system temporary directory is unavailable. The manager
is optional. Use ModelManager<String, ModelContainer>(budget: bytes) and withModel
with a unique key per checkpoint. Estimated bytes include pending loads. Concurrent
loads for the same key return alreadyLoading. Idle entries are evicted first.
Unload releases the manager's references only. Callers must not retain leased models.

## Whisper archives and transcript reuse

Supply either safetensors or one mlx-whisper archive named `weights.npz` or
`model.npz`. Keep the original `config.json` and the matching tokenizer.
LocalSpeech converts FP16/FP32 and affine 4/8-bit weights in a temporary
directory retained for the lifetime of the recognizer. Older quantized archives with a floating
token embedding need an additional embedding quantization step, performed
automatically. Allow space for the converted weights. Archives are limited
to 4 GiB expanded and 512 MiB per array.

For multilingual Whisper, pass the spoken language, such as `"en"` or `"ru"`,
on every call. The pinned decoder omits the language token when given `nil`.
This can produce an empty or punctuation-only result, reported as
`LocalSpeech.Failure.noSpeech`. Qwen3-ASR detects the language independently.
For video soundtracks, pass the same language to the
`LocalSpeech.transcribe(samples:model:...)` overload.

Keep these two caches in the worker. Use a private, existing directory for
`cacheDirectory`. This example assumes a stable WAV file for the whole operation.

```swift
let transcripts = TranscriptCache(capacity: 64)
let models = SpeechModelCache()

func transcript(
    recording: URL, asrFolder: URL, cacheDirectory: URL,
    conversationID: String, language: String?
) async throws -> String {
    let key = try await transcripts.key(
        clip: Data(contentsOf: recording), type: "wav", folder: asrFolder,
        scope: cacheDirectory, thread: conversationID, language: language)
    if let cached = await transcripts.lookup(key) { return cached }
    let text = try await LocalSpeech.transcribe(
        recording, model: asrFolder, scratch: cacheDirectory,
        cache: models, key: key, language: language)
    await transcripts.save(text, for: key)
    return text
}
```

The key covers the original clip bytes, type, model and tokenizer identity,
directory, conversation and language. Use the same language for the key and
the recognizer. Regional tags such as `en-US` share the key for `en`. Changing
languages creates a separate entry. Older keys without a language remain
separate. For Qwen3-ASR, pass `nil` to avoid duplicate entries.

A stable, nonempty thread ID of at most 512 UTF-8 bytes enables disk reuse.
After restarting, derive a fresh key with the same inputs. The recognizer
loads again only on a cache miss. Omit the thread ID for memory-only reuse.
On deletion, call `await transcripts.forget(thread: conversationID, in: cacheDirectory)`.
Derive new keys after forgetting a conversation. Late writes using old keys
are ignored by that cache instance.

The default capacity is 64 entries per directory. Each transcript is limited
to 128 KiB of UTF-8. For payloads of at least 256 bytes, the cache uses LZ4
when it saves at least 16 bytes before metadata. Older uncompressed records
remain readable. A size or SHA-256 mismatch causes a cache miss. Files are
owner-only and unencrypted. They contain text and metadata without audio.

## Audio tasks and memory

Keep one SpeechModelCache per worker and pass it to LocalSpeech.transcribe
with a long-lived private scratch directory. Its default retention budget
is the smaller of 2 GiB and one eighth of physical memory. A recognizer
is released after 60 idle seconds, on memory pressure or on a change of
checkpoint. A model larger than the budget runs without retention. Call
`await models.unload()` to release the recognizer early. TranscriptCache is
independent and can also be used without retaining any weights.

For a timeline use LocalSpeech.speakers and LocalSpeech.speakerTimeline.
The tab-separated result lists start and end in seconds and a speaker
number starting at one. For an audio follow-up pass the last recording
URL and reply text in LocalSpeech.VoiceTurn to LocalSpeech.reply. Each
question can be up to 30 seconds. Keep this context within one conversation.

## Live speech

Create one `VoiceSession(asr: asrFolder, tts: ttsFolder, scratch: work)` for
a conversation. Either model URL can be omitted for a single task. Pass an
existing private working directory. Await each operation in order.

* Feed mono 16 kHz samples as normalized floats to `try await session.append(pcm,
  language: "ru")`. A non-nil result replaces the entire preview. Previews use a
  rolling window, and can change after more speech arrives.
* Call `try await session.finish(language: "ru")` at the end of a phrase.
  This decodes the full turn (up to 60 seconds) and clears its recording.
  Use only the final result for actions or chat history.
* Use `try await session.speak(text) { samples, rate in ... }` for up to
  600 characters at a time. Play the mono chunks at the supplied sample rate.
  The caller owns the microphone, echo cancellation, response generation and
  playback queue.
* To interrupt, discard queued playback, cancel the consumer and call
  `await session.interrupt()`. A synchronous decoder can finish its current
  call before cancellation returns. Each new turn starts with fresh audio.
  Use `await session.unload()` to release retained models and scratch files.

### Speak a reply as it arrives

Call `prepareSpeech()` while the language model generates its first words.
It loads the voice once without synthesizing audio or changing the idle
state. Await it before starting another operation on the session. Omit it
to load the voice lazily on the first speakable phrase.

To prime the decoder too, call `try await session.prepareSpeech(warmUp: true)`
on the initial load. This generates and discards up to four codec frames
(0.32 seconds of audio). It never sends them to the player. Subsequent calls
reuse the loaded voice and skip warm-up.

```swift
try await session.prepareSpeech()
try await session.speakStream(next: { try await reply.nextDelta() }) { pcm, rate in
    try await player.enqueue(pcm, sampleRate: rate)
}
```

Return only newly generated visible text from `nextDelta`. Return `nil` at
the end to speak the remaining text once. Each completed phrase is spoken
before the next pull. Both callbacks must cooperate with cancellation.
If the producer runs independently, bound its queue.

For push-based sources, create a `VoiceTextBuffer()` per reply. Feed each
delta to `append(_:)` and send the returned strings to `session.speak` in
order. Drain `finish()` once at end of input or discard the buffer on
interruption. The buffer skips fenced code, recognizes common English and
Russian abbreviations, and breaks long prose at word boundaries when possible.

## Native PNG on macOS

```swift
try await NativeImageGeneration.generate(
    prompt: "A red sailboat at sunrise", model: weights, output: png,
    steps: 20, guidance: 7.5, seed: 42)
```

Supply a local compiled Core ML Stable Diffusion 1.5 directory with
`TextEncoder.mlmodelc`, `VAEDecoder.mlmodelc`, `Unet.mlmodelc` (or both
`UnetChunk1.mlmodelc` and `UnetChunk2.mlmodelc`), `vocab.json` and `merges.txt`.
The pipeline uses the first 75 CLIP tokens and runs DDIM on CPU and GPU.
Choose a new local .png path for the 512 × 512 result. No executable, network
connection or model download is needed. The separate `VisualGeneration`
adapter still supports external generators.
