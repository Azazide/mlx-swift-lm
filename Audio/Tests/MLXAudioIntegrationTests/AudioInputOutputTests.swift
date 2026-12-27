import Foundation
import MLX
@testable import MLXAudioIntegration
import Testing

struct AudioInputOutputTests {
    @Test func silentSamplesSkipTheRecognizer() async throws {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        do {
            _ = try await LocalSpeech.transcribe(samples: MLXArray.zeros([16000]), model: missing)
            Issue.record("Silent input must not produce a transcript")
        } catch LocalSpeech.Failure.noSpeech {}
    }

    @Test func cancellationPrecedesSilenceDetection() async throws {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        do {
            _ = try await LocalSpeech.transcribe(samples: MLXArray.zeros([10]), model: missing, stop: { true })
            Issue.record("A cancelled transcription must stop")
        } catch is CancellationError {}
    }

    @Test func speakerTimelineKeepsOverlapAndRejectsInvalidTimes() throws {
        let rows = try LocalSpeech.speakerTimeline([
            .init(start: 0, end: 1.25, speaker: 0), .init(start: 1, end: 2, speaker: 2),
        ])
        #expect(rows == "start_seconds\tend_seconds\tspeaker\n0.000\t1.250\t1\n1.000\t2.000\t3\n")
        #expect(throws: LocalSpeech.Failure.self) { try LocalSpeech.speakerTimeline([]) }
        #expect(throws: LocalSpeech.Failure.self) {
            try LocalSpeech.speakerTimeline([.init(start: 2, end: 1, speaker: 0)])
        }
    }

    @Test func voiceTurnChecksTheRecordingBeforeLoadingWeights() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("question.wav")
        try GeneratedAudio(MLXArray.zeros([16000]), rate: 16000).writeWAV(to: url)
        do {
            _ = try await LocalSpeech.reply(to: url, model: root)
            Issue.record("Silence must be rejected before loading the model")
        } catch LocalSpeech.Failure.noSpeech {}
    }

    @Test func wavExportPreservesExistingOutputAndCleansUp() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: root) }
        let url = root.appendingPathComponent("out.wav")
        let audio = try GeneratedAudio(MLXArray([Float](repeating: 0.25, count: 1600)), rate: 16000)
        try audio.writeWAV(to: url)
        #expect(try LocalSpeech.speechSamples(url).size == 1600)
        let previous = try Data(contentsOf: url)
        let second = try GeneratedAudio(MLXArray.zeros([3200]), rate: 16000)
        #expect(throws: (any Error).self) { try second.writeWAV(to: url) }
        #expect(try Data(contentsOf: url) == previous)
        #expect(try fm.contentsOfDirectory(atPath: root.path) == ["out.wav"])
    }
}
