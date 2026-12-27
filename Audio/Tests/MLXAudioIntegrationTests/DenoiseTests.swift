import Foundation
import Testing

@testable import MLXAudioIntegration

struct DenoiseTests {
    @Test func repairsBeforeUpsamplingAndLeavesASRInputIntact() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("click.wav")
        var pcm = [Float](repeating: 0, count: 1600)
        pcm[400] = 0.5
        pcm[800] = -0.5
        try GeneratedAudio(samples: pcm, rate: 16_000).writeWAV(to: url)
        #expect(throws: LocalSpeech.Failure.invalidInput) {
            try LocalSpeech.denoiseSamples(url, rate: 48_001)
        }
        let repaired = try LocalSpeech.denoiseSamples(url, rate: 48_000)
        #expect(repaired.count == 4800)
        #expect(repaired.allSatisfy { $0 == 0 })
        let original = try LocalSpeech.speechSamples(url).asArray(Float.self)
        #expect(original == pcm)
    }

    @Test func repairsOnlyIsolatedClicksOfEitherPolarity() throws {
        var pcm = (0 ..< 256).map { Float($0) / 1024 }
        let clean = pcm
        for i in [0, 50, 120, 255] { pcm[i] += i < 100 ? 0.4 : -0.4 }
        try LocalSpeech.repairClicks(&pcm)
        #expect(pcm[1 ..< 255] == clean[1 ..< 255])
        #expect(pcm.first == clean[1])
        #expect(pcm.last == clean[254])
    }

    @Test func leavesToneStepsAndShortBurstsIntact() throws {
        let tone = (0 ..< 1024).map { sin(Float($0) * 0.65) * 0.4 }
        var pcm = tone + Array(repeating: 0, count: 128)
        for i in 1040 ..< 1080 { pcm[i] = 0.35 }
        for i in 1100 ..< 1110 { pcm[i] = i.isMultiple(of: 2) ? 0.3 : -0.3 }
        let original = pcm
        try LocalSpeech.repairClicks(&pcm)
        #expect(pcm == original)
    }

    @Test func protectsSpeechWhileSuppressingSteadyNoise() throws {
        // The simulated filter removes the background but also attenuates speech.
        var input = [Float](repeating: 0.01, count: 48_000)
        var filtered = [Float](repeating: 0, count: input.count)
        for i in 12_000 ..< 36_000 {
            input[i] += 0.5
            filtered[i] = 0.25
        }
        try LocalSpeech.preserveSpeech(input, filtered: &filtered, rate: 48_000)
        #expect(abs(filtered[4_800]) < 0.001)
        #expect(abs(filtered[24_000] - 0.5) < 0.02)
        #expect(abs(filtered[43_200]) < 0.001)
    }

    @Test func paddingDoesNotMaskNoiseAndTheTailIsKept() throws {
        for n in [479, 480, 481, 48_001] {
            var input = [Float](repeating: 0.02, count: n)
            if n > 480 { for i in 0 ..< (n / 2) { input[i] = 0 } }
            var filtered = [Float](repeating: 0, count: n)
            try LocalSpeech.preserveSpeech(input, filtered: &filtered, rate: 48_000)
            #expect(filtered.count == n)
            #expect(abs(filtered[n - 1]) < 0.001)
        }
    }

    @Test func continuousSpeechSurvivesBriefFilterDropout() throws {
        let input = [Float](repeating: 0.25, count: 96_000)
        var filtered = [Float](repeating: 0.24, count: input.count)
        for i in 48_000 ..< 49_920 { filtered[i] = 0 }
        try LocalSpeech.preserveSpeech(input, filtered: &filtered, rate: 48_000)
        #expect(abs(filtered[48_960] - 0.25) < 0.001)
        #expect(abs(filtered[24_000] - 0.24) < 0.001)
    }

    @Test func noiseFloorTracksChanges() throws {
        var input = [Float](repeating: 0.001, count: 144_000)
        for i in 48_000 ..< 96_000 { input[i] = 0.05 }
        var filtered = [Float](repeating: 0, count: input.count)
        try LocalSpeech.preserveSpeech(input, filtered: &filtered, rate: 48_000)
        #expect(abs(filtered[72_000]) < 0.001)
        // The first and last 250 ms used to recover the removed noise.
        #expect(filtered[48_000 ..< 60_000].allSatisfy { abs($0) < 0.001 })
        #expect(filtered[84_000 ..< 96_000].allSatisfy { abs($0) < 0.001 })
    }

    @Test func cleanSpeechAndInvalidOutput() throws {
        let input = [Float](repeating: 0.25, count: 2001)
        var filtered = [Float](repeating: 0.249, count: input.count)
        try LocalSpeech.preserveSpeech(input, filtered: &filtered, rate: 48_000)
        #expect(filtered == input)
        #expect(throws: LocalSpeech.Failure.invalidOutput) {
            try LocalSpeech.preserveSpeech([0], filtered: &filtered, rate: 48_000)
        }
        filtered[0] = .nan
        #expect(throws: LocalSpeech.Failure.invalidOutput) {
            try LocalSpeech.preserveSpeech(input, filtered: &filtered, rate: 48_000)
        }
    }
}
