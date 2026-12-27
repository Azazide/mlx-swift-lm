import Foundation
import Testing

@testable import MLXAudioIntegration

struct ClickRepairTests {
    @Test func removesRingingOnSpeechAndAtFileBoundaries() throws {
        let clean = (0 ..< 2400).map { 0.2 * sin(Float($0) * 0.08) }
        var source = clean
        for i in [0, 400, 800, 1400, 2399] { source[i] += i < 600 ? 0.5 : -0.5 }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        func upsample(_ samples: [Float], named name: String) throws -> [Float] {
            let url = root.appendingPathComponent(name)
            try GeneratedAudio(samples: samples, rate: 16_000).writeWAV(to: url)
            return try LocalSpeech.speechSamples(url, rate: 48_000).asArray(Float.self)
        }
        var pcm = try upsample(source, named: "clicks.wav")
        let target = try upsample(clean, named: "clean.wav")
        try LocalSpeech.repairCrackle(&pcm, rate: 48_000)
        try LocalSpeech.repairClicks(&pcm)
        try LocalSpeech.repairSpreadClicks(&pcm, rate: 48_000)
        #expect(pcm.count == target.count)
        let error = zip(pcm, target).map { abs($0 - $1) }.max() ?? 1
        #expect(error < 0.04)
    }

    @Test func interpolatesShortPulsesOnSlopes() throws {
        let clean = (0 ..< 1024).map { Float($0) / 4096 }
        var pcm = clean
        for i in 100 ..< 102 { pcm[i] -= 0.3 }
        for i in 400 ..< 407 { pcm[i] += 0.3 }
        for i in 600 ..< 605 { pcm[i] += Float(3 - abs(i - 602)) * 0.125 }
        try LocalSpeech.repairSpreadClicks(&pcm, rate: 48_000)
        #expect(pcm == clean)
    }

    @Test func cancellationStopsBeforeModifyingSamples() async throws {
        let stopped = await Task {
            withUnsafeCurrentTask { $0?.cancel() }
            var pcm = [Float](repeating: 0, count: 256)
            pcm[30] = 0.4
            pcm[31] = 0.4
            do {
                try LocalSpeech.repairSpreadClicks(&pcm, rate: 48_000)
            } catch is CancellationError {
                return pcm[30] == 0.4
            } catch {}
            return false
        }.value
        #expect(stopped)
    }

    @Test func preservesTonesStepsAndConsonantBursts() throws {
        var pcm = (0 ..< 2048).map { sin(Float($0) * 0.81) * 0.4 }
        pcm += [Float](repeating: 0.5, count: 256)
        pcm += [Float](repeating: 0, count: 256)
        for i in 2350 ..< 2380 { pcm[i] = i.isMultiple(of: 2) ? 0.3 : -0.4 }
        let original = pcm
        try LocalSpeech.repairSpreadClicks(&pcm, rate: 48_000)
        #expect(pcm == original)
    }
}
