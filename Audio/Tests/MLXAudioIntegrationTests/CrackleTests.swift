import Foundation
import Testing

@testable import MLXAudioIntegration

struct CrackleTests {
    @Test(arguments: [8000, 16000, 44100, 48000])
    func restoresRepeatedQuietPulses(rate: Int) throws {
        let source = (0 ..< rate).map { 0.15 * sin(Float($0) * 400 / Float(rate)) }
        var pcm = source
        for i in stride(from: rate / 10, to: rate * 9 / 10, by: rate / 100) {
            pcm[i] += 0.035
            pcm[i + 1] -= 0.025
        }
        try LocalSpeech.repairCrackle(&pcm, rate: rate)
        #expect(pcm.count == source.count)
        let error = zip(pcm, source).map { abs($0 - $1) }.max() ?? 1
        #expect(error < 0.003)
    }

    @Test func preservesCleanSpeechEdgesAndIsolatedPulses() throws {
        var input = (0 ..< 12000).map { 0.3 * sin(Float($0) * 0.54) }
        input += [Float](repeating: 0.2, count: 6000)
        input += [Float](repeating: 0, count: 6001)
        input[19000] = -0.04
        var repaired = input
        try LocalSpeech.repairCrackle(&repaired, rate: 48000)
        #expect(repaired == input)
    }

    @Test func preservesRepeatedHighFrequencyRuns() throws {
        var input = [Float](repeating: 0, count: 12000)
        for i in stride(from: 512, to: 10000, by: 800) {
            for j in 0 ..< 26 { input[i + j] = j.isMultiple(of: 2) ? 0.25 : -0.25 }
        }
        var repaired = input
        try LocalSpeech.repairCrackle(&repaired, rate: 48000)
        #expect(repaired == input)
    }

    @Test func keepsBroadCrackleOutOfRestoredSpeech() throws {
        var input = [Float](repeating: 0.2, count: 48001)
        let centers = Array(stride(from: 12000, through: 35000, by: 503))
        for i in centers {
            for j in -20 ... 20 { input[i + j] += 0.2 * cos(Float(j) * 0.075) }
        }
        var filtered = [Float](repeating: 0.2, count: input.count)
        try LocalSpeech.preserveSpeech(input, filtered: &filtered, rate: 48000)
        #expect(centers.allSatisfy { abs(filtered[$0] - 0.2) < 0.001 })
        #expect(filtered[0] == 0.2 && filtered.last == 0.2)
    }

    @Test func neverRestoresSpikesOrDropoutsCreatedByTheModel() throws {
        let input = [Float](repeating: 0.2, count: 48001)
        var filtered = input
        for i in stride(from: 12000, through: 35000, by: 503) {
            filtered[i] = i.isMultiple(of: 2) ? 0 : 0.4
        }
        try LocalSpeech.preserveSpeech(input, filtered: &filtered, rate: 48000)
        #expect(filtered == input)
    }

    @Test func confirmsATrainAcrossDetectionWindows() throws {
        var input = [Float](repeating: 0, count: 6200)
        for i in [480, 4320, 4800, 5280] {
            input[i] = 0.035
            input[i + 1] = -0.025
        }
        try LocalSpeech.repairCrackle(&input, rate: 48000)
        #expect(input[480] == 0.035)
        #expect(input[4300...].allSatisfy { $0 == 0 })
    }

    @Test func stopsBeforeRepairingACancelledClip() async {
        let cancelled = await Task {
            withUnsafeCurrentTask { $0?.cancel() }
            var pcm = [Float](repeating: 0, count: 1000)
            do {
                try LocalSpeech.repairCrackle(&pcm, rate: 8000)
            } catch is CancellationError {
                return true
            } catch {}
            return false
        }.value
        #expect(cancelled)
    }
}
