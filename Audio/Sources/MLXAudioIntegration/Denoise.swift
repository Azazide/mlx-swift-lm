extension LocalSpeech {
    /// Repair isolated impulses at the source rate, before the sample-rate
    /// converter spreads them into neighbouring samples. Leave steps alone.
    static func repairClicks(_ pcm: inout [Float]) throws {
        let last = pcm.count - 1
        guard last >= 12 else { return }
        for i in [0, last] {
            let step = i == 0 ? 1 : -1
            let jump = abs(pcm[i] - pcm[i + step])
            guard jump >= 0.08, jump.isFinite else { continue }
            // Without both neighbours, only repair an otherwise quiet edge.
            if (1 ... 10).allSatisfy({ k in
                let j = i + k * step
                return 8 * abs(pcm[j] - pcm[j + step]) < jump
            }) {
                pcm[i] = pcm[i + step]
            }
        }

        for i in 1 ..< last {
            if i % 8192 == 0 { try Task.checkCancellation() }
            let left = pcm[i] - pcm[i - 1]
            guard abs(left) >= 0.06 else { continue }
            let right = pcm[i] - pcm[i + 1]
            let peak = abs(left + right) * 0.5
            guard left * right > 0, abs(right) >= 0.06, peak.isFinite,
                abs(left - right) <= peak * 0.8
            else { continue }
            // Curvature rejects tones and sibilants while tolerating sloped speech.
            // Skip adjacent differences that include the candidate itself.
            let nearby = max(1, i - 10) ... min(last - 1, i + 10)
            guard
                nearby.allSatisfy({ j in
                    abs(j - i) <= 1 || 6 * abs(pcm[j] - (pcm[j - 1] + pcm[j + 1]) * 0.5) < peak
                })
            else { continue }
            pcm[i] = (pcm[i - 1] + pcm[i + 1]) * 0.5
        }
    }

    /// DeepFilterNet compensates for its own delay. Limit the amount subtracted
    /// when the residual contains substantially more power than the local noise.
    static func preserveSpeech(_ input: [Float], filtered: inout [Float], rate: Int) throws {
        guard !input.isEmpty, input.count == filtered.count, rate > 0 else {
            throw Failure.invalidOutput
        }
        let frame = max(1, rate / 50)  // 20 ms
        var residual = [Float]()
        var background = [Float]()
        var mostlyRemoved = [Bool]()
        var total: Double = 0
        for start in stride(from: 0, to: input.count, by: frame) {
            try Task.checkCancellation()
            let end = min(start + frame, input.count)
            var power: Float = 0
            var removed: Float = 0
            for i in start ..< end {
                let delta = input[i] - filtered[i]
                power += input[i] * input[i]
                removed += delta * delta
            }
            guard power.isFinite, removed.isFinite else { throw Failure.invalidOutput }
            total += Double(power)
            let count = Float(end - start)
            residual.append(removed / count)
            mostlyRemoved.append(removed >= 0.8 * power && power > 0)
            // Ignore digital padding. Noise cannot exceed the input or the removed signal.
            background.append(power / count > 1e-12 ? min(power, removed) / count : -1)
        }

        // Estimate the floor from the quietest decile within 320 ms either
        // side. Preserve the input when the floor is 33 dB below the clip.
        let quiet = Float(total / Double(input.count)) * 5e-4
        var gains = [Float]()
        for i in residual.indices {
            let window = max(0, i - 16) ..< min(background.count, i + 17)
            let levels = background[window].filter { $0 >= 0 }.sorted()
            var floor = levels.isEmpty ? 0 : levels[levels.count / 10]
            // A quieter neighbour masks the edges of a noise burst. Trust a
            // single side only when the filter removed most of the frame and
            // at least 16 levels show a stable floor (central spread <= 3 dB).
            if mostlyRemoved[i] {
                for side in [window.lowerBound ... i, i ... (window.upperBound - 1)] {
                    let values = background[side].filter { $0 >= 0 }.sorted()
                    guard values.count >= 16 else { continue }
                    let low = values[values.count / 10]
                    if values[values.count - 2] <= 2 * low {
                        floor = max(floor, low)
                    }
                }
            }
            // A small margin offsets the low bias of the lower percentile.
            let noise = floor * 1.25
            let gain = noise <= quiet ? 0 : min(1, noise / max(1e-12, residual[i]))
            gains.append(gain)
        }

        let hop = max(1, rate / 2000)
        let bursts = try burstMix(input, filtered: filtered, hop: hop)
        // Interpolate between frame centres to avoid clicks at speech boundaries.
        for j in gains.indices {
            try Task.checkCancellation()
            let start = j * frame
            let gain = gains[j]
            let left = gains[max(0, j - 1)] - gain
            let right = gains[min(gains.count - 1, j + 1)] - gain
            for i in start ..< min(start + frame, input.count) {
                let offset = (Float(i - start) + 0.5) / Float(frame) - 0.5
                let base = gain + abs(offset) * (offset < 0 ? left : right)
                let k = i / hop
                let t = (Float(i % hop) + 0.5) / Float(hop) - 0.5
                let other = t < 0 ? max(0, k - 1) : min(k + 1, bursts.count - 1)
                let burst = bursts[k] + abs(t) * (bursts[other] - bursts[k])
                let mix = max(base, burst)
                filtered[i] = input[i] + mix * (filtered[i] - input[i])
            }
        }
    }
}
