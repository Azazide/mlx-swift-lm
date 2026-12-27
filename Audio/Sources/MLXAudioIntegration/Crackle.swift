extension LocalSpeech {
    // A fourth difference largely rejects the slope and curvature of voiced
    // speech. Work in 8 ms windows, carrying unfinished pulses across boundaries.
    static func repairCrackle(_ pcm: inout [Float], rate: Int) throws {
        try Task.checkCancellation()
        guard (8000 ... 48000).contains(rate), pcm.count >= rate / 100 else { return }
        let hop = rate / 2000
        let window = 16 * hop
        var marks = [Float](repeating: 0, count: window)
        var peaks = [Float](repeating: 0, count: 16)
        var first: ClosedRange<Int>?
        var last: ClosedRange<Int>?
        var repairedThrough = 0
        var start = -1
        var end = -1
        var strong = false
        var peak: Float = 0

        func difference(_ i: Int) -> Float {
            abs(6 * pcm[i] - 4 * (pcm[i - 1] + pcm[i + 1]) + (pcm[i - 2] + pcm[i + 2]))
        }

        // Cubic Hermite interpolation through the two clean edges, matching
        // the slope just outside each edge.
        func interpolate(_ a: Int, _ b: Int, _ i: Int) -> Float {
            let width = Float(b - a)
            let t = Float(i - a) / width
            let delta = pcm[b] - pcm[a]
            let left = (pcm[a] - pcm[a - 1]) * width
            let right = (pcm[b + 1] - pcm[b]) * width
            let curve = ((1 - t) * (left - delta) - t * (right - delta)) * t * (1 - t)
            return pcm[a] + t * delta + curve
        }

        func finishPulse() {
            defer {
                start = -1
                strong = false
                peak = 0
            }
            guard strong, end - start <= max(10, rate / 1400) else { return }
            while start < end && difference(start) < peak * 0.04 { start += 1 }
            // A sustained high-frequency run can be part of a consonant.
            var run = 0
            for i in start ... end {
                run = difference(i) > peak * 0.6 ? run + 1 : 0
                if run >= 6 { return }
            }
            let a = start + 1
            let b = end - 1
            guard b > a + 1 else { return }
            // Skip uncertain edges and curves that would change the signal
            // more than the measured impulse can explain.
            let left = abs(pcm[a] - 2 * pcm[a - 1] + pcm[a - 2])
            let right = abs(pcm[b] - 2 * pcm[b + 1] + pcm[b + 2])
            guard max(left, right) * Float(b - a) < peak * 0.3 else { return }
            for i in a + 1 ..< b {
                let estimate = interpolate(a, b, i)
                if abs(pcm[i] - estimate) > peak * 0.52 || abs(estimate) > 1 { return }
            }
            // Count across window boundaries. Only the last two candidates
            // can still be needed to confirm a new train.
            let span = a ... b
            if let first, let last, a - first.lowerBound <= rate / 12 {
                for region in [first, last, span] where region.lowerBound > repairedThrough {
                    let lo = region.lowerBound
                    let hi = region.upperBound
                    for i in lo + 1 ..< hi { pcm[i] = interpolate(lo, hi, i) }
                }
                repairedThrough = b
            }
            first = last
            last = span
        }

        for offset in stride(from: 2, to: pcm.count - 2, by: window) {
            try Task.checkCancellation()
            let n = min(window, pcm.count - 2 - offset)
            let cells = (n + hop - 1) / hop
            for j in 0 ..< cells { peaks[j] = 0 }
            for j in 0 ..< n {
                let height = difference(offset + j)
                marks[j] = height
                peaks[j / hop] = max(peaks[j / hop], height)
            }
            // Estimate typical detail from the lower third of half-ms peaks.
            peaks[..<cells].sort()
            let threshold = max(0.018, peaks[cells / 3] * 6)
            for j in 0 ..< n {
                let i = offset + j
                if start >= 0, i > end + 4 { finishPulse() }
                guard marks[j] >= max(threshold * 0.3, peak * 0.04) else { continue }
                if start < 0 { start = i }
                strong = strong || marks[j] >= threshold
                peak = max(peak, marks[j])
                end = i
            }
            if offset + n == pcm.count - 2, start >= 0 { finishPulse() }
        }
    }

    // The 20 ms speech guard can restore an entire train of short bursts.
    // Look for peaks in what the model removed, with half-millisecond resolution.
    static func burstMix(_ input: [Float], filtered: [Float], hop: Int) throws -> [Float] {
        let count = (input.count + hop - 1) / hop
        var mix = [Float](repeating: 0, count: count)
        guard count >= 25 else { return mix }
        var peaks = [Float](repeating: 0, count: count)
        for i in 0 ..< count {
            if i % 256 == 0 { try Task.checkCancellation() }
            var peak: Float = 0
            for j in i * hop ..< min(input.count, (i + 1) * hop) {
                peak = max(peak, abs(input[j] - filtered[j]))
            }
            peaks[i] = peak
        }

        // Require three distinct transients in 90 ms. Taper each repair over
        // the adjacent hops so we do not switch abruptly to the wet signal.
        func mark(_ i: Int, _ gain: Float) {
            for j in max(0, i - 2) ... min(count - 1, i + 2) {
                mix[j] = max(mix[j], abs(i - j) == 2 ? gain * 0.5 : gain)
            }
        }
        var first = (index: -1, gain: Float.zero)
        var last = first
        for i in peaks.indices {
            if i % 256 == 0 { try Task.checkCancellation() }
            let peak = peaks[i]
            guard peak > 0.025,
                i > 0, peak > peaks[i - 1],
                peak == peaks[max(0, i - 2) ... min(count - 1, i + 2)].max()
            else { continue }
            let levels = peaks[max(0, i - 12) ... min(count - 1, i + 12)].sorted()
            let limit = max(0.025, 4 * levels[levels.count / 2])
            guard peak > limit, last.index < 0 || i - last.index >= 3 else { continue }
            // A spike or dropout created by the model is not input crackle.
            // Require a smaller deviation from the local slope after filtering.
            let start = i * hop
            let end = min(start + hop, input.count)
            guard let j = (start ..< end).first(where: { abs(input[$0] - filtered[$0]) == peak }),
                j + hop < input.count
            else { continue }
            let dry = input[j] - 0.5 * (input[j - hop] + input[j + hop])
            let wet = filtered[j] - 0.5 * (filtered[j - hop] + filtered[j + hop])
            guard abs(dry) - abs(wet) > peak * 0.4 else { continue }
            let gain = min(1, peak / limit - 1)
            if first.index >= 0, i - first.index <= 180 {
                mark(first.index, first.gain)
                mark(last.index, last.gain)
                mark(i, gain)
            }
            first = last
            last = (i, gain)
        }
        return mix
    }
}
