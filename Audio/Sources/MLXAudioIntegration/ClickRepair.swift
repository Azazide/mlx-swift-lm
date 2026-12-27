import MLXAudioCore

extension LocalSpeech {
    /// Repair short pulses in the original PCM. The matching windows have
    /// fixed upper bounds even on a recording made entirely of loud noise.
    static func repairSpreadClicks(_ pcm: inout [Float], rate: Int) throws {
        try Task.checkCancellation()
        guard pcm.count >= 32 else { return }
        let last = pcm.count - 1
        let width = min(8, max(3, rate / 6000))
        let template = rate == 48_000 ? clickTemplate : nil
        var i = 0
        while i <= last {
            if i % 8192 == 0 { try Task.checkCancellation() }
            defer { i += 1 }
            if let template {
                let value = curvature(pcm, i)
                let peak = abs(value)
                // A 3x interpolated lobe has two matching shoulders. Reject
                // unrelated peaks before evaluating the full projection.
                let boundary = i <= 1 || i >= last - 1
                if boundary
                    || peak >= 0.035
                        && abs(curvature(pcm, i - 1) - 0.75 * value) < 0.3 * peak
                        && abs(curvature(pcm, i + 1) - 0.75 * value) < 0.3 * peak,
                    subtractRinging(&pcm, at: i, template: template)
                {
                    continue
                }
            }
            // A narrow pulse has two opposite edges between quiet slopes.
            guard i >= 12, i + width + 12 <= last else { continue }
            let jump = pcm[i] - pcm[i - 1]
            let limit = abs(jump) / 6
            guard abs(jump) >= 0.08, jump.isFinite,
                (1 ... 10).allSatisfy({ j in abs(pcm[i - j] - pcm[i - j - 1]) < limit })
            else { continue }
            // Permit a flat top or a single rounded crest, never a run of
            // oscillations. Require a return to the previous baseline.
            var falling = false
            for end in (i + 1) ... (i + width) {
                let change = pcm[end] - pcm[end - 1]
                if abs(change) > limit {
                    if change * jump < 0 {
                        falling = true
                    } else if falling {
                        break
                    }
                }
                if abs(pcm[end] - pcm[i - 1]) > 2 * limit { continue }
                guard end > i + 1, falling, abs(change) > 2 * limit,
                    (1 ... 10).allSatisfy({ j in abs(pcm[end + j] - pcm[end + j - 1]) < limit })
                else { break }
                let step = (pcm[end] - pcm[i - 1]) / Float(end - i + 1)
                for j in i ..< end { pcm[j] = pcm[i - 1] + step * Float(j - i + 1) }
                break
            }
        }
    }

    private static func curvature(_ pcm: [Float], _ i: Int) -> Float {
        guard i > 0, i < pcm.count - 1 else { return 0 }
        return 2 * pcm[i] - pcm[i - 1] - pcm[i + 1]
    }

    // Measure the converter's impulse response once. If it isn't available,
    // the short-pulse repair can still run independently.
    private static let clickTemplate: [Float]? = {
        var impulse = [Float](repeating: 0, count: 128)
        let sourceCenter = impulse.count / 2
        let center = sourceCenter * (48_000 / 16_000)
        let radius = 42  // Capture the ringing within 0.875 ms on either side.
        impulse[sourceCenter] = 1
        guard let response = try? resampleAudio(impulse, from: 16_000, to: 48_000),
            response.count > center + radius
        else { return nil }
        return Array(response[(center - radius) ... (center + radius)])
    }()

    /// Fit second differences so a local speech slope is not subtracted.
    /// A signed projection handles both polarities and truncated edge clicks.
    private static func subtractRinging(
        _ pcm: inout [Float], at i: Int, template: [Float]
    ) -> Bool {
        let center = template.count / 2
        let last = pcm.count - 1
        var dot: Float = 0
        var signal: Float = 0
        var reference: Float = 0
        for j in max(1, i - 15) ... min(last - 1, i + 15) {
            let x = curvature(pcm, j)
            let y = curvature(template, center + j - i)
            dot += x * y
            signal += x * x
            reference += y * y
        }
        // Require at least 97.5% explained energy and reject nearby activity.
        guard reference > 0, dot * dot >= 0.975 * signal * reference else { return false }
        let gain = dot / reference
        guard gain.isFinite, abs(gain) >= 0.13 else { return false }
        let region = max(0, i - center) ... min(last, i + center)
        for j in region where abs(j - i) > 15 {
            if abs(curvature(pcm, j)) > 0.08 * abs(gain) { return false }
        }
        for j in region { pcm[j] -= gain * template[center + j - i] }
        return true
    }
}
