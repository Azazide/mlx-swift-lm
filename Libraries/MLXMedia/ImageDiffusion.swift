#if os(macOS)
import Foundation

/// Deterministic DDIM with the scaled-linear training schedule used by SD 1.5.
struct ImageDiffusion {
    let times: [Int]
    private let alpha: [Double]

    init(steps: Int) throws {
        guard (2...100).contains(steps) else { throw NativeImageGeneration.Failure.invalidInput }
        let stride = 1000 / steps
        times = (0..<steps).reversed().map { $0 * stride + 1 }
        var product = 1.0
        alpha = (0..<1000).map { t in
            let fraction = Double(t) / 999
            let root = sqrt(0.00085) * (1 - fraction) + sqrt(0.012) * fraction
            product *= 1 - root * root
            return product
        }
    }

    static func noise(seed: UInt64) -> [Float] {
        // SplitMix64 and Box-Muller. Open-interval uniforms avoid log(0).
        var state = seed
        func uniform() -> Double {
            state &+= 0x9E3779B97F4A7C15
            var x = state
            x = (x ^ (x >> 30)) &* 0xBF58476D1CE4E5B9
            x = (x ^ (x >> 27)) &* 0x94D049BB133111EB
            return (Double((x ^ (x >> 31)) >> 12) + 0.5) / 4503599627370496
        }
        var result = [Float]()
        result.reserveCapacity(4 * 64 * 64)
        for _ in 0..<(2 * 64 * 64) {
            let r = sqrt(-2 * log(uniform()))
            let angle = 2 * Double.pi * uniform()
            result.append(Float(r * cos(angle)))
            result.append(Float(r * sin(angle)))
        }
        return result
    }

    func advance(_ sample: inout [Float], prediction: [Float], step: Int, guidance: Float) throws {
        guard times.indices.contains(step), prediction.count == sample.count * 2 else {
            throw NativeImageGeneration.Failure.invalidModel
        }
        let a = alpha[times[step]]
        let previous = alpha[step + 1 < times.count ? times[step + 1] : 0]
        let scale = Float(sqrt(previous / a))
        let weight = Float(sqrt(1 - previous) - sqrt(previous / a * (1 - a)))
        for i in sample.indices {
            let unconditioned = prediction[i]
            let epsilon = unconditioned + guidance * (prediction[i + sample.count] - unconditioned)
            sample[i] = scale * sample[i] + weight * epsilon
            if !sample[i].isFinite { throw NativeImageGeneration.Failure.invalidOutput }
        }
    }
}
#endif
