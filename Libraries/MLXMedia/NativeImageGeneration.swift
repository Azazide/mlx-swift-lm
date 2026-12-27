#if os(macOS)
import CoreGraphics
import CoreML
import Foundation
import ImageIO

/// Local text-to-image inference for compiled Apple Core ML Stable Diffusion 1.5
/// checkpoints. Requires TextEncoder, Unet (or UnetChunk1 + UnetChunk2) and
/// VAEDecoder .mlmodelc directories plus the CLIP vocab.json and merges.txt.
/// Prompts use the first 75 CLIP tokens. Outputs a 512 × 512 sRGB PNG.
public enum NativeImageGeneration {
    public enum Failure: Error { case invalidInput, invalidModel, invalidOutput }

    public static func generate(
        prompt: String, model: URL, output: URL, steps: Int = 20, guidance: Float = 7.5,
        seed: UInt64 = .random(in: 0...UInt64(UInt32.max))
    ) async throws {
        guard model.isFileURL, output.isFileURL, output.pathExtension.lowercased() == "png",
            !FileManager.default.fileExists(atPath: output.path),
            (0...30).contains(guidance), prompt.utf8.count <= 4096,
            !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !prompt.contains("\0")
        else { throw Failure.invalidInput }
        try Task.checkCancellation()
        let schedule = try ImageDiffusion(steps: steps)
        let weights = try Checkpoint(model)
        let hidden = try autoreleasepool { try weights.embed(prompt) }
        let sample = try autoreleasepool {
            try weights.denoise(hidden: hidden, schedule: schedule, guidance: guidance, seed: seed)
        }
        try Task.checkCancellation()
        let png = try autoreleasepool { try weights.decode(sample) }
        try Task.checkCancellation()
        try png.write(to: output, options: .withoutOverwriting)
    }

    private struct Checkpoint {
        let root: URL
        let unet: [String]

        init(_ root: URL) throws {
            self.root = root
            unet = FileManager.default.fileExists(atPath: root.appendingPathComponent("Unet.mlmodelc").path)
                ? ["Unet"] : ["UnetChunk1", "UnetChunk2"]
            for name in ["TextEncoder", "VAEDecoder"] + unet {
                let url = root.appendingPathComponent(name + ".mlmodelc")
                let info = try url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
                guard info.isDirectory == true, info.isSymbolicLink != true else { throw Failure.invalidModel }
            }
        }

        func read(_ name: String) throws -> Data {
            let url = root.appendingPathComponent(name)
            let info = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
            guard info.isRegularFile == true, info.isSymbolicLink != true,
                let size = info.fileSize, (1...4_194_304).contains(size)
            else { throw Failure.invalidModel }
            return try Data(contentsOf: url)
        }

        func load(_ name: String) throws -> MLModel {
            try Task.checkCancellation()
            let config = MLModelConfiguration()
            config.computeUnits = .cpuAndGPU
            return try MLModel(contentsOf: root.appendingPathComponent(name + ".mlmodelc"), configuration: config)
        }

        func embed(_ prompt: String) throws -> [Float] {
            let tokenizer = try ImagePrompt(
                vocabulary: read("vocab.json"), merges: String(decoding: read("merges.txt"), as: UTF8.self))
            let encoder = try load("TextEncoder")
            var hidden = [Float]()
            for text in ["", prompt] {
                let ids = try tokenizer.tokens(text)
                let result = try encoder.predict(["input_ids": array(ids, [1, 77])])
                let vector = try floats(result, name: "last_hidden_state", shape: [1, 77, 768])
                // Apple's attention layout is [batch, channels, 1, tokens].
                for c in 0..<768 {
                    for token in 0..<77 { hidden.append(vector[token * 768 + c]) }
                }
            }
            return hidden
        }

        func denoise(hidden: [Float], schedule: ImageDiffusion, guidance: Float, seed: UInt64) throws -> [Float] {
            let models = try unet.map(load)
            let batch = models[0].inputShape("sample").first ?? 0
            guard batch == 1 || batch == 2 else { throw Failure.invalidModel }
            let width = 768 * 77
            let conditions = try stride(from: 0, to: 2, by: batch).map { i in
                try array(Array(hidden[(i * width)..<((i + batch) * width)]), [batch, 768, 1, 77])
            }
            var sample = ImageDiffusion.noise(seed: seed)
            for (step, t) in schedule.times.enumerated() {
                try Task.checkCancellation()
                let prediction = try autoreleasepool {
                    let shape = [batch, 4, 64, 64]
                    let latent = try array(batch == 2 ? sample + sample : sample, shape)
                    var eps = [Float]()
                    for condition in conditions {
                        var inputs = ["sample": latent, "encoder_hidden_states": condition]
                        var result = [String: MLMultiArray]()
                        for model in models {
                            // Some exports broadcast a single timestep across the pair.
                            let shape = model.inputShape("timestep")
                            if !shape.isEmpty {
                                guard shape == [1] || shape == [batch] else { throw Failure.invalidModel }
                                inputs["timestep"] = try array([Float](repeating: Float(t), count: shape[0]), shape)
                            }
                            result = try model.predict(inputs)
                            inputs.merge(result) { _, output in output }
                        }
                        eps += try floats(result, name: "noise_pred", shape: shape)
                    }
                    return eps
                }
                try schedule.advance(&sample, prediction: prediction, step: step, guidance: guidance)
            }
            return sample
        }

        func decode(_ sample: [Float]) throws -> Data {
            let decoder = try load("VAEDecoder")
            // Undo the 1.x VAE scale once, after the last diffusion step.
            let latent = try array(sample.map { $0 / 0.18215 }, [1, 4, 64, 64])
            let result = try decoder.predict(["z": latent])
            let pixels = try floats(result, name: "image", shape: [1, 3, 512, 512])
            return try NativeImageGeneration.png(pixels)
        }

        func array(_ values: [Float], _ shape: [Int]) throws -> MLMultiArray {
            guard values.count == shape.reduce(1, *) else { throw Failure.invalidModel }
            return MLMultiArray(MLShapedArray<Float>(scalars: values, shape: shape))
        }

        func floats(_ outputs: [String: MLMultiArray], name: String, shape: [Int]) throws -> [Float] {
            guard let result = outputs[name] ?? (outputs.count == 1 ? outputs.values.first : nil),
                result.shape.map(\.intValue) == shape
            else { throw Failure.invalidModel }
            let values = MLShapedArray<Float>(converting: result).scalars
            guard values.allSatisfy(\.isFinite) else { throw Failure.invalidOutput }
            return values
        }
    }

    static func png(_ pixels: [Float]) throws -> Data {
        let count = 512 * 512
        guard pixels.count == 3 * count else { throw Failure.invalidOutput }
        var bytes = Data(capacity: count * 3)
        for i in 0..<count {
            for c in 0..<3 {
                let value = pixels[i + count * c]
                guard value.isFinite else { throw Failure.invalidOutput }
                bytes.append(UInt8(((min(1, max(-1, value)) + 1) * 127.5).rounded()))
            }
        }
        let data = NSMutableData()
        guard let provider = CGDataProvider(data: bytes as CFData),
            let space = CGColorSpace(name: CGColorSpace.sRGB),
            let image = CGImage(
                width: 512, height: 512, bitsPerComponent: 8, bitsPerPixel: 24,
                bytesPerRow: 512 * 3, space: space, bitmapInfo: [], provider: provider,
                decode: nil, shouldInterpolate: false, intent: .defaultIntent),
            let destination = CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil)
        else { throw Failure.invalidOutput }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw Failure.invalidOutput }
        return data as Data
    }
}

private extension MLModel {
    func inputShape(_ key: String) -> [Int] {
        modelDescription.inputDescriptionsByName[key]?.multiArrayConstraint?.shape.map(\.intValue) ?? []
    }

    func predict(_ inputs: [String: MLMultiArray]) throws -> [String: MLMultiArray] {
        var fields = [String: MLFeatureValue]()
        for (name, description) in modelDescription.inputDescriptionsByName {
            guard let array = inputs[name], let constraint = description.multiArrayConstraint,
                array.shape == constraint.shape
            else { throw NativeImageGeneration.Failure.invalidModel }
            if array.dataType == constraint.dataType {
                fields[name] = MLFeatureValue(multiArray: array)
            } else {
                let converted = try MLMultiArray(shape: array.shape, dataType: constraint.dataType)
                if #available(macOS 15, *) {
                    array.transfer(to: converted)
                } else {
                    for index in 0..<array.count { converted[index] = array[index] }
                }
                fields[name] = MLFeatureValue(multiArray: converted)
            }
        }
        let output = try prediction(from: MLDictionaryFeatureProvider(dictionary: fields))
        var result = [String: MLMultiArray]()
        for key in output.featureNames { result[key] = output.featureValue(for: key)?.multiArrayValue }
        return result
    }
}
#endif
