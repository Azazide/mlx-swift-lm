#if os(macOS)
import CoreML
import Foundation
import ImageIO
import Testing

@testable import MLXMedia

struct NativeImageGenerationTests {
    private let vocab = Data(
        #"{"<|startoftext|>":49406,"<|endoftext|>":49407,"cat</w>":7,"Ã":8,"©</w>":9}"#.utf8)
    private let merges = "#version: 0.2\nc a\nca t</w>\n"

    @Test func clipTokens() throws {
        let prompt = try ImagePrompt(vocabulary: vocab, merges: merges)
        let tokens = try prompt.tokens("   CAT é ")
        #expect(Array(tokens.prefix(4)) == [49406, 7, 8, 9])
        #expect(tokens.count == 77)
        #expect(tokens.dropFirst(4).allSatisfy { $0 == 49407 })
        let truncated = try prompt.tokens(String(repeating: "cat ", count: 100))
        #expect(truncated.count == 77)
        #expect(truncated[75] == 7)
        #expect(truncated.last == 49407)
        #expect(throws: NativeImageGeneration.Failure.invalidModel) { try prompt.tokens("dog") }
    }

    @Test func seededNoiseAndGuidance() throws {
        let a = ImageDiffusion.noise(seed: 0)
        #expect(a.count == 16384)
        #expect(a == ImageDiffusion.noise(seed: 0))
        #expect(a != ImageDiffusion.noise(seed: 1))
        #expect(a.allSatisfy { $0.isFinite })
        let schedule = try ImageDiffusion(steps: 20)
        #expect(schedule.times.first == 951)
        #expect(schedule.times.last == 1)
        var guided: [Float] = [1]
        var single = guided
        try schedule.advance(&guided, prediction: [1, 2], step: 0, guidance: 3)
        try schedule.advance(&single, prediction: [4, 4], step: 0, guidance: 1)
        #expect(guided == single)
        #expect(guided[0] < 1)
        #expect(throws: NativeImageGeneration.Failure.invalidInput) { try ImageDiffusion(steps: 0) }
    }

    @Test func pixelOrder() throws {
        let plane = 512 * 512
        var pixels = [Float](repeating: -1, count: plane * 3)
        pixels[0] = 1
        pixels[plane] = 0
        let png = try NativeImageGeneration.png(pixels)
        let source = try #require(CGImageSourceCreateWithData(png as CFData, nil))
        let image = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        #expect(image.width == 512 && image.height == 512)
        let provider = try #require(image.dataProvider?.data)
        #expect(Array((provider as Data).prefix(3)) == [255, 128, 0])
        pixels[0] = .nan
        #expect(throws: NativeImageGeneration.Failure.invalidOutput) {
            try NativeImageGeneration.png(pixels)
        }
    }

    // Tiny weightless Core ML networks with the public SD 1.5 interface. Each
    // sums the means of its inputs and broadcasts a scaled value to the output.
    // Encode the Core ML protobuf directly to avoid binary fixtures or Python.
    private func network(_ inputs: [(String, [Int])], output: String, shape: [Int]) -> Data {
        func varint(_ n: Int) -> Data {
            if n < 128 { return Data([UInt8(n)]) }
            return Data([UInt8(128 + n % 128)]) + varint(n >> 7)
        }
        func number(_ id: Int, _ value: Int) -> Data { varint(id * 8) + varint(value) }
        func field(_ id: Int, _ bytes: Data) -> Data {
            varint(id * 8 + 2) + varint(bytes.count) + bytes
        }
        func name(_ id: Int, _ value: String) -> Data { field(id, Data(value.utf8)) }
        func dimensions(_ id: Int, _ shape: [Int]) -> Data {
            shape.reduce(into: Data()) { $0 += number(id, $1) }
        }
        func feature(_ key: String, _ shape: [Int]) -> Data {
            name(1, key) + field(3, field(5, dimensions(1, shape) + number(2, 65568)))
        }
        func layer(_ type: Int, _ config: Data, _ inputs: [String], _ output: String) -> Data {
            let args = inputs.reduce(into: Data()) { $0 += name(2, $1) }
            return field(1, name(1, "L" + output) + args + name(3, output) + field(type, config))
        }
        var description = Data()
        var multiplier: Float = 0.00001
        let fill = Data([13]) + withUnsafeBytes(of: &multiplier) { Data($0) } + dimensions(2, shape)
        var layers = layer(1085, fill, [], "scale")
        var sum = "mean0"
        for (i, input) in inputs.enumerated() {
            description += field(1, feature(input.0, input.1))
            let mean = "mean\(i)"
            layers += layer(1280, number(3, 1), [input.0], mean)
            if i > 0 {
                let next = "sum\(i)"
                layers += layer(880, Data(), [sum, mean], next)
                sum = next
            }
        }
        description += field(10, feature(output, shape))
        layers += layer(900, Data(), ["scale", sum], output)
        return number(1, 5) + field(2, description) + field(500, number(5, 1) + layers)
    }

    @Test(arguments: ["pair", "broadcast", "split", "single"])
    func generateWithSyntheticModels(layout: String) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        try vocab.write(to: root.appendingPathComponent("vocab.json"))
        try Data(merges.utf8).write(to: root.appendingPathComponent("merges.txt"))
        let batch = layout == "single" ? 1 : 2
        let latent = [batch, 4, 64, 64]
        let time = layout == "broadcast" ? [1] : [batch]
        let condition = [batch, 768, 1, 77]
        var models = [
            "TextEncoder": network([("input_ids", [1, 77])], output: "last_hidden_state", shape: [1, 77, 768]),
            "VAEDecoder": network([("z", [1, 4, 64, 64])], output: "image", shape: [1, 3, 512, 512]),
        ]
        if layout == "split" {
            models["UnetChunk1"] = network(
                [("sample", latent), ("timestep", time)], output: "intermediate", shape: latent)
            models["UnetChunk2"] = network(
                [("intermediate", latent), ("encoder_hidden_states", condition)],
                output: "noise_pred", shape: latent)
        } else {
            models["Unet"] = network(
                [("sample", latent), ("timestep", time), ("encoder_hidden_states", condition)],
                output: "noise_pred", shape: latent)
        }
        for (name, model) in models {
            let source = root.appendingPathComponent(name + ".mlmodel")
            try model.write(to: source)
            let compiled = try await MLModel.compileModel(at: source)
            try FileManager.default.moveItem(at: compiled, to: root.appendingPathComponent(name + ".mlmodelc"))
        }
        let output = root.appendingPathComponent("test.png")
        try await NativeImageGeneration.generate(prompt: "cat", model: root, output: output, steps: 2, seed: 0)
        let png = try Data(contentsOf: output)
        #expect(png.starts(with: [137, 80, 78, 71, 13, 10, 26, 10]))
        await #expect(throws: NativeImageGeneration.Failure.invalidInput) {
            try await NativeImageGeneration.generate(prompt: "cat", model: root, output: output)
        }
        #expect(try Data(contentsOf: output) == png)
    }
}
#endif
