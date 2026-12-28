// Copyright © 2026 Apple Inc.

import Foundation
import MLX

#if canImport(AVFoundation)
@preconcurrency import AVFoundation
#endif

#if canImport(AVFoundation)
extension UserInput.AudioFormat {
    public var asAudioFormatID: AudioFormatID {
        switch self {
        case .linearPCM:
            return kAudioFormatLinearPCM
        }
    }
}
#endif

extension UserInput.Audio {

    public func asMLXArray(processing: UserInput.AudioProcessing = .init()) async throws
        -> MaterializedArray
    {
        switch source {
        case .url(let url):
            #if canImport(AVFoundation)
            try Task.checkCancellation()
            guard processing.sampleRate.isFinite, processing.sampleRate > 0,
                let channels = AVAudioChannelCount(exactly: processing.channels), channels > 0
            else {
                throw UserInputError.unableToLoad(url)
            }
            let limit: Int
            if let frames = processing.maximumFrames {
                guard frames > 0, frames <= Int.max / processing.channels else {
                    throw UserInputError.unableToLoad(url)
                }
                limit = frames * processing.channels
            } else {
                limit = Int.max
            }
            let samples: [Float]
            if let file = try? AVAudioFile(forReading: url) {
                samples = try Self.decode(file, url: url, processing: processing, limit: limit)
            } else {
                // Containers Core Audio cannot open, such as movies.
                samples = try await Self.decodeWithAssetReader(
                    url, processing: processing, limit: limit)
            }
            try Task.checkCancellation()
            return MLXArray(samples).materialized()
            #else
            fatalError("Audio processing is not supported on this platform.")
            #endif
        case .array(let array):
            return array
        }
    }

    #if canImport(AVFoundation)

    /// Decodes with AVAudioFile and AVAudioConverter. Unlike AVAssetReader, these do not
    /// start the CoreAudio HAL, which can block on a microphone TCC check on headless hosts.
    private static func decode(
        _ file: AVAudioFile, url: URL, processing: UserInput.AudioProcessing, limit: Int
    ) throws -> [Float] {
        let channels = AVAudioChannelCount(processing.channels)
        guard
            let target = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: processing.sampleRate,
                channels: channels, interleaved: true)
        else {
            throw UserInputError.unableToLoad(url)
        }

        let source = file.processingFormat
        guard file.length > 0 else { return [] }

        // Read a second at a time: the whole file in its own format can take several
        // times the memory of the converted samples. A shorter file needs no more.
        let chunkFrames = AVAudioFrameCount(
            min(file.length, AVAudioFramePosition(max(1, source.sampleRate.rounded(.up)))))
        guard let input = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: chunkFrames) else {
            throw UserInputError.unableToLoad(url)
        }

        let ratio = target.sampleRate / source.sampleRate
        var result: [Float] = []
        let estimate = (Double(file.length) * ratio).rounded(.up) * Double(channels)
        if let count = Int(exactly: estimate) {
            result.reserveCapacity(min(count, limit))
        }

        if source.sampleRate == target.sampleRate, source.channelCount == 1, channels == 1 {
            while file.framePosition < file.length, result.count < limit {
                try Task.checkCancellation()
                try file.read(into: input, frameCount: chunkFrames)
                guard input.frameLength > 0 else { break }
                appendSamples(of: input, to: &result, limit: limit)
            }
            return result
        }

        guard let converter = AVAudioConverter(from: source, to: target) else {
            throw UserInputError.unableToLoad(url)
        }
        converter.downmix = true

        let capacity = (Double(chunkFrames) * ratio).rounded(.up) + 1024
        guard let frames = AVAudioFrameCount(exactly: capacity),
            let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: frames)
        else {
            throw UserInputError.unableToLoad(url)
        }
        var readError: Error?
        while true {
            try Task.checkCancellation()
            var error: NSError?
            let status = converter.convert(to: output, error: &error) { _, inputStatus in
                do {
                    if file.framePosition < file.length {
                        try file.read(into: input, frameCount: chunkFrames)
                    } else {
                        input.frameLength = 0
                    }
                } catch {
                    readError = error
                    input.frameLength = 0
                }
                guard input.frameLength > 0 else {
                    inputStatus.pointee = .endOfStream
                    return nil
                }
                inputStatus.pointee = .haveData
                return input
            }
            if let readError { throw readError }
            if let error { throw error }
            appendSamples(of: output, to: &result, limit: limit)
            switch status {
            case .haveData:
                if result.count == limit { return result }
            case .endOfStream, .inputRanDry:
                return result
            case .error:
                throw UserInputError.unableToLoad(url)
            @unknown default:
                return result
            }
        }
    }

    /// Appends the interleaved float samples of `buffer` to `result`.
    private static func appendSamples(
        of buffer: AVAudioPCMBuffer, to result: inout [Float], limit: Int
    ) {
        guard let data = buffer.floatChannelData else { return }
        let count = Int(buffer.frameLength) * Int(buffer.format.channelCount)
        let kept = min(count, limit - result.count)
        result.append(contentsOf: UnsafeBufferPointer(start: data[0], count: kept))
    }

    private static func decodeWithAssetReader(
        _ url: URL, processing: UserInput.AudioProcessing, limit: Int
    ) async throws -> [Float] {
        let asset = AVURLAsset(url: url)

        guard let track = try await asset.loadTracks(withMediaType: .audio).first else {
            throw UserInputError.noAudioData(url)
        }

        let settings: [String: Any] = [
            AVFormatIDKey: processing.audioFormat.asAudioFormatID,
            AVSampleRateKey: processing.sampleRate,
            AVNumberOfChannelsKey: processing.channels,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: false,
        ]

        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        let reader = try AVAssetReader(asset: asset)
        reader.add(output)
        reader.startReading()
        defer {
            if reader.status == .reading { reader.cancelReading() }
        }

        var samples: [Float] = []

        while let sampleBuffer = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { continue }

            let stride = MemoryLayout<Float>.size
            let length = CMBlockBufferGetDataLength(blockBuffer)
            guard length.isMultiple(of: stride) else { throw UserInputError.unableToLoad(url) }
            let count = min(length / stride, limit - samples.count)
            guard count > 0 else { continue }
            let offset = samples.count
            samples.append(contentsOf: repeatElement(0, count: count))
            try samples.withUnsafeMutableBufferPointer { buffer in
                guard let base = buffer.baseAddress else { throw UserInputError.unableToLoad(url) }
                let status = CMBlockBufferCopyDataBytes(
                    blockBuffer, atOffset: 0, dataLength: count * stride,
                    destination: base.advanced(by: offset))
                guard status == kCMBlockBufferNoErr else { throw UserInputError.unableToLoad(url) }
            }
            if samples.count == limit { return samples }
        }

        guard reader.status == .completed else {
            throw reader.error ?? UserInputError.unableToLoad(url)
        }

        return samples
    }

    #endif
}
