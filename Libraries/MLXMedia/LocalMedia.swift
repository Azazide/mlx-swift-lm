import Foundation
import MLX
import MLXLMCommon

#if canImport(AVFoundation) && canImport(CoreImage)
import AVFoundation
import CoreImage

/// Bounded local media for chat. Frame times use the start of the clip as origin.
public enum LocalMedia {
    public enum MediaError: Error { case localFileRequired, invalidVideo, invalidAudio }

    /// Even counts keep frames paired for temporal patch encoders.
    public static func frameCount(seconds: Double, budget: Int = 12) throws -> Int {
        guard seconds.isFinite, seconds > 0, seconds <= 3600, budget >= 2 else {
            throw MediaError.invalidVideo
        }
        return min(12, budget - budget % 2, 2 * Int(ceil(seconds / 2)))
    }

    public struct Movie: Sendable {
        public let images: [UserInput.Image]
        public let videos: [UserInput.Video]
        public let audios: [UserInput.Audio]
    }

    /// Decode once and choose either video tokens or the multi-image fallback.
    public static func movie(
        _ url: URL, architecture: String, includeAudio: Bool = false,
        frameBudget: Int = 12, stop: @Sendable () -> Bool = { false }
    ) async throws -> Movie {
        guard MediaCapabilities.videoInput(architecture) else { throw MediaError.invalidVideo }
        let stills = MediaCapabilities.frameArchitectures.contains(architecture)
        var video = try await videoFrames(
            url, budget: min(frameBudget, stills ? 4 : 12),
            useSampleTime: architecture == "gemma4_unified", stop: stop)
        guard case .frames(let frames) = video.source else { throw MediaError.invalidVideo }
        var audioClips = [UserInput.Audio]()
        if includeAudio {
            let asset = AVURLAsset(
                url: url,
                options: [
                    AVURLAssetReferenceRestrictionsKey: AVAssetReferenceRestrictions.forbidAll
                        .rawValue
                ])
            if try await !asset.loadTracks(withMediaType: .audio).isEmpty {
                var track = try await audio(url, maximumSeconds: 30, stop: stop)
                // Chat keeps audio and video in separate arrays. Preserve the pairing across copies.
                let id = UUID()
                video.soundtrackID = id
                track.soundtrackID = id
                audioClips.append(track)
            }
        }
        return Movie(
            images: stills ? frames.map { $0.image } : [],
            videos: stills ? [] : [video], audios: audioClips)
    }

    public static func videoFrames(
        _ url: URL, budget: Int = 12, stop: @Sendable () -> Bool = { false }
    ) async throws
        -> UserInput.Video
    {
        try await videoFrames(url, budget: budget, useSampleTime: false, stop: stop)
    }

    private static func videoFrames(
        _ url: URL, budget: Int, useSampleTime: Bool, stop: @Sendable () -> Bool
    ) async throws -> UserInput.Video {
        try Task.checkCancellation()
        guard url.isFileURL else { throw MediaError.localFileRequired }
        let asset = AVURLAsset(
            url: url,
            options: [
                AVURLAssetReferenceRestrictionsKey: AVAssetReferenceRestrictions.forbidAll.rawValue
            ])
        let duration = try await asset.load(.duration).seconds
        guard duration.isFinite, duration > 0, duration <= 3600,
            let track = try await asset.loadTracks(withMediaType: .video).first
        else { throw MediaError.invalidVideo }
        let size = try await track.load(.naturalSize)
        guard size.width > 0, size.height > 0, size.width * size.height <= 4096 * 2160 else {
            throw MediaError.invalidVideo
        }
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 448, height: 448)
        generator.requestedTimeToleranceBefore = CMTime(seconds: 0.1, preferredTimescale: 600)
        generator.requestedTimeToleranceAfter = generator.requestedTimeToleranceBefore
        let count = try frameCount(seconds: duration, budget: budget)
        let step = max(1, Int64((duration * 600 / Double(count)).rounded()))
        var frames = [UserInput.VideoFrame]()
        frames.reserveCapacity(count)
        for i in 0 ..< count {
            if Task.isCancelled || stop() { throw CancellationError() }
            let time = CMTime(
                seconds: duration * (Double(i) + 0.5) / Double(count), preferredTimescale: 600)
            let (image, actual) = try await generator.image(at: time)
            frames.append(
                .init(
                    image: .ciImage(CIImage(cgImage: image)),
                    timeStamp: useSampleTime
                        ? actual : CMTime(value: step * Int64(i), timescale: 600)))
        }
        return .frames(frames)
    }

    /// Decode a local file or a video's soundtrack to mono PCM for a model.
    public static func audio(
        _ url: URL, maximumSeconds: Int = 300, stop: @Sendable () -> Bool = { false }
    ) async throws -> UserInput.Audio {
        guard url.isFileURL else { throw MediaError.localFileRequired }
        try Task.checkCancellation()
        let asset = AVURLAsset(
            url: url,
            options: [
                AVURLAssetReferenceRestrictionsKey: AVAssetReferenceRestrictions.forbidAll.rawValue
            ])
        guard let track = try await asset.loadTracks(withMediaType: .audio).first,
            maximumSeconds > 0, maximumSeconds <= 1800
        else { throw MediaError.invalidAudio }
        let duration = try await asset.load(.duration).seconds
        guard duration.isFinite, duration > 0, duration <= Double(maximumSeconds) else {
            throw MediaError.invalidAudio
        }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16000,
                AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 32,
                AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false,
            ])
        guard reader.canAdd(output) else { throw MediaError.invalidAudio }
        reader.add(output)
        guard reader.startReading() else { throw MediaError.invalidAudio }
        defer { reader.cancelReading() }
        var samples = [Float]()
        samples.reserveCapacity(Int(duration * 16000))
        while let sample = output.copyNextSampleBuffer() {
            if Task.isCancelled || stop() { throw CancellationError() }
            guard let block = CMSampleBufferGetDataBuffer(sample) else {
                throw MediaError.invalidAudio
            }
            let size = CMBlockBufferGetDataLength(block)
            guard size % 4 == 0, size / 4 <= maximumSeconds * 16000 - samples.count else {
                throw MediaError.invalidAudio
            }
            let offset = samples.count
            guard size > 0 else { throw MediaError.invalidAudio }
            samples.append(contentsOf: repeatElement(0, count: size / 4))
            let status = samples.withUnsafeMutableBytes { buffer in
                CMBlockBufferCopyDataBytes(
                    block, atOffset: 0, dataLength: size,
                    destination: buffer.baseAddress!.advanced(by: offset * 4))
            }
            guard status == 0, samples[offset...].allSatisfy({ $0.isFinite }) else {
                throw MediaError.invalidAudio
            }
        }
        guard reader.status == .completed, !samples.isEmpty else { throw MediaError.invalidAudio }
        return .array(MLXArray(samples).materialized())
    }
}
#endif
