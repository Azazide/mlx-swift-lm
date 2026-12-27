// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MLXAudioIntegration",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [.library(name: "MLXAudioIntegration", targets: ["MLXAudioIntegration"])],
    dependencies: [
        .package(name: "mlx-swift-lm", path: ".."),
        .package(url: "https://github.com/Neywa-Labs/mlx-audio-swift", revision: "ea001a1087a813abd1d73d7267fb9f807bddb319"),
        .package(url: "https://github.com/ml-explore/mlx-swift", revision: "5062160f61fc7e5d9e0612ad507f3b412085200b"),
    ],
    targets: [
        .target(name: "MLXAudioIntegration", dependencies: [
            .product(name: "MLXModelCache", package: "mlx-swift-lm"),
            .product(name: "MLXAudioVAD", package: "mlx-audio-swift"),
            .product(name: "MLXAudioSTS", package: "mlx-audio-swift"),
            .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
            .product(name: "MLXAudioSTT", package: "mlx-audio-swift"),
            .product(name: "MLXAudioTTS", package: "mlx-audio-swift"),
            .product(name: "MLX", package: "mlx-swift"),
        ]),
        .testTarget(name: "MLXAudioIntegrationTests", dependencies: [
            "MLXAudioIntegration", .product(name: "MLX", package: "mlx-swift"),
        ])
    ]
)
