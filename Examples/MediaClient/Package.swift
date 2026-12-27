// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "MediaClient",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(name: "LanguageModels", path: "../.."),
        .package(path: "../../Audio"),
    ],
    targets: [
        .executableTarget(
            name: "MediaClient",
            dependencies: [
                .product(name: "MLXMedia", package: "LanguageModels"),
                .product(name: "MLXAudioIntegration", package: "Audio"),
            ])
    ])
