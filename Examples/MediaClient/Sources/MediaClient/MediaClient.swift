import Foundation
import MLXAudioIntegration
import MLXMedia

@main
enum MediaClient {
    static func main() async throws {
        let args = CommandLine.arguments
        let language: String?
        switch args.count {
        case 2, 3:
            language = Locale.preferredLanguages.first
        case 5 where args[3] == "--language" && (2...3).contains(args[4].count)
            && args[4].allSatisfy({ $0.isASCII && $0.isLetter }):
            language = args[4].lowercased()
        default:
            FileHandle.standardError.write(Data("Usage: MediaClient MODEL_DIRECTORY [INPUT_AUDIO [--language CODE]]\n".utf8))
            exit(64)
        }
        let folder = URL(fileURLWithPath: args[1], isDirectory: true)
        let data = try Data(contentsOf: folder.appendingPathComponent("config.json"))
        let capabilities = try MediaCapabilities.inspect(configuration: data)
        print(capabilities.task.rawValue, capabilities.inputs.map { $0.rawValue }.sorted())
        if capabilities.task == .transcription, args.count >= 3 {
            let file = URL(fileURLWithPath: args[2])
            print(try await LocalSpeech.transcribe(file, model: folder, language: language))
        }
    }
}
