import Foundation

enum Engine: String, CaseIterable, Codable {
    case lama, sdxl, flux

    var name: String {
        switch self {
        case .lama: return "Big-LaMa"
        case .sdxl: return "OSOR-SDXL"
        case .flux: return "OSOR-FLUX"
        }
    }

    var detail: String {
        switch self {
        case .lama: return "Fast touch-ups on simple backgrounds."
        case .sdxl: return "Everyday removal, including cast shadows."
        case .flux: return "Detailed fills at 1024 px. Slower on this Mac."
        }
    }
}

struct ModelInfo: Decodable, Identifiable {
    let id: Engine
    let installed: Bool
    let bytes: Int64
    let partial: Int64
    let damaged: Bool
}

struct EngineEvent: Decodable {
    let event: String
    let models: [ModelInfo]?
    let message: String?
    let completed: Int64?
    let total: Int64?
    let file: String?
}

struct LiftError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

// One serial request per child. Only the inference process lives across operations.
@MainActor final class EngineProcess {
    private let resources: URL
    private let script: String
    private var child: Process?
    private var input: FileHandle?
    private var reply: ((Result<EngineEvent, Error>) -> Void)?

    init(resources: URL, script: String) {
        self.resources = resources
        self.script = script
    }

    func send(_ request: [String: Any], receive: @escaping (Result<EngineEvent, Error>) -> Void) {
        precondition(reply == nil)
        do {
            if child == nil { try start() }
            var data = try JSONSerialization.data(withJSONObject: request)
            data.append(10)
            reply = receive
            try input!.write(contentsOf: data)
        } catch {
            stop()
            receive(.failure(error))
        }
    }

    private func start() throws {
        let process = Process(), stdin = Pipe(), stdout = Pipe()
        let folder = resources.appendingPathComponent("Engine", isDirectory: true)
        process.executableURL = resources.appendingPathComponent("Python/bin/python3.12")
        process.currentDirectoryURL = folder
        process.arguments = ["-E", "-s", "-B", "-u", folder.appendingPathComponent(script).path]
        process.standardInput = stdin
        process.standardOutput = stdout
        process.standardError = FileHandle.standardError
        try process.run()
        child = process
        input = stdin.fileHandleForWriting
        let output = stdout.fileHandleForReading
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            var buffer = Data()
            while true {
                let data = output.availableData
                if data.isEmpty { break }
                buffer.append(data)
                while let end = buffer.firstIndex(of: 10) {
                    let line = buffer[..<end]
                    buffer.removeSubrange(...end)
                    let result = Result { try JSONDecoder().decode(EngineEvent.self, from: line) }
                    DispatchQueue.main.async { [weak self] in self?.read(result, from: process) }
                }
            }
            process.waitUntilExit()
            DispatchQueue.main.async { [weak self] in
                guard let self, self.child === process else { return }
                let pending = self.reply
                self.stop()
                pending?(.failure(LiftError("The local engine stopped. Try again or select a smaller size.")))
            }
        }
    }

    private func read(_ result: Result<EngineEvent, Error>, from process: Process) {
        guard child === process, let receive = reply else { return }
        do {
            let value = try result.get()
            switch value.event {
            case "stage", "progress": break
            case "done":
                reply = nil
                if script == "library.py" { stop() }
            case "error": throw LiftError(value.message ?? "Operation failed.")
            default: throw LiftError("Unexpected response from the local engine.")
            }
            receive(.success(value))
        } catch {
            stop()
            receive(.failure(error))
        }
    }

    func stop(afterExit: (@MainActor () -> Void)? = nil) {
        reply = nil
        try? input?.close()
        input = nil
        let process = child
        child = nil
        if let process, process.isRunning {
            process.terminate()
            if let afterExit {
                DispatchQueue.global().async {
                    process.waitUntilExit()
                    DispatchQueue.main.async { afterExit() }
                }
            }
        } else {
            afterExit?()
        }
    }
}
