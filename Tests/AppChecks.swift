import AppKit
import SwiftUI

// Exercise the bundled interpreter through the same native view and IPC as the editor.
@main @MainActor
struct AppChecks {
    static func main() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let bundle = URL(fileURLWithPath: CommandLine.arguments[1])
        let project = URL(fileURLWithPath: fm.currentDirectoryPath)
        let defaults = UserDefaults(suiteName: root.lastPathComponent)!
        defer {
            defaults.removePersistentDomain(forName: root.lastPathComponent)
            try? fm.removeItem(at: root)
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.finishLaunching()
        app.applicationIconImage = NSImage(contentsOf: bundle.appendingPathComponent("Contents/Resources/Lift.icns"))
        let editor = Editor(resources: bundle.appendingPathComponent("Contents/Resources"),
                            root: root.appendingPathComponent("Models"), defaults: defaults)
        defer { editor.shutdown() }
        let window = makeWindow(editor)
        window.makeKeyAndOrderFront(nil)
        app.activate(ignoringOtherApps: true)
        func waitFor(_ label: String, _ ready: () -> Bool) throws {
            let end = Date().addingTimeInterval(90)
            while !ready() && Date() < end {
                RunLoop.current.run(until: Date().addingTimeInterval(0.03))
            }
            guard ready(), editor.error == nil else { throw Failure("\(label): \(editor.error ?? "timeout")") }
        }
        func capture(_ name: String) throws {
            guard let dir = ProcessInfo.processInfo.environment["LIFT_SHOTS"] else { return }
            RunLoop.current.run(until: Date().addingTimeInterval(0.45))
            let target = window.attachedSheet ?? window
            let shot = Process()
            shot.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
            shot.arguments = ["-x", "-o", "-l", String(target.windowNumber), "\(dir)/\(name).png"]
            try shot.run(); shot.waitUntilExit()
            precondition(shot.terminationStatus == 0)
        }
        editor.refresh()
        try waitFor("model list") { !editor.libraryBusy }
        precondition(editor.models.count == 3 && editor.selected == nil)
        try capture("empty")
        editor.managing = true
        try capture("library")
        let source = project.appendingPathComponent("weights")
        let original = source.appendingPathComponent("big-lama.pt")
        let sourceBytes = try original.resourceValues(forKeys: [.fileSizeKey]).fileSize
        editor.install(.lama, source: source)
        try waitFor("import") { !editor.libraryBusy }
        precondition(editor.selected == .lama && editor.installed(.lama))
        try capture("installed")
        editor.managing = false
        let image = project.appendingPathComponent("samples/shot/000075.png")
        editor.open(image)
        try waitFor("open") { editor.canvas.image != nil && editor.canvas.window != nil }
        RunLoop.current.run(until: Date().addingTimeInterval(0.2))
        let canvas = editor.canvas
        let bounds = canvas.bounds
        func draw(_ kind: NSEvent.EventType, _ dx: CGFloat, _ dy: CGFloat) {
            let p = canvas.convert(CGPoint(x: bounds.midX + dx, y: bounds.midY + dy), to: nil)
            let event = NSEvent.mouseEvent(with: kind, location: p, modifierFlags: [], timestamp: 0,
                windowNumber: window.windowNumber, context: nil, eventNumber: 1, clickCount: 1, pressure: 1)!
            switch kind {
            case .leftMouseDown: canvas.mouseDown(with: event)
            case .leftMouseDragged: canvas.mouseDragged(with: event)
            default: canvas.mouseUp(with: event)
            }
        }
        draw(.leftMouseDown, -40, 0); draw(.leftMouseDragged, 20, 0); draw(.leftMouseUp, 20, 0)
        precondition(canvas.hasMask && editor.canRun)
        editor.undo(); precondition(!canvas.hasMask)
        editor.redo(); precondition(canvas.hasMask)
        try capture("selection")
        let sourceData = try Data(contentsOf: editor.photo!.input)
        editor.install(.sdxl, source: source)
        precondition(editor.transfer == .sdxl && editor.canRun)
        editor.erase()
        precondition(editor.running)
        try waitFor("inference and background import") { !editor.running && !editor.libraryBusy }
        precondition(editor.installed(.sdxl) && editor.selected == .lama)
        precondition(!canvas.hasMask && editor.hasEdits && editor.dirty)
        let output = root.appendingPathComponent("result.png")
        try editor.export(to: output)
        let result = try Data(contentsOf: output)
        let resultImage = NSBitmapImageRep(data: result)!, sourceImage = NSBitmapImageRep(data: sourceData)!
        precondition(resultImage.pixelsWide == 1280 && resultImage.pixelsHigh == 768)
        let changes = (0..<768).flatMap { y in stride(from: 0, to: 1280, by: 16).map { x in
            resultImage.colorAt(x: x, y: y) != sourceImage.colorAt(x: x, y: y)
        }}
        precondition(changes.contains(true) && changes.contains(false))
        editor.undo(); precondition(!editor.hasEdits)
        editor.redo(); precondition(editor.hasEdits && !editor.dirty)
        editor.compare(); precondition(editor.comparing && !canvas.isEditable)
        editor.compare(); precondition(!editor.comparing && canvas.isEditable)
        try capture("result")
        editor.select(.sdxl)
        precondition(editor.selected == .sdxl)
        editor.remove(.sdxl)
        precondition(editor.transfer == nil && !editor.canRun)
        try waitFor("fallback") { !editor.libraryBusy }
        precondition(editor.selected == .lama && !editor.installed(.sdxl))
        editor.remove(.lama)
        try waitFor("delete") { !editor.libraryBusy }
        let remaining = try original.resourceValues(forKeys: [.fileSizeKey]).fileSize
        precondition(!editor.installed(.lama) && editor.selected == nil && sourceBytes == remaining)
        precondition(!fm.fileExists(atPath: root.appendingPathComponent("Models/lama").path))
        print("PASS: empty library → import → brush → undo/redo → Metal inference → PNG → compare → isolated delete")
    }
    struct Failure: Error { let message: String; init(_ message: String) { self.message = message } }
}
