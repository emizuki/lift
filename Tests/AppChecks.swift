import AppKit
import SwiftUI

// Exercise the bundled interpreter through the same native view and IPC as the editor.
@main @MainActor
struct AppChecks {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count == 2 || (args.count == 3 && args[2] == "--gpu") else {
            throw Failure("Usage: app-checks /path/to/Lift.app [--gpu]")
        }
        let gpu = args.count == 3
        signal(SIGPIPE, SIG_IGN)
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let bundle = URL(fileURLWithPath: args[1])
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
            while !ready() && editor.error == nil && Date() < end {
                RunLoop.current.run(until: Date().addingTimeInterval(0.03))
            }
            guard ready(), editor.error == nil else { throw Failure("\(label): \(editor.error ?? "timeout")") }
        }
        func capture(_ name: String) throws {
            guard gpu, let dir = ProcessInfo.processInfo.environment["LIFT_SHOTS"] else { return }
            RunLoop.current.run(until: Date().addingTimeInterval(0.45))
            // Render our own view without recording the desktop or requiring an unlocked screen.
            guard let view = (window.attachedSheet ?? window).contentView,
                  let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else {
                throw Failure("Could not capture \(name)")
            }
            view.cacheDisplay(in: view.bounds, to: bitmap)
            guard let png = bitmap.representation(using: .png, properties: [:]) else {
                throw Failure("Could not encode \(name)")
            }
            try png.write(to: URL(fileURLWithPath: dir).appendingPathComponent("\(name).png"))
        }
        editor.refresh()
        try waitFor("model list") { !editor.libraryBusy }
        precondition(editor.models.count == 3 && editor.selected == nil)
        precondition(Set(editor.models.map(\.id)) == Set(Engine.allCases) && !editor.models.contains(where: \.installed))
        let source = project.appendingPathComponent("weights")
        let original = source.appendingPathComponent("big-lama.pt")
        let sourceBytes: Int?
        let image: URL
        if gpu {
            try capture("empty")
            editor.managing = true
            try capture("library")
            sourceBytes = try original.resourceValues(forKeys: [.fileSizeKey]).fileSize
            editor.install(.lama, source: source)
            try waitFor("import") { !editor.libraryBusy }
            precondition(editor.selected == .lama && editor.installed(.lama))
            try capture("installed")
            editor.managing = false
            image = project.appendingPathComponent("samples/shot/000075.png")
        } else {
            sourceBytes = nil
            image = root.appendingPathComponent("Photo.png")
            try png(gray: 0.25).write(to: image)
            editor.select(.lama)
            precondition(editor.selected == nil)
        }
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
        draw(.leftMouseDown, -40, 0); draw(.leftMouseDragged, 20, 0)
        precondition(!editor.canRun)
        draw(.leftMouseUp, 20, 0)
        precondition(canvas.hasMask && editor.canRun == gpu)
        editor.undo(); precondition(!canvas.hasMask)
        editor.redo(); precondition(canvas.hasMask)
        if !gpu {
            try checkExports(editor, root: root)
            // A shortcut during a stroke must not undo the underlying photo.
            draw(.leftMouseDown, 0, 0)
            editor.undo(); precondition(editor.hasEdits && canvas.hasMask)
            draw(.leftMouseUp, 0, 0)
            editor.undo(); precondition(editor.hasEdits && !canvas.hasMask)
            print("PASS: bundled model list → local PNG → brush → undo/redo → original protection → export")
            return
        }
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
        editor.undo(); precondition(!editor.hasEdits && !editor.dirty)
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

    private static func png(gray: CGFloat) -> Data {
        let context = CGContext(data: nil, width: 160, height: 100, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(red: gray, green: gray, blue: gray, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 160, height: 100))
        return NSBitmapImageRep(cgImage: context.makeImage()!).representation(using: .png, properties: [:])!
    }

    private static func checkExports(_ editor: Editor, root: URL) throws {
        let fm = FileManager.default
        let photo = editor.photo!
        let original = try Data(contentsOf: photo.source)
        let edit = try photo.prepare(mask: editor.canvas.maskImage()!)
        let edited = png(gray: 0.75)
        try edited.write(to: edit)
        try photo.apply(edit)
        editor.canvas.resetMask()

        let link = root.appendingPathComponent("link.png")
        let hardLink = root.appendingPathComponent("hard-link.png")
        try fm.createSymbolicLink(at: link, withDestinationURL: photo.source)
        try fm.linkItem(at: photo.source, to: hardLink)
        let alternateCase = root.appendingPathComponent("photo.png")
        for url in [photo.source, link, hardLink, alternateCase] where fm.fileExists(atPath: url.path) {
            do {
                try editor.export(to: url)
                throw Failure("Export replaced the original via \(url.lastPathComponent)")
            } catch is LiftError {}
            precondition(editor.dirty)
        }

        let copy = root.appendingPathComponent("copy.png")
        try editor.export(to: copy)
        let exported = try Data(contentsOf: copy)
        let preserved = try Data(contentsOf: photo.source)
        precondition(exported == edited && preserved == original && !editor.dirty)
        editor.undo(); precondition(!editor.hasEdits && !editor.dirty && editor.canRedo)
        editor.redo(); precondition(editor.hasEdits && !editor.dirty)
    }

    struct Failure: Error { let message: String; init(_ message: String) { self.message = message } }
}
