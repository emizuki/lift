import SwiftUI

@MainActor func makeWindow(_ editor: Editor) -> NSWindow {
    let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1100, height: 700),
                          styleMask: [.titled, .closable, .resizable, .miniaturizable],
                          backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    window.title = "Lift"
    window.toolbarStyle = .unified
    window.contentView = NSHostingView(rootView: Workspace(editor: editor))
    window.contentMinSize = NSSize(width: 770, height: 518)
    window.center()
    return window
}

#if !APP_CHECKS
@main @MainActor final class Lift: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuItemValidation {
    private let editor = Editor()
    private lazy var window = makeWindow(editor)
    private var closing = false

    static func main() {
        signal(SIGPIPE, SIG_IGN)
        let app = NSApplication.shared
        let delegate = Lift()
        app.setActivationPolicy(.regular)
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.mainMenu = menuBar()
        window.delegate = self
        window.setFrameAutosaveName("LiftEditor")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        editor.refresh()
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        if let url = urls.first { editor.open(url) }
        window.makeKeyAndOrderFront(nil)
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        closing = editor.confirmDiscard(closing: true)
        return closing
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        closing || editor.confirmDiscard(closing: true) ? .terminateNow : .terminateCancel
    }
    func applicationWillTerminate(_ notification: Notification) { editor.shutdown() }

    private enum Action: Int {
        case open, save, models, undo, redo, erase, clear, smaller, larger, compare, fit, zoomIn, zoomOut
    }

    private func menuBar() -> NSMenu {
        let main = NSMenu()
        func menu(_ title: String) -> NSMenu {
            let submenu = NSMenu(title: title)
            let parent = NSMenuItem()
            main.addItem(parent)
            parent.submenu = submenu
            return submenu
        }
        func command(_ menu: NSMenu, _ action: Action, _ title: String, _ key: String,
                     _ modifiers: NSEvent.ModifierFlags = .command) {
            let item = menu.addItem(withTitle: title, action: #selector(performCommand(_:)), keyEquivalent: key)
            item.keyEquivalentModifierMask = modifiers
            item.tag = action.rawValue
            item.target = self
        }
        let app = menu("Lift")
        app.addItem(withTitle: "About Lift", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        command(app, .models, "Manage Models…", ",")
        app.addItem(.separator())
        app.addItem(withTitle: "Hide Lift", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        app.addItem(withTitle: "Quit Lift", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let file = menu("File")
        command(file, .open, "Open Image…", "o")
        command(file, .save, "Export PNG…", "s")
        file.addItem(.separator())
        file.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        let edit = menu("Edit")
        command(edit, .undo, "Undo", "z")
        command(edit, .redo, "Redo", "z", [.command, .shift])
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        edit.addItem(.separator())
        command(edit, .smaller, "Smaller Brush", "[", [])
        command(edit, .larger, "Larger Brush", "]", [])
        command(edit, .clear, "Clear Mask", "d")
        command(edit, .erase, "Remove Object", "\r")
        let view = menu("View")
        command(view, .compare, "Show Original", "\\", [])
        command(view, .fit, "Zoom to Fit", "0")
        command(view, .zoomIn, "Zoom In", "=")
        command(view, .zoomOut, "Zoom Out", "-")
        view.addItem(withTitle: "Enter Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f").keyEquivalentModifierMask = [.command, .control]
        let windows = menu("Window")
        windows.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windows.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        NSApp.windowsMenu = windows
        return main
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        guard let action = Action(rawValue: item.tag), !editor.managing else { return false }
        if editor.running { return action == .models && editor.transfer != nil }
        switch action {
        case .models, .open: return true
        case .save: return editor.hasEdits
        case .undo: return editor.canUndo
        case .redo: return editor.canRedo
        case .erase: return editor.canRun
        case .compare:
            item.state = editor.comparing ? .on : .off
            return editor.hasEdits
        case .clear: return editor.canvas.hasMask && !editor.comparing
        case .zoomOut, .fit: return editor.photo != nil && editor.canvas.zoom > 1
        case .zoomIn: return editor.photo != nil && editor.canvas.zoom < 32
        default: return editor.photo != nil
        }
    }

    @objc private func performCommand(_ sender: NSMenuItem) {
        guard let action = Action(rawValue: sender.tag) else { return }
        switch action {
        case .open: editor.choosePhoto()
        case .save: editor.save()
        case .models: editor.managing = true
        case .undo: editor.undo()
        case .redo: editor.redo()
        case .erase: editor.erase()
        case .clear: editor.canvas.clearMask()
        case .smaller: editor.brush = max(1, editor.brush - 5)
        case .larger: editor.brush = min(max(256, Double(editor.canvas.image?.width ?? 0) / 6), editor.brush + 5)
        case .compare: editor.compare()
        case .fit: editor.canvas.fit()
        case .zoomIn: editor.canvas.zoomIn()
        case .zoomOut: editor.canvas.zoomOut()
        }
    }
}
#endif
