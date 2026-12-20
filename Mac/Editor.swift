import AppKit
import Combine
import UniformTypeIdentifiers

@MainActor final class Editor: ObservableObject {
    let canvas = MaskCanvas(frame: .zero)
    let root: URL
    private let defaults: UserDefaults
    private let library: EngineProcess
    private let worker: EngineProcess
    @Published private(set) var models: [ModelInfo] = []
    @Published private(set) var selected: Engine?
    @Published private(set) var libraryBusy = false
    @Published private(set) var transfer: Engine?
    @Published private(set) var progress: EngineEvent?
    @Published private(set) var stage: String?
    @Published private(set) var photo: Photo?
    @Published private(set) var comparing = false
    @Published var error: String?
    @Published var managing = false
    @Published var size = 512
    @Published var brush: Double = 48 { didSet { canvas.brushSize = brush } }
    @Published var subtract = false { didSet { canvas.isErasing = subtract } }
    @Published var showMask = true { didSet { canvas.showsMask = showMask && !comparing } }
    var running: Bool { stage != nil }
    var hasEdits: Bool { photo?.hasEdits == true }
    var dirty: Bool { photo?.dirty == true }
    private var canEdit: Bool { !running && !comparing && !canvas.isDrawing }
    var canRun: Bool {
        canEdit && photo != nil && selected != nil && (!libraryBusy || transfer != nil) && canvas.hasMask
    }
    var transferLabel: String? {
        guard let transfer else { return nil }
        guard let done = progress?.completed, let total = progress?.total, total > 0 else { return transfer.name + "…" }
        return "\(transfer.name) · \(done * 100 / total)%"
    }
    var canUndo: Bool { canEdit && (canvas.canUndo || hasEdits) }
    var canRedo: Bool { canEdit && (canvas.canRedo || (!canvas.canUndo && photo?.canRedo == true)) }

    init(resources: URL = Bundle.main.resourceURL!,
         root: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
             .appendingPathComponent("Lift/Models"), defaults: UserDefaults = .standard) {
        self.root = root
        self.defaults = defaults
        library = EngineProcess(resources: resources, script: "library.py")
        worker = EngineProcess(resources: resources, script: "worker.py")
        canvas.brushSize = brush
        canvas.onChange = { [weak self] in self?.objectWillChange.send() }
    }

    func installed(_ id: Engine) -> Bool { models.contains { $0.id == id && $0.installed } }

    func select(_ id: Engine?) {
        guard !running, id != selected else { return }
        if let id, !installed(id) { return }
        worker.stop()
        selected = id
        defaults.set(id?.rawValue, forKey: "model")
        size = id == .flux ? 1024 : 512
    }

    func refresh() { manage("list") }

    func install(_ id: Engine, source: URL? = nil, token: String = "") {
        guard !installed(id) else { return }
        manage(source == nil ? "download" : "import", id: id, source: source, token: token)
    }

    func chooseSource(_ id: Engine) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        switch id {
        case .lama: panel.message = "Choose the folder containing big-lama.pt."
        case .sdxl: panel.message = "Choose the OSOR-SDXL weights folder containing phase2.safetensors, unet.json and the other model files."
        case .flux: panel.message = "Choose the folder containing flux_phase2.pth and the flux subfolder."
        }
        panel.prompt = "Import Model"
        panel.directoryURL = defaults.url(forKey: "importDirectory")
        if panel.runModal() == .OK, let url = panel.url {
            defaults.set(url, forKey: "importDirectory")
            install(id, source: url)
        }
    }

    func remove(_ id: Engine) {
        guard !running, !libraryBusy else { return }
        if selected == id { worker.stop() }
        manage("delete", id: id)
    }

    private func manage(_ action: String, id: Engine? = nil, source: URL? = nil, token: String = "") {
        guard !libraryBusy, !running || action == "list" else { return }
        var request: [String: Any] = ["action": action, "root": root.path]
        if let id { request["model"] = id.rawValue }
        if let source { request["source"] = source.path }
        if !token.isEmpty { request["token"] = token }
        libraryBusy = true
        transfer = action == "import" || action == "download" ? id : nil
        progress = nil
        library.send(request) { [weak self] result in
            guard let self else { return }
            do {
                let event = try result.get()
                if event.event == "progress" { self.progress = event; return }
                guard let items = event.models else { throw LiftError("Couldn’t read the model library.") }
                self.models = items
                let completed = self.transfer
                self.endTransfer()
                // Finishing a background transfer must not switch the active brush's engine.
                if !self.managing, let current = self.selected, self.installed(current) { return }
                let saved = self.defaults.string(forKey: "model").flatMap(Engine.init(rawValue:))
                let preferred = completed ?? saved
                let fallback = [Engine.sdxl, .lama, .flux].first(where: self.installed)
                self.select(preferred.flatMap { self.installed($0) ? $0 : nil } ?? fallback)
            } catch {
                self.endTransfer()
                self.error = error.localizedDescription
                if action != "list" { self.refresh() }
            }
        }
    }

    private func endTransfer() {
        libraryBusy = false
        transfer = nil
        progress = nil
    }

    func cancelTransfer() {
        guard transfer != nil else { return }
        transfer = nil
        library.stop { [weak self] in
            self?.endTransfer()
            self?.refresh()
        }
    }

    func confirmDiscard(closing: Bool = false) -> Bool {
        let stopping = closing && transfer != nil
        let unsaved = dirty || canvas.hasMask || running
        guard unsaved || stopping else { return true }
        let alert = NSAlert()
        alert.messageText = stopping ? "Quit and stop the model transfer?" : "Discard unsaved changes?"
        var details: [String] = []
        if stopping { details.append("Downloads can resume later. An unfinished import will need to restart.") }
        if unsaved { details.append("Unsaved edits and brush marks will be lost. Your original photo won’t change.") }
        alert.informativeText = details.joined(separator: "\n")
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: stopping ? "Quit" : "Discard").hasDestructiveAction = true
        return alert.runModal() == .alertSecondButtonReturn
    }

    func choosePhoto() {
        guard !running, !managing else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        if panel.runModal() == .OK, let url = panel.url { open(url) }
    }

    func open(_ url: URL) {
        guard !running, !managing, confirmDiscard() else { return }
        do {
            let next = try Photo(url: url)
            photo = next
            brush = min(240, max(8, Double(max(next.current.width, next.current.height)) / 22)).rounded()
            subtract = false
            showMask = true
            displayCurrent()
            canvas.fit()
        } catch { self.error = error.localizedDescription }
    }

    private func displayCurrent() {
        comparing = false
        canvas.image = photo?.current
        canvas.showsMask = showMask
        canvas.isEditable = true
        canvas.resetMask()
        objectWillChange.send()
    }

    func erase() {
        guard canRun, let photo, let selected, let mask = canvas.maskImage() else { return }
        do {
            let output = try photo.prepare(mask: mask)
            canvas.isEditable = false
            stage = "Preparing \(selected.name)…"
            worker.send(["action": "erase", "root": root.path, "model": selected.rawValue,
                         "size": size, "image": photo.input.path, "mask": photo.mask.path,
                         "output": output.path]) { [weak self] result in
                guard let self else { return }
                do {
                    let event = try result.get()
                    if event.event == "stage" { self.stage = event.message ?? "Removing…"; return }
                    try photo.apply(output)
                    self.stage = nil
                    self.subtract = false
                    self.showMask = true
                    self.displayCurrent()
                } catch {
                    self.stage = nil
                    self.canvas.isEditable = true
                    self.error = error.localizedDescription
                }
            }
        } catch { self.error = error.localizedDescription }
    }

    func cancelErase() {
        worker.stop()
        stage = nil
        canvas.isEditable = true
    }

    func compare() {
        guard hasEdits, !running else { return }
        comparing.toggle()
        canvas.showsMask = showMask && !comparing
        canvas.isEditable = !comparing
        canvas.image = comparing ? photo?.original : photo?.current
    }

    func undo() {
        guard canUndo else { return }
        if canvas.canUndo { canvas.undo() } else { move(-1) }
    }

    func redo() {
        guard canRedo else { return }
        if canvas.canRedo { canvas.redo() } else { move(1) }
    }

    private func move(_ delta: Int) {
        do { try photo?.move(delta); displayCurrent() }
        catch { self.error = error.localizedDescription }
    }

    func export(to url: URL) throws {
        try photo?.export(to: url)
        objectWillChange.send()
    }

    func save() {
        guard let photo, hasEdits, !running, !managing else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = photo.source.deletingPathExtension().lastPathComponent + " – Lift.png"
        panel.prompt = "Export"
        if panel.runModal() == .OK, let url = panel.url {
            do { try export(to: url) } catch { self.error = error.localizedDescription }
        }
    }

    func shutdown() {
        library.stop()
        worker.stop()
        photo = nil
    }
}
