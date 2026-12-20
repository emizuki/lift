import SwiftUI
import UniformTypeIdentifiers

private struct CanvasView: NSViewRepresentable {
    let canvas: MaskCanvas
    func makeNSView(context: Context) -> MaskCanvas { canvas }
    func updateNSView(_ view: MaskCanvas, context: Context) {}
}

extension View {
    @MainActor func operationError(_ editor: Editor, active: Bool) -> some View {
        alert("Lift couldn’t finish", isPresented: Binding(
            get: { active && editor.error != nil },
            set: { if !$0 { editor.error = nil } }
        )) { Button("OK") { editor.error = nil } } message: { Text(editor.error ?? "") }
    }
}

struct Workspace: View {
    @ObservedObject var editor: Editor
    @State private var targeted = false

    var body: some View {
        HStack(spacing: 0) {
            ZStack {
                Color(nsColor: MaskCanvas.mat)
                if editor.photo == nil {
                    welcome
                } else {
                    CanvasView(canvas: editor.canvas)
                    if editor.comparing {
                        Text("Original").font(.headline).foregroundStyle(.white)
                            .padding(.horizontal, 14).padding(.vertical, 6)
                            .background(.black.opacity(0.76), in: Capsule())
                            .frame(maxHeight: .infinity, alignment: .top).padding(18)
                            .allowsHitTesting(false)
                    }
                }
                if targeted {
                    RoundedRectangle(cornerRadius: 12).strokeBorder(Color.accentColor, lineWidth: 3).padding(8)
                }
            }
            .onDrop(of: [UTType.fileURL], isTargeted: $targeted) { providers in
                guard !editor.running, let provider = providers.first else { return false }
                provider.loadDataRepresentation(forTypeIdentifier: UTType.fileURL.identifier) { data, _ in
                    guard let data, let url = URL(dataRepresentation: data, relativeTo: nil) else { return }
                    DispatchQueue.main.async { editor.open(url) }
                }
                return true
            }
            if editor.photo != nil {
                Divider()
                Inspector(editor: editor).frame(width: 252)
            }
        }
        .frame(minWidth: 770, minHeight: 518)
        .navigationTitle(editor.photo?.source.lastPathComponent ?? "Lift")
        .toolbar {
            ToolbarItem(placement: .navigation) {
                Button(action: editor.choosePhoto) { Label("Open", systemImage: "folder") }
                    .disabled(editor.running).help("Open Image (⌘O)")
            }
            if editor.photo != nil {
                ToolbarItemGroup(placement: .automatic) {
                    Button(action: editor.undo) { Label("Undo", systemImage: "arrow.uturn.backward") }
                        .disabled(!editor.canUndo).help("Undo (⌘Z)")
                    Button(action: editor.redo) { Label("Redo", systemImage: "arrow.uturn.forward") }
                        .disabled(!editor.canRedo).help("Redo (⇧⌘Z)")
                }
                ToolbarItem {
                    Toggle(isOn: Binding(get: { editor.comparing }, set: { _ in editor.compare() })) {
                        Label("Show Original", systemImage: "rectangle.split.2x1")
                    }.disabled(!editor.hasEdits || editor.running).help("Toggle Original (\\)")
                }
            }
            if editor.photo != nil {
                ToolbarItem(placement: .primaryAction) {
                    Button(action: editor.save) { Label("Export", systemImage: "square.and.arrow.up").labelStyle(.titleAndIcon) }
                        .disabled(!editor.hasEdits || editor.running).help("Export Edited PNG (⌘S)")
                }
            }
        }
        .onChange(of: editor.dirty || editor.canvas.hasMask) { _, edited in
            editor.canvas.window?.isDocumentEdited = edited
        }
        .sheet(isPresented: $editor.managing) { ModelLibrary(editor: editor) }
        .operationError(editor, active: !editor.managing)
    }

    private var welcome: some View {
        VStack(spacing: 0) {
            Spacer()
            Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 104, height: 104)
                .accessibilityHidden(true)
            Text("Drop a photo here").font(.system(size: 24, weight: .semibold)).padding(.top, 16)
            Text("Brush over an object to remove it. Photos stay on your Mac.")
                .foregroundStyle(.white.opacity(0.72)).padding(.top, 7)
            Button(action: editor.choosePhoto) { Text("Open Image…").frame(minWidth: 120) }
                .buttonStyle(.borderedProminent).controlSize(.large).padding(.top, 24)
            Spacer()
            Button { editor.managing = true } label: {
                if let label = editor.transferLabel {
                    Label("\(label)  ·  Manage Models…", systemImage: "arrow.down.circle")
                } else if let model = editor.selected {
                    Label("\(model.name)  ·  Manage Models…", systemImage: "checkmark.circle")
                } else {
                    Label("Add a model to start removing objects…", systemImage: "arrow.down.circle")
                }
            }
            .buttonStyle(.link).foregroundStyle(.white.opacity(0.85)).padding(.bottom, 28)
        }
        .foregroundStyle(.white)
    }
}

private struct Inspector: View {
    @ObservedObject var editor: Editor
    private var canvas: MaskCanvas { editor.canvas }
    private var blocked: Bool { editor.running || editor.comparing }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 12) {
                Text("Selection").font(.headline)
                Picker("Tool", selection: $editor.subtract) {
                    Label("Add", systemImage: "plus").tag(false)
                    Label("Subtract", systemImage: "minus").tag(true)
                }.labelsHidden().pickerStyle(.segmented).help("Hold Option while painting to subtract")
                VStack(spacing: 4) {
                    HStack {
                        Text("Brush size")
                        Spacer()
                        Text("\(Int(editor.brush)) px").monospacedDigit().foregroundStyle(.secondary)
                    }
                    Slider(value: Binding(get: { editor.brush }, set: { editor.brush = $0.rounded() }),
                           in: 1...max(256, Double(canvas.image?.width ?? 0) / 6).rounded())
                        .accessibilityLabel("Brush size in pixels")
                }
                HStack {
                    Toggle("Show mask", isOn: $editor.showMask)
                    Spacer()
                    Button("Clear") { canvas.clearMask() }.disabled(!canvas.hasMask)
                }
            }.disabled(blocked)
            Divider()
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Model").font(.headline)
                    Spacer()
                    Button(editor.transferLabel ?? "Manage…") { editor.managing = true }
                        .buttonStyle(.link).monospacedDigit().help("Manage Models (⌘,)")
                        .disabled(editor.running && editor.transfer == nil)
                }
                if let model = editor.selected {
                    Picker("Model", selection: Binding(get: { model }, set: { editor.select($0) })) {
                        ForEach(editor.models.filter(\.installed)) { item in Text(item.id.name).tag(item.id) }
                    }.labelsHidden().frame(maxWidth: .infinity, alignment: .leading).disabled(editor.running)
                    Text(model.detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    Picker("Processing size", selection: $editor.size) {
                        ForEach([512, 768, 1024], id: \.self) { Text("\($0, format: .number.grouping(.never)) px").tag($0) }
                    }.disabled(editor.running).help("The result keeps the original photo dimensions.")
                } else {
                    Text("Download a model or import a folder of model files.").foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
            VStack(spacing: 10) {
                if let stage = editor.stage {
                    HStack { ProgressView().controlSize(.small); Text(stage).lineLimit(2) }
                    Button("Cancel", action: editor.cancelErase).controlSize(.large)
                } else if editor.selected == nil {
                    Button { editor.managing = true } label: {
                        Text(editor.transfer == nil ? "Add Model…" : "View Transfer…").frame(maxWidth: .infinity)
                    }
                        .buttonStyle(.borderedProminent).controlSize(.large)
                } else if editor.comparing {
                    Button("Back to Edit", action: editor.compare).controlSize(.large)
                } else {
                    Text(canvas.hasMask ? "Hold Option to subtract from the selection." : "Brush over the object to remove it.")
                        .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
                    Button(action: editor.erase) {
                        Label("Remove Object", systemImage: "wand.and.stars").frame(maxWidth: .infinity)
                    }.buttonStyle(.borderedProminent).controlSize(.large).disabled(!editor.canRun)
                        .help("Remove Object (⌘Return)")
                }
            }.frame(maxWidth: .infinity)
            Divider()
            HStack(spacing: 10) {
                Button { canvas.zoomOut() } label: { Image(systemName: "minus.magnifyingglass") }
                    .disabled(canvas.zoom == 1).help("Zoom out")
                Button(canvas.zoom == 1 ? "Fit" : "\(Double(canvas.zoom).formatted(.number.precision(.fractionLength(0...2))))×") {
                    canvas.fit()
                }.monospacedDigit().help("Zoom relative to Fit. Reset to Fit (⌘0)")
                Button { canvas.zoomIn() } label: { Image(systemName: "plus.magnifyingglass") }
                    .disabled(canvas.zoom == 32).help("Zoom in")
                Spacer()
                if let image = canvas.image {
                    Text("\(String(image.width)) × \(String(image.height))").foregroundStyle(.secondary).font(.caption)
                }
            }.buttonStyle(.borderless)
        }.padding(18)
    }
}
