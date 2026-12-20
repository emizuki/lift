import SwiftUI

struct ModelLibrary: View {
    @ObservedObject var editor: Editor
    @State private var deletion: ModelInfo?
    @State private var token = ""
    @State private var showAuth = false

    private func bytes(_ count: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: count, countStyle: .file)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Models").font(.title2.weight(.semibold))
            Text("Download a model or import a folder of model files. Lift keeps its own copy.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            VStack(spacing: 0) {
                if editor.models.isEmpty {
                    if editor.libraryBusy { ProgressView().frame(height: 140) }
                    else { Button("Reload Models", action: editor.refresh) }
                }
                ForEach(editor.models) { model in
                    Divider()
                    row(model).padding(.vertical, 15)
                }
                Divider()
            }
            if !editor.installed(.flux) {
                DisclosureGroup("FLUX downloads require Hugging Face access", isExpanded: $showAuth) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Accept the [FLUX.1 Fill license](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), then enter a read token with access to this gated model. Leave it blank if you’ve signed in with `hf auth login`. Lift uses the token you enter only for this download.")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        SecureField("Hugging Face read token", text: $token).textFieldStyle(.roundedBorder)
                    }.padding(.top, 6)
                }
            }
            HStack {
                Button { NSWorkspace.shared.open(editor.root) } label: {
                    Label("Show in Finder", systemImage: "folder")
                }.disabled(!FileManager.default.fileExists(atPath: editor.root.path))
                Spacer()
                Button("Done") { editor.managing = false }.keyboardShortcut(.defaultAction)
                    .disabled(editor.libraryBusy && editor.transfer == nil)
            }
        }
        .padding(24).frame(width: 560)
        .interactiveDismissDisabled(editor.libraryBusy && editor.transfer == nil)
        .alert("Delete \(deletion?.id.name ?? "model")?", isPresented: Binding(
            get: { deletion != nil }, set: { if !$0 { deletion = nil } }
        ), presenting: deletion) { model in
            Button("Delete", role: .destructive) { editor.remove(model.id) }
            Button("Cancel", role: .cancel) {}
        } message: { model in
            Text("Remove \(model.id.name) from Lift’s library. Imported originals and photos won’t be deleted. You can download or import the model again.")
        }
        .operationError(editor, active: editor.managing)
    }

    private func row(_ model: ModelInfo) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Text(model.id.name).font(.headline)
                        Text(bytes(model.bytes)).foregroundStyle(.secondary).font(.callout).monospacedDigit()
                    }
                    Text(model.id.detail).font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
                if editor.transfer == model.id {
                    if !model.installed { Button("Cancel", action: editor.cancelTransfer) }
                } else {
                    HStack(spacing: 8) {
                        if model.installed {
                            if editor.selected == model.id {
                                Label {
                                    Text("In Use").foregroundStyle(.secondary)
                                } icon: {
                                    Image(systemName: "checkmark.circle.fill").foregroundStyle(Color.accentColor)
                                }
                            } else {
                                Button("Use") { editor.select(model.id) }
                            }
                        } else {
                            Button("Import…") { editor.chooseSource(model.id) }
                            Button(model.partial > 0 ? "Resume" : "Download") {
                                editor.install(model.id, token: model.id == .flux ? token : "")
                                if model.id == .flux { token = "" }
                            }
                        }
                        if model.installed || model.damaged || model.partial > 0 {
                            Button(role: .destructive) { deletion = model } label: { Image(systemName: "trash") }
                                .accessibilityLabel("Delete \(model.id.name)").help("Delete from Lift…")
                        }
                    }.disabled(editor.libraryBusy || editor.running)
                }
            }
            if editor.transfer == model.id {
                if let progress = editor.progress, let done = progress.completed, let total = progress.total, total > 0 {
                    ProgressView(value: Double(done), total: Double(total))
                    HStack {
                        Text(progress.file ?? "").lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Text("\(bytes(done)) of \(bytes(total))").monospacedDigit()
                    }.font(.caption).foregroundStyle(.secondary)
                } else {
                    ProgressView().progressViewStyle(.linear)
                }
            } else if model.damaged {
                Label("Incomplete installation. Import or download again.", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange).font(.callout)
            } else if !model.installed, model.partial > 0 {
                Text("\(bytes(model.partial)) downloaded").font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}
