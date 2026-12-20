import AppKit
import ImageIO
import UniformTypeIdentifiers

// History lives in a private scratch directory, not an array of decoded full-size images.
final class Photo {
    let source: URL
    let original: CGImage
    private(set) var current: CGImage
    private let directory: URL
    private var history: [URL]
    private var position = 0
    private var saved: URL
    var input: URL { history[position] }
    var mask: URL { directory.appendingPathComponent("mask.png") }
    var dirty: Bool { hasEdits && input != saved }
    var hasEdits: Bool { position > 0 }
    var canRedo: Bool { position + 1 < history.count }

    init(url: URL) throws {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let width = props[kCGImagePropertyPixelWidth] as? Int,
              let height = props[kCGImagePropertyPixelHeight] as? Int else {
            throw LiftError("This image can’t be read. Choose a JPEG, HEIC, PNG or TIFF file.")
        }
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                       kCGImageSourceCreateThumbnailWithTransform: true,
                                       kCGImageSourceThumbnailMaxPixelSize: max(width, height)]
        guard let upright = CGImageSourceCreateThumbnailAtIndex(src, 0, options as CFDictionary),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: upright.width, height: upright.height,
                                      bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
            throw LiftError("This photo could not be decoded at full resolution.")
        }
        context.draw(upright, in: CGRect(x: 0, y: 0, width: upright.width, height: upright.height))
        guard let image = context.makeImage() else { throw LiftError("Couldn’t prepare photo.") }
        source = url
        original = image
        current = image
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("Lift-\(UUID().uuidString)")
        saved = directory.appendingPathComponent("original.png")
        history = [saved]
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        try Self.write(image, to: saved)
    }

    deinit { try? FileManager.default.removeItem(at: directory) }

    private static func write(_ image: CGImage, to url: URL) throws {
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { throw LiftError("Couldn’t create the temporary PNG file.") }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw LiftError("Couldn’t write image. Check available disk space.") }
    }

    func prepare(mask selection: CGImage) throws -> URL {
        try Self.write(selection, to: mask)
        return directory.appendingPathComponent("\(UUID().uuidString).png")
    }

    private func decoded(_ url: URL) throws -> CGImage {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(src, 0, nil),
              image.width == original.width, image.height == original.height else {
            throw LiftError("The edited image is incomplete. The previous version is still open.")
        }
        return image
    }

    func apply(_ result: URL) throws {
        let image = try decoded(result)
        for url in history.dropFirst(position + 1) { try? FileManager.default.removeItem(at: url) }
        history.removeSubrange((position + 1)...)
        history.append(result)
        position += 1
        current = image
    }

    func move(_ delta: Int) throws {
        let index = position + delta
        guard history.indices.contains(index) else { return }
        current = try index == 0 ? original : decoded(history[index])
        position = index
    }

    func export(to url: URL) throws {
        // Different spellings and hard links can name the same file. Keep the
        // path check too, in case the original has been moved since opening.
        var target = stat(), original = stat()
        let sameFile = stat(url.path, &target) == 0 && stat(source.path, &original) == 0
            && target.st_dev == original.st_dev && target.st_ino == original.st_ino
        if sameFile || url.resolvingSymlinksInPath().standardizedFileURL == source.resolvingSymlinksInPath().standardizedFileURL {
            throw LiftError("Choose another name to keep the original photo intact.")
        }
        try Data(contentsOf: input, options: .mappedIfSafe).write(to: url, options: .atomic)
        saved = input
    }
}
