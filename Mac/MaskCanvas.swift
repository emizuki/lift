import AppKit

@MainActor
final class MaskCanvas: NSView {
    var image: CGImage? {
        didSet { if image !== oldValue { updateViewport() } }
    }
    var brushSize: CGFloat = 40 {
        didSet { if brushSize != oldValue { updateRing() } }
    }
    var isErasing = false {
        didSet { if isErasing != oldValue { updateRing() } }
    }
    var isEditable = true {
        didSet { if isEditable != oldValue { updateCursor() } }
    }
    var showsMask = true {
        didSet { if showsMask != oldValue { needsDisplay = true } }
    }
    var onChange: (() -> Void)?

    private var mask: StrokeMask?
    var hasMask: Bool { mask?.hasMask == true }
    var isDrawing: Bool { mask?.isDrawing == true }
    var canUndo: Bool { mask?.canUndo == true }
    var canRedo: Bool { mask?.canRedo == true }
    private(set) var zoom: CGFloat = 1
    private var pan = CGPoint.zero
    private var pointer: CGPoint?
    private var optionDown = false
    private let ring = CAShapeLayer()
    private let outline = CAShapeLayer()
    static let mat = NSColor(srgbRed: 0.105, green: 0.105, blue: 0.105, alpha: 1)
    private let coral = NSColor(srgbRed: 1, green: 0.27, blue: 0.24, alpha: 0.55)

    override var isOpaque: Bool { true }
    override var acceptsFirstResponder: Bool { true }

    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
        layer?.masksToBounds = true
        outline.fillColor = nil
        outline.strokeColor = NSColor.black.withAlphaComponent(0.75).cgColor
        outline.lineWidth = 3
        ring.fillColor = nil
        ring.strokeColor = NSColor.white.cgColor
        outline.addSublayer(ring)
        layer?.addSublayer(outline)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.inVisibleRect, .activeInKeyWindow,
            .mouseEnteredAndExited, .mouseMoved, .enabledDuringMouseDrag], owner: self))
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
        setAccessibilityLabel("Image and removal mask")
        setAccessibilityHelp("Drag to paint the mask. Hold Option to subtract. Pinch to zoom and scroll to pan.")
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("Use init(frame:)") }

    func maskImage() -> CGImage? { mask?.image() }

    func reset() {
        zoom = 1
        pan = .zero
        updateViewport()
        resetMask()
    }

    func resetMask() {
        mask = nil
        needsDisplay = true
        onChange?()
    }

    func clearMask() {
        guard hasMask, mask?.isDrawing == false else { return }
        mask?.clear()
        needsDisplay = true
        onChange?()
    }

    func undo() {
        guard canUndo else { return }
        mask?.undo()
        needsDisplay = true
        onChange?()
    }

    func redo() {
        guard canRedo else { return }
        mask?.redo()
        needsDisplay = true
        onChange?()
    }

    // AppKit and Quartz both use a y-up drawing space. Keep all stroke points
    // in that same space, scaled to original pixels, including during a zoom.
    private var imageRect: CGRect {
        guard let image, !bounds.isEmpty else { return .zero }
        let width = CGFloat(image.width), height = CGFloat(image.height)
        let scale = min(bounds.width / width, bounds.height / height) * zoom
        let size = CGSize(width: width * scale, height: height * scale)
        let limitX = max(0, (size.width - bounds.width) / 2)
        let limitY = max(0, (size.height - bounds.height) / 2)
        let x = bounds.midX - size.width / 2 + min(limitX, max(-limitX, pan.x))
        let y = bounds.midY - size.height / 2 + min(limitY, max(-limitY, pan.y))
        return CGRect(origin: CGPoint(x: x, y: y), size: size)
    }

    override func layout() {
        super.layout()
        updateViewport()
    }

    private func updateViewport() {
        let rect = imageRect
        if !rect.isEmpty { pan = CGPoint(x: rect.midX - bounds.midX, y: rect.midY - bounds.midY) }
        needsDisplay = true
        updateCursor()
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let context = NSGraphicsContext.current?.cgContext else { return }
        context.setFillColor(Self.mat.cgColor)
        context.fill(dirtyRect)
        guard let image else { return }
        let rect = imageRect
        guard dirtyRect.intersects(rect) else { return }
        context.interpolationQuality = zoom > 1 && rect.width > CGFloat(image.width) ? .none : .high
        context.draw(image, in: rect)
        if showsMask, let selection = maskImage() {
            context.saveGState()
            context.clip(to: rect, mask: selection)
            context.setFillColor(coral.cgColor)
            context.fill(rect)
            context.restoreGState()
        }
    }

    func zoomIn() { setZoom(zoom * 1.25) }
    func zoomOut() { setZoom(zoom / 1.25) }
    func fit() { setZoom(1) }

    private func setZoom(_ value: CGFloat, around anchor: CGPoint? = nil) {
        let next = max(1, min(32, value))
        guard next != zoom, image != nil, mask?.isDrawing != true else { return }
        let rect = imageRect
        let focus = anchor ?? CGPoint(x: bounds.midX, y: bounds.midY)
        let ratio = next / zoom
        pan.x = focus.x - bounds.midX + (rect.midX - focus.x) * ratio
        pan.y = focus.y - bounds.midY + (rect.midY - focus.y) * ratio
        zoom = next
        updateViewport()
        onChange?()
    }

    override func magnify(with event: NSEvent) {
        setZoom(zoom * (1 + event.magnification), around: convert(event.locationInWindow, from: nil))
    }

    override func scrollWheel(with event: NSEvent) {
        guard zoom > 1, mask?.isDrawing != true else { return }
        let unit: CGFloat = event.hasPreciseScrollingDeltas ? 1 : 20
        pan.x += event.scrollingDeltaX * unit
        pan.y -= event.scrollingDeltaY * unit
        updateViewport()
    }

    override func resetCursorRects() {
        let rect = imageRect.intersection(visibleRect)
        if isEditable, !rect.isEmpty { addCursorRect(rect, cursor: .crosshair) }
    }

    private func updateCursor() {
        window?.invalidateCursorRects(for: self)
        updateRing()
    }

    // Move a pair of contrasting strokes independently of the bitmap. Hovering
    // should not resample a full photograph or rebuild its selection overlay.
    private func updateRing() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        let rect = imageRect
        guard isEditable, let image, let pointer, rect.contains(pointer) else {
            outline.isHidden = true
            return
        }
        outline.isHidden = false
        outline.position = pointer
        let radius = max(0.5, brushSize * rect.width / CGFloat(image.width) / 2)
        if ring.path?.boundingBox.width != radius * 2 {
            let circle = CGPath(ellipseIn: CGRect(x: -radius, y: -radius, width: 2 * radius, height: 2 * radius), transform: nil)
            outline.path = circle
            ring.path = circle
        }
        let erasing = isErasing || optionDown
        if (ring.lineDashPattern != nil) != erasing { ring.lineDashPattern = erasing ? [4, 3] : nil }
    }

    private func track(_ event: NSEvent) {
        pointer = convert(event.locationInWindow, from: nil)
        optionDown = event.modifierFlags.contains(.option)
        updateRing()
    }

    override func mouseMoved(with event: NSEvent) { track(event) }
    override func mouseEntered(with event: NSEvent) { track(event) }
    override func mouseExited(with event: NSEvent) {
        pointer = nil
        updateRing()
    }
    override func flagsChanged(with event: NSEvent) {
        optionDown = event.modifierFlags.contains(.option)
        updateRing()
        super.flagsChanged(with: event)
    }

    override func mouseDown(with event: NSEvent) {
        track(event)
        guard isEditable, let image, let pointer, imageRect.contains(pointer) else { return }
        guard hasMask || !(isErasing || optionDown) else { return }
        window?.makeFirstResponder(self)
        if mask == nil { mask = StrokeMask(width: image.width, height: image.height) }
        paint()
    }

    override func mouseDragged(with event: NSEvent) {
        track(event)
        if mask?.isDrawing == true { paint() }
    }

    override func mouseUp(with event: NSEvent) {
        track(event)
        guard let mask, mask.isDrawing else { return }
        paint()
        mask.finish()
        onChange?()
    }

    private func paint() {
        guard isEditable, image != nil, let mask, let pointer else { return }
        let rect = imageRect
        guard !rect.isEmpty else { return }
        let scale = rect.width / CGFloat(mask.width)
        let diameter = max(1, brushSize)
        var point = CGPoint(x: (pointer.x - rect.minX) / scale, y: (pointer.y - rect.minY) / scale)
        if diameter == 1 { point = CGPoint(x: floor(point.x) + 0.5, y: floor(point.y) + 0.5) }
        // Never clamp an outside sample: let Quartz clip the segment itself.
        guard let dirty = mask.append(point, diameter: diameter, erase: isErasing || optionDown)?.integral else { return }
        let damage = CGRect(x: rect.minX + dirty.minX * scale, y: rect.minY + dirty.minY * scale,
                            width: dirty.width * scale, height: dirty.height * scale)
        let visible = damage.insetBy(dx: -2, dy: -2).intersection(bounds)
        if !visible.isEmpty { setNeedsDisplay(visible) }
    }
}

// One byte per source pixel, not one image per undo step. A stroke keeps only
// its sampled points and tools, so a change of Option mid-drag replays exactly.
private final class StrokeMask {
    private struct Sample {
        let point: CGPoint
        let diameter: CGFloat
        let erase: Bool
    }
    private enum Edit {
        case stroke([Sample])
        case clear
    }
    private let bitmap: CGContext
    private var history: [Edit] = []
    private var next = 0
    private var current: [Sample] = []
    private(set) var hasMask = false
    var width: Int { bitmap.width }
    var isDrawing: Bool { !current.isEmpty }
    var canUndo: Bool { !isDrawing && next > 0 }
    var canRedo: Bool { !isDrawing && next < history.count }

    init?(width: Int, height: Int) {
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0) else { return nil }
        bitmap = context
        bitmap.setShouldAntialias(false)
        bitmap.setLineCap(.round)
        eraseAll()
    }

    func image() -> CGImage? { hasMask ? bitmap.makeImage() : nil }

    func append(_ point: CGPoint, diameter: CGFloat, erase: Bool) -> CGRect? {
        let previous = current.last?.point
        guard point != previous else { return nil }
        let sample = Sample(point: point, diameter: diameter, erase: erase)
        current.append(sample)
        draw(sample, from: previous)
        let start = previous ?? point
        let segment = CGRect(x: min(start.x, point.x), y: min(start.y, point.y),
                             width: abs(point.x - start.x), height: abs(point.y - start.y))
        return segment.insetBy(dx: -diameter / 2, dy: -diameter / 2)
    }

    private func draw(_ sample: Sample, from start: CGPoint?) {
        let color: CGFloat = sample.erase ? 0 : 1
        if let start {
            bitmap.setStrokeColor(gray: color, alpha: 1)
            bitmap.setLineWidth(sample.diameter)
            bitmap.move(to: start)
            bitmap.addLine(to: sample.point)
            bitmap.strokePath()
        } else {
            let radius = sample.diameter / 2
            bitmap.setFillColor(gray: color, alpha: 1)
            bitmap.fillEllipse(in: CGRect(x: sample.point.x - radius, y: sample.point.y - radius,
                                          width: sample.diameter, height: sample.diameter))
        }
        if !sample.erase { hasMask = true }
    }

    private func eraseAll() {
        bitmap.setFillColor(gray: 0, alpha: 1)
        bitmap.fill(CGRect(x: 0, y: 0, width: bitmap.width, height: bitmap.height))
        hasMask = false
    }

    private func record(_ edit: Edit) {
        history.removeSubrange(next...)
        history.append(edit)
        next += 1
    }

    func clear() {
        eraseAll()
        record(.clear)
    }

    func finish() {
        // The last sample may have been clipped, so its tool alone cannot
        // tell us whether a mixed paint/erase stroke left any pixels behind.
        if current.contains(where: \.erase) { checkSelection() }
        record(.stroke(current))
        current = []
    }

    private func checkSelection() {
        hasMask = memchr(bitmap.data!, 255, bitmap.bytesPerRow * bitmap.height) != nil
    }

    private func replay(_ edit: Edit) {
        switch edit {
        case .clear:
            eraseAll()
        case .stroke(let samples):
            var previous: CGPoint?
            for sample in samples {
                draw(sample, from: previous)
                previous = sample.point
            }
        }
    }

    func undo() {
        next -= 1
        eraseAll()
        var first = next
        while first > 0, case .stroke = history[first - 1] { first -= 1 }
        for edit in history[first..<next] { replay(edit) }
        if hasMask { checkSelection() }
    }

    func redo() {
        replay(history[next])
        next += 1
        if hasMask { checkSelection() }
    }
}
