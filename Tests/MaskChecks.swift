import AppKit

@main
@MainActor
struct MaskChecks {
    static func main() {
        let source = CGContext(data: nil, width: 100, height: 50, bitsPerComponent: 8,
                               bytesPerRow: 0, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)!
        let canvas = MaskCanvas(frame: NSRect(x: 0, y: 0, width: 200, height: 200))
        var changes = 0
        canvas.onChange = { changes += 1 }
        canvas.image = source.makeImage()
        canvas.brushSize = 6
        canvas.isEditable = true
        canvas.showsMask = true
        canvas.isErasing = false
        precondition(changes == 0)

        // Window coordinates are y-up. The fitted image spans y = 50...150.
        func event(_ type: NSEvent.EventType, _ x: CGFloat, _ y: CGFloat,
                   _ flags: NSEvent.ModifierFlags = []) -> NSEvent {
            NSEvent.mouseEvent(with: type, location: NSPoint(x: x, y: y), modifierFlags: flags,
                               timestamp: 0, windowNumber: 0, context: nil, eventNumber: 0,
                               clickCount: 1, pressure: 1)!
        }
        func click(_ x: CGFloat, _ y: CGFloat, _ flags: NSEvent.ModifierFlags = []) {
            canvas.mouseDown(with: event(.leftMouseDown, x, y, flags))
            canvas.mouseUp(with: event(.leftMouseUp, x, y, flags))
        }
        // Read pixels in file row order, with (0, 0) at the top left.
        func pixel(_ x: Int, _ y: Int) -> UInt8 {
            let mask = canvas.maskImage()!
            precondition(mask.width == 100 && mask.height == 50)
            source.draw(mask, in: CGRect(x: 0, y: 0, width: 100, height: 50))
            return source.data!.load(fromByteOffset: y * source.bytesPerRow + x, as: UInt8.self)
        }

        click(60, 151)
        precondition(!canvas.hasMask && !canvas.canUndo && changes == 0)
        click(40, 130)
        precondition(canvas.hasMask && changes == 1)
        precondition(pixel(20, 10) == 255 && pixel(20, 40) == 0 && pixel(24, 10) == 0)
        // The displayed selection must line up with the exported mask.
        let preview = CGContext(data: nil, width: 200, height: 200, bitsPerComponent: 8,
                                bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        func red(_ x: Int, _ y: Int) -> UInt8 {
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = NSGraphicsContext(cgContext: preview, flipped: false)
            canvas.draw(canvas.bounds)
            NSGraphicsContext.restoreGraphicsState()
            return preview.data!.load(fromByteOffset: y * preview.bytesPerRow + 4 * x, as: UInt8.self)
        }
        precondition(red(40, 70) > 100 && red(40, 130) == 0)
        canvas.showsMask = false
        precondition(red(40, 70) == 0 && canvas.hasMask)
        canvas.showsMask = true
        click(40, 130, .option)
        precondition(!canvas.hasMask && changes == 2)
        canvas.undo()
        precondition(canvas.canRedo && pixel(20, 10) == 255)
        canvas.redo()
        precondition(!canvas.hasMask && !canvas.canRedo)
        canvas.undo()

        // Crossing the image boundary must paint through to the edge without
        // clamping off-image movement into an unwanted stripe along that edge.
        canvas.mouseDown(with: event(.leftMouseDown, 1, 80))
        canvas.mouseDragged(with: event(.leftMouseDragged, 225, 80))
        canvas.mouseDragged(with: event(.leftMouseDragged, 225, 120))
        canvas.mouseUp(with: event(.leftMouseUp, 180, 120))
        precondition(changes == 6 && !canvas.canRedo)
        precondition(pixel(0, 35) == 255 && pixel(50, 35) == 255 && pixel(99, 35) == 255)
        precondition(pixel(99, 25) == 0 && pixel(99, 15) == 255)
        canvas.isErasing = true
        click(100, 80)
        precondition(pixel(50, 35) == 0 && pixel(60, 35) == 255)
        canvas.clearMask()
        precondition(!canvas.hasMask && canvas.canUndo)
        canvas.undo()
        precondition(pixel(50, 35) == 0 && pixel(60, 35) == 255 && pixel(20, 10) == 255)
        canvas.redo()
        precondition(!canvas.hasMask)

        canvas.isErasing = false
        canvas.zoomIn()
        let z = canvas.zoom
        precondition(z > 1 && changes == 11)
        click(100 - 20 * z, 100 + 20 * z)
        canvas.image = nil
        canvas.image = source.makeImage()
        canvas.isEditable = false
        canvas.showsMask = false
        click(100, 100)
        precondition(canvas.zoom == z && changes == 12)
        precondition(pixel(40, 15) == 255 && pixel(44, 15) == 0 && pixel(50, 25) == 0)
        canvas.resetMask()
        precondition(!canvas.hasMask && !canvas.canUndo && !canvas.canRedo && canvas.zoom == z)
        canvas.isEditable = true
        canvas.showsMask = true
        canvas.fit()
        canvas.brushSize = 1
        click(0, 50)
        precondition(pixel(0, 49) == 255 && pixel(1, 49) == 0)
        canvas.zoomIn()
        canvas.reset()
        precondition(!canvas.hasMask && !canvas.canUndo && !canvas.canRedo && canvas.zoom == 1)
        precondition(changes == 17)

        // Releasing Option outside the photo after erasing the last selected
        // pixel must not manufacture a nonempty selection on mouse-up.
        click(50, 100)
        canvas.mouseDown(with: event(.leftMouseDown, 50, 100, .option))
        canvas.mouseDragged(with: event(.leftMouseDragged, 50, 180, .option))
        canvas.mouseUp(with: event(.leftMouseUp, 60, 180))
        precondition(!canvas.hasMask)
        canvas.undo()
        precondition(pixel(25, 24) == 255)
        canvas.redo()
        precondition(!canvas.hasMask)

        // Positive wheel deltas scroll toward the top-left of the document.
        // In an unflipped view the photo therefore moves right and down.
        for _ in 0..<8 { canvas.zoomIn() }
        let scroll = NSEvent(cgEvent: CGEvent(scrollWheelEvent2Source: nil, units: .pixel,
                                               wheelCount: 2, wheel1: 20, wheel2: 20, wheel3: 0)!)!
        canvas.scrollWheel(with: scroll)
        canvas.resetMask()
        canvas.brushSize = 2
        click(120, 80)
        precondition(pixel(50, 25) == 255)
        let magnified = canvas.zoom
        canvas.zoomOut()
        precondition(canvas.zoom < magnified && pixel(50, 25) == 255)
        canvas.fit()
        canvas.resetMask()
        click(100, 100)
        precondition(canvas.zoom == 1 && pixel(50, 25) == 255)
        print("Mask canvas checks passed")
    }
}
