import AppKit

// Draw each icon representation at its actual scale, without a font or system symbol dependency.
let folder = URL(fileURLWithPath: CommandLine.arguments[1])
func color(_ hex: Int) -> NSColor {
    NSColor(srgbRed: CGFloat((hex >> 16) & 255) / 255, green: CGFloat((hex >> 8) & 255) / 255,
            blue: CGFloat(hex & 255) / 255, alpha: 1)
}
func gradient(_ a: Int, _ b: Int, _ path: NSBezierPath) {
    NSGradient(starting: color(a), ending: color(b))!.draw(in: path, angle: -85)
}
func star(_ x: CGFloat, _ y: CGFloat, _ radius: CGFloat) {
    let line = NSBezierPath()
    line.move(to: CGPoint(x: x, y: y + radius))
    for (a,b) in [(1.0,0.0),(0.0,-1.0),(-1.0,0.0),(0.0,1.0)] {
        let center = CGPoint(x: x, y: y)
        line.curve(to: CGPoint(x: x + radius * a, y: y + radius * b),
                   controlPoint1: CGPoint(x: x - radius * b * 0.23, y: y + radius * a * 0.23),
                   controlPoint2: CGPoint(x: center.x + radius * a * 0.23, y: center.y + radius * b * 0.23))
    }
    NSColor.white.setFill(); line.fill()
}

for points in [16, 32, 128, 256, 512] {
    for scale in 1...2 {
        let pixels = points * scale
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
        let ctx = NSGraphicsContext.current!.cgContext
        ctx.scaleBy(x: CGFloat(pixels)/1024, y: CGFloat(pixels)/1024)
        let tile = NSBezierPath(roundedRect: NSRect(x: 92, y: 92, width: 840, height: 840), xRadius: 194, yRadius: 194)
        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 0, height: -12), blur: 19, color: NSColor.black.withAlphaComponent(0.3).cgColor)
        color(0x105454).setFill(); tile.fill()
        ctx.restoreGState()
        gradient(0x229584, 0x073943, tile)
        ctx.saveGState()
        ctx.translateBy(x: 512, y: 490)
        ctx.rotate(by: .pi / 4)
        let eraser = NSBezierPath(roundedRect: NSRect(x: -296, y: -143, width: 592, height: 286), xRadius: 60, yRadius: 60)
        ctx.setShadow(offset: CGSize(width: 0, height: -17), blur: 20, color: color(0x093840).cgColor)
        NSColor.white.setFill(); eraser.fill()
        ctx.setShadow(offset: .zero, blur: 0, color: nil)
        eraser.addClip()
        gradient(0xffffff, 0xbdeee2, eraser)
        gradient(0xffaa82, 0xf55554, NSBezierPath(rect: CGRect(x: -85, y: -143, width: 381, height: 286)))
        ctx.restoreGState()
        star(326, 683, 113)
        if pixels > 32 { star(463, 782, 47) }
        NSColor.white.setFill()
        NSBezierPath(roundedRect: NSRect(x: 488, y: 238, width: 275, height: 45), xRadius: 22, yRadius: 22).fill()
        NSGraphicsContext.restoreGraphicsState()
        let suffix = scale == 1 ? "" : "@2x"
        let url = folder.appendingPathComponent("icon_\(points)x\(points)\(suffix).png")
        try bitmap.representation(using: .png, properties: [:])!.write(to: url)
    }
}
