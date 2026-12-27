// macOS floating progress bar window with Cancel button for LTX-Compose.
import AppKit

final class FirstClickButton: NSButton {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override var acceptsFirstResponder: Bool { false }
}

final class Handler: NSObject, NSWindowDelegate {
    @objc func cancel(_ sender: Any?) { exit(1) }
    func windowWillClose(_ notification: Notification) { exit(1) }
}

let args = CommandLine.arguments
let title = args.count > 1 ? args[1] : "LTX-Compose"
let width = CGFloat(args.count > 2 ? Double(args[2]) ?? 560 : 560)

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let handler = Handler()

let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: width, height: 120),
                      styleMask: [.titled, .closable], backing: .buffered, defer: false)
window.title = title
window.level = .floating
window.isReleasedWhenClosed = false
window.delegate = handler

let label = NSTextField(labelWithString: "Starting LTX-Compose...")
label.frame = NSRect(x: 20, y: 80, width: width - 40, height: 20)
label.lineBreakMode = .byTruncatingTail

let bar = NSProgressIndicator(frame: NSRect(x: 20, y: 52, width: width - 40, height: 20))
bar.isIndeterminate = false
bar.minValue = 0
bar.maxValue = 100

let button = FirstClickButton(title: "Cancel", target: handler, action: #selector(Handler.cancel(_:)))
button.frame = NSRect(x: width - 120, y: 12, width: 100, height: 32)

for view in [label, bar, button] as [NSView] {
    window.contentView?.addSubview(view)
}
window.center()
window.orderFrontRegardless()

Thread {
    while let line = readLine() {
        let text = line.trimmingCharacters(in: .whitespaces)
        DispatchQueue.main.async {
            if text.hasPrefix("#") {
                label.stringValue = String(text.dropFirst()).trimmingCharacters(in: .whitespaces)
            } else if let pct = Double(text) {
                if pct >= 100 { exit(0) }
                bar.doubleValue = pct
            }
        }
    }
    DispatchQueue.main.async { exit(0) }
}.start()

app.run()
