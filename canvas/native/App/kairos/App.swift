// The kairos macOS / iOS app: a SwiftUI window around the web app (canvas/web/app, bundled), whose audio
// pipeline runs natively (the kairos package: AVAudioEngine, Mimi and the model on MLX / Core ML).
// MIT license.
import SwiftUI
import WebKit

@main
struct ShellApp: App {
  @State private var shell = Shell()
  var body: some Scene {
    WindowGroup("ΚΑΙΡΟΣ · το αγόρι") {
      WebView(shell.page)
        .ignoresSafeArea(edges: .bottom)
        #if os(macOS)
        .frame(minWidth: 400, minHeight: 600)
        #endif
        .task { await shell.start() }
    }
    #if os(macOS)
    .defaultSize(width: 520, height: 900)
    #endif
  }
}
