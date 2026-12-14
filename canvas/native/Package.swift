// swift-tools-version: 6.2
// kairos: the speech pipeline of ΚΑΙΡΟΣ · το αγόρι (frozen Mimi + canvas cortex + mind) on Apple MLX, and a CLI for
// parity checks and timings. The SwiftUI app (App/kairos.xcodeproj) links the library. MIT license.
import PackageDescription

let package = Package(
  name: "kairos",
  platforms: [.macOS(.v26), .iOS(.v26)],
  products: [
    .library(name: "kairos", targets: ["kairos"]),
    .executable(name: "kairos-cli", targets: ["kairos-cli"]),
  ],
  dependencies: [
    .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.1"),
  ],
  targets: [
    .target(name: "kairos", dependencies: [.product(name: "MLX", package: "mlx-swift")]),
    .executableTarget(name: "kairos-cli", dependencies: ["kairos"]),
  ],
  swiftLanguageModes: [.v6]
)
