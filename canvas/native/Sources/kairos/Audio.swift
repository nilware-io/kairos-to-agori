// The native counterpart of canvas/web/app/public/worklet.js on AVAudioEngine: mic (voice processing /
// echo cancellation on request) -> gain -> noise gate -> frames of `hop` samples at 24 kHz for the
// encoder; decoded frames -> jitter buffer (160 ms prefill, 960 ms cap) -> output volume -> speakers.
// Test mode: a sample replaces the mic, clocked by the output, and is mixed in at 0.7. Levels (dBFS) of
// the raw mic, of what the model hears and of the output, as the worklet reports them. MIT license.
@preconcurrency import AVFoundation
import Foundation
import Synchronization

public let audioRate = 24000.0

/// the audio-thread state, shared by the mic tap, the output render callback and the UI (one lock)
public final class DuplexCore: Sendable {
  struct State {
    var hop = 1920
    var inBuf: [Float] = [], inPos = 0
    var queue: [[Float]] = [], cur: [Float] = [], curPos = 0
    var playing = false, underruns = 0, running = false
    var inGain: Float = 1, outVol: Float = 1, gateDb = -Float.infinity, gateG: Float = 1, holdLeft = 0
    var lv = (raw: 0.0, proc: 0.0, out: 0.0, model: 0.0)
    var sample: [Float]? = nil, samplePos = 0
    var renders = 0
    var queued: Int { queue.reduce(0) { $0 + $1.count } + (cur.count - curPos) }
  }
  let s = Mutex(State())
  /// frames for the encoder (called on the audio threads)
  let onFrame: @Sendable ([Float]) -> Void
  public init(onFrame: @escaping @Sendable ([Float]) -> Void) { self.onFrame = onFrame }

  static let prefill = 3840, cap = 23040
  static func db(_ ms: Double) -> Float { Float(10 * log10(ms + 1e-12)) }

  public func run(_ on: Bool, hop: Int, sample: [Float]?) {
    s.withLock { st in
      st.running = on; st.hop = hop; st.inBuf = [Float](repeating: 0, count: hop); st.inPos = 0
      st.queue = []; st.cur = []; st.curPos = 0; st.playing = false
      st.sample = sample; st.samplePos = 0
    }
  }
  public func params(inGain: Float?, outVol: Float?, gateDb: Float??) {
    s.withLock { st in
      if let inGain { st.inGain = inGain }
      if let outVol { st.outVol = outVol }
      if let gateDb { st.gateDb = gateDb ?? -Float.infinity }
    }
  }
  /// a decoded frame for the speaker
  public func play(_ pcm: [Float]) {
    s.withLock { st in
      guard st.running else { return }
      st.queue.append(pcm)
      while st.queued > Self.cap, !st.queue.isEmpty { st.queue.removeFirst() }   // never let output lag grow
    }
  }
  public var sampleMode: Bool { s.withLock { $0.sample != nil } }

  /// mic (or sample) block: gain, gate, levels, framing; frames go out after the lock is released
  func input(_ raw: UnsafeBufferPointer<Float>, _ st: inout State) -> [[Float]] {
    let n = raw.count
    guard n > 0 else { return [] }
    var x = [Float](repeating: 0, count: n)
    var sRaw = 0.0, sIn = 0.0
    for k in 0 ..< n { sRaw += Double(raw[k] * raw[k]); x[k] = raw[k] * st.inGain; sIn += Double(x[k] * x[k]) }
    if st.gateDb > -Float.infinity {
      if Self.db(sIn / Double(n)) >= st.gateDb { st.holdLeft = Int(0.25 * audioRate) }          // 250 ms hold
      let target: Float = st.holdLeft > 0 ? 1 : 0
      st.holdLeft = max(0, st.holdLeft - n)
      for k in 0 ..< n { st.gateG += (target - st.gateG) * (target > 0 ? 0.05 : 0.002); x[k] *= st.gateG }
    } else {
      st.gateG = 1
    }
    var sProc = 0.0
    for k in 0 ..< n { x[k] = min(1, max(-1, x[k])); sProc += Double(x[k] * x[k]) }
    st.lv.raw = max(st.lv.raw, sRaw / Double(n)); st.lv.proc = max(st.lv.proc, sProc / Double(n))
    guard st.running else { return [] }
    var out: [[Float]] = []
    var i = 0
    while i < n {
      let c = min(n - i, st.hop - st.inPos)
      for j in 0 ..< c { st.inBuf[st.inPos + j] = x[i + j] }
      st.inPos += c; i += c
      if st.inPos == st.hop { out.append(st.inBuf); st.inPos = 0 }
    }
    return out
  }

  /// the mic tap (converted to 24 kHz mono); ignored while a sample plays
  public func mic(_ p: UnsafeBufferPointer<Float>) {
    let frames = s.withLock { st -> [[Float]] in st.sample != nil ? [] : input(p, &st) }
    for f in frames { onFrame(f) }
  }

  /// the output render callback
  public func render(_ out: UnsafeMutableBufferPointer<Float>) {
    let n = out.count
    let frames = s.withLock { st -> [[Float]] in
      var frames: [[Float]] = []
      var block: [Float]? = nil
      st.renders += 1
      if let smp = st.sample {                         // test mode: the sample (then silence) is the input
        var b = [Float](repeating: 0, count: n)
        let left = smp.count - st.samplePos
        if left > 0 { for k in 0 ..< min(left, n) { b[k] = smp[st.samplePos + k] } }
        st.samplePos += n
        frames = b.withUnsafeBufferPointer { input($0, &st) }
        block = b
      }
      if !st.running {
        for k in 0 ..< n { out[k] = 0 }
      } else {
        if !st.playing && st.queued >= Self.prefill { st.playing = true }
        var i = 0
        while i < n {
          if st.curPos >= st.cur.count {
            if st.playing, !st.queue.isEmpty { st.cur = st.queue.removeFirst(); st.curPos = 0 } else {
              if st.playing { st.underruns += 1 }
              st.playing = false
              for k in i ..< n { out[k] = 0 }
              break
            }
          }
          out[i] = st.cur[st.curPos] * st.outVol; st.curPos += 1; i += 1
        }
        var sm = 0.0
        for k in 0 ..< n { sm += Double(out[k] * out[k]) }
        st.lv.model = max(st.lv.model, sm / Double(n))
        if let block { for k in 0 ..< n { out[k] += 0.7 * block[k] * st.outVol } }
        var so = 0.0
        for k in 0 ..< n { so += Double(out[k] * out[k]) }
        st.lv.out = max(st.lv.out, so / Double(n))
      }
      return frames
    }
    for f in frames { onFrame(f) }
  }

  /// the worklet's "levels" report (and resets the peak window)
  public func levels() -> [String: Any] {
    s.withLock { st in
      let l = st.lv
      st.lv = (0, 0, 0, 0)
      return ["type": "levels", "raw": Self.db(l.raw), "proc": Self.db(l.proc), "out": Self.db(l.out), "model": Self.db(l.model), "gate": st.gateG]
    }
  }
  public func playStats() -> [String: Any] {
    s.withLock { ["type": "stats", "queued": $0.queue.count, "underruns": $0.underruns, "renders": $0.renders] }
  }
}

/// converts the mic tap's buffers to 24 kHz mono float (used on the tap's thread only)
final class MicConverter: @unchecked Sendable {
  let conv: AVAudioConverter
  let outFmt: AVAudioFormat
  init?(from f: AVAudioFormat) {
    guard let o = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: audioRate, channels: 1, interleaved: false),
          let c = AVAudioConverter(from: f, to: o) else { return nil }
    conv = c; outFmt = o
  }
  func convert(_ b: AVAudioPCMBuffer, _ use: (UnsafeBufferPointer<Float>) -> Void) {
    let cap = AVAudioFrameCount(Double(b.frameLength) * audioRate / b.format.sampleRate) + 64
    guard let out = AVAudioPCMBuffer(pcmFormat: outFmt, frameCapacity: cap) else { return }
    nonisolated(unsafe) var fed = false
    var err: NSError?
    conv.convert(to: out, error: &err) { _, status in
      if fed { status.pointee = .noDataNow; return nil }
      fed = true; status.pointee = .haveData; return b
    }
    if let p = out.floatChannelData, out.frameLength > 0 { use(UnsafeBufferPointer(start: p[0], count: Int(out.frameLength))) }
  }
}

/// the audio engine: output always (the model's voice), the mic on request
@MainActor public final class DuplexAudio {
  public let core: DuplexCore
  let engine = AVAudioEngine()
  var source: AVAudioSourceNode?
  var micOn = false

  public init(onFrame: @escaping @Sendable ([Float]) -> Void) { core = DuplexCore(onFrame: onFrame) }

  var clock: Task<Void, Never>?

  /// muted (test runs): no audio device; a 24 kHz clock pulls the same render path in 20 ms blocks, so
  /// levels, framing, the jitter buffer and the pipeline run as they would, and nothing is heard
  public func ensure(muted: Bool = false) throws {
    guard source == nil, clock == nil else { return }
    if muted {
      let core = self.core
      clock = Task.detached {
        var buf = [Float](repeating: 0, count: 480)
        let c = ContinuousClock()
        var next = c.now
        while !Task.isCancelled {
          next += .milliseconds(20)
          buf.withUnsafeMutableBufferPointer { core.render($0) }
          try? await Task.sleep(until: next, clock: c)
        }
      }
      return
    }
    #if os(iOS)
    let ses = AVAudioSession.sharedInstance()
    try ses.setCategory(.playAndRecord, mode: .voiceChat, options: [.defaultToSpeaker, .allowBluetoothHFP])
    try ses.setPreferredSampleRate(audioRate)
    try ses.setActive(true)
    #endif
    let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: audioRate, channels: 1, interleaved: false)!
    let core = self.core
    let src = AVAudioSourceNode(format: fmt) { @Sendable _, _, frameCount, abl -> OSStatus in
      let l = UnsafeMutableAudioBufferListPointer(abl)
      guard let d = l[0].mData else { return noErr }
      core.render(UnsafeMutableBufferPointer(start: d.assumingMemoryBound(to: Float.self), count: Int(frameCount)))
      return noErr
    }
    engine.attach(src)
    engine.connect(src, to: engine.mainMixerNode, format: fmt)
    engine.connect(engine.mainMixerNode, to: engine.outputNode, format: nil)
    source = src
    try engine.start()
  }

  /// mic on with (aec) or without voice processing; asks for permission first
  public func startMic(aec: Bool) async throws {
    guard await AVAudioApplication.requestRecordPermission() else { throw EngineError(code: "mic_denied", "microphone permission denied") }
    stopMic()
    engine.stop()
    let input = engine.inputNode
    if input.isVoiceProcessingEnabled != aec { try input.setVoiceProcessingEnabled(aec) }
    let f = input.outputFormat(forBus: 0)
    guard f.sampleRate > 0, let conv = MicConverter(from: f) else { throw EngineError(code: "no_mic", "no microphone") }
    let core = self.core
    input.installTap(onBus: 0, bufferSize: 1024, format: f) { @Sendable buf, _ in conv.convert(buf) { core.mic($0) } }
    micOn = true
    try engine.start()
  }

  public var engineInfo: String { "running \(engine.isRunning) out \(engine.outputNode.outputFormat(forBus: 0)) mixer->out \(engine.outputConnectionPoints(for: engine.mainMixerNode, outputBus: 0).count) src->mixer \(source.map { engine.outputConnectionPoints(for: $0, outputBus: 0).count } ?? -1)" }

  public func stopMic() {
    guard micOn else { return }
    engine.inputNode.removeTap(onBus: 0)
    micOn = false
  }
}
