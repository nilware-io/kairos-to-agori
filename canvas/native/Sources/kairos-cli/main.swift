// kairos-cli: parity checks against the WebGPU engine's reference outputs (tools/make_ref.ts), per-stage
// timings on this machine, and an offline run of a sample through encode -> model -> decode. MIT license.
//
//   kairos-cli mimi   <assets dir> <mimi ref dir>          (MLX and Core ML vs the reference Mimi)
//   kairos-cli parity <assets dir> <model> <ref dir> [frames]
//   kairos-cli bench  <assets dir> <model> [frames]
//   kairos-cli run    <assets dir> <model> <in.i16|in.wav> <out.wav> [frames]
import CoreML
import Foundation
import kairos
import MLX

func readBin<T>(_ path: String, _: T.Type) -> [T] {
  let d = FileManager.default.contents(atPath: path) ?? Data()
  return d.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
}
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }
func stats(_ a: [Double]) -> String {
  let s = a.sorted(); guard !s.isEmpty else { return "-" }
  return String(format: "mean %.2f  p50 %.2f  p95 %.2f  max %.2f ms", s.reduce(0, +) / Double(s.count), s[s.count / 2], s[Int(Double(s.count) * 0.95)], s.last!)
}
func loadCfg(_ assets: String, _ model: String) throws -> CanvasCfg {
  try JSONDecoder().decode(CanvasCfg.self, from: Data(contentsOf: URL(fileURLWithPath: "\(assets)/\(model)/model.json")))
}
func readPcm(_ path: String) -> [Float] {
  if path.hasSuffix(".wav") {
    let d = FileManager.default.contents(atPath: path)!
    let i16: [Int16] = d.subdata(in: 44 ..< d.count).withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
    return i16.map { Float($0) / 32768 }
  }
  return readBin(path, Int16.self).map { Float($0) / 32768 }
}
func writeWav(_ path: String, _ x: [Float]) {
  var d = Data()
  func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
  func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
  d.append(contentsOf: Array("RIFF".utf8)); u32(UInt32(36 + x.count * 2)); d.append(contentsOf: Array("WAVEfmt ".utf8))
  u32(16); u16(1); u16(1); u32(24000); u32(48000); u16(2); u16(16); d.append(contentsOf: Array("data".utf8)); u32(UInt32(x.count * 2))
  for v in x { u16(UInt16(bitPattern: Int16(max(-32768, min(32767, (v * 32768).rounded()))))) }
  try? d.write(to: URL(fileURLWithPath: path))
}

struct RefStep: Decodable {
  var frame: [Int32]; var gate: Float; var surprise: Float; var soon: Float; var S: Int
  var heard: [[Double]]; var thought: String?; var tgate: Float; var est: [Int]; var nev: Int
}
struct RefModel: Decodable { var steps: [RefStep]; var taps: [String: Int] }
struct RefSampled: Decodable { var steps: [RefStep] }

/// KAIROS_MIMI=coreml: Mimi's conv stacks on Core ML from KAIROS_COREML (default <assets>/coreml), compute
/// units KAIROS_COREML_UNITS = ane (CPU + Neural Engine, default) | cpu | gpu | all, or cpu32 | gpu32 (fp32 models)
@MLXActor func mimiANE(_ assets: String) async throws -> MimiCoreML? {
  let env = ProcessInfo.processInfo.environment
  guard env["KAIROS_MIMI"] == "coreml" else { return nil }
  let dir = URL(fileURLWithPath: env["KAIROS_COREML"] ?? "\(assets)/coreml")
  let u = env["KAIROS_COREML_UNITS"] ?? "ane"
  let units: MLComputeUnits = switch u { case "cpu", "cpu32": .cpuOnly; case "gpu", "gpu32": .cpuAndGPU; case "all": .all; default: .cpuAndNeuralEngine }
  let m = try await MimiCoreML.load(dir, cache: dir.appendingPathComponent("compiled"), units: units, fp32: u.hasSuffix("32"))
  print("Mimi SEANet on Core ML (\(u))")
  return m
}

@MLXActor func parity(_ assets: String, _ model: String, _ ref: String, _ nMax: Int?) async throws {
  let ane = try await mimiANE(assets)
  let cfg = try loadCfg(assets, model)
  let k = cfg.rate ?? 1, hop = Mimi.frame / k
  let refCodes = readBin("\(ref)/enc_codes.u32", UInt32.self).map { Int32($0) }
  let N = min(nMax ?? Int.max, refCodes.count / 12)
  let pcm = readPcm("\(assets)/\(model)/sample_user.i16")
  let mimi = try Weights.load(URL(fileURLWithPath: "\(assets)/mimi.safetensors"))

  // ---- encode
  let enc = EncodeEngine(mimi, rate: k, ane: ane?.enc)
  var match = 0, sem = 0, framesEq = 0, firstMis = -1
  var tEnc: [Double] = []
  for i in 0 ..< N {
    let t0 = now()
    guard case .codes(let c) = enc.run(.pcm(Array(pcm[i * hop ..< (i + 1) * hop]))) else { fatalError() }
    tEnc.append(now() - t0)
    let r = Array(refCodes[i * 12 ..< (i + 1) * 12])
    let m = zip(c, r).filter { $0 == $1 }.count
    match += m; if c[0] == r[0] { sem += 1 }; if m == 12 { framesEq += 1 } else if firstMis < 0 { firstMis = i }
  }
  print(String(format: "ENCODE  codes %d/%d (%.2f%%)  semantic %d/%d  frames identical %d/%d  first mismatch %d", match, N * 12, 100 * Double(match) / Double(N * 12), sem, N, framesEq, N, firstMis))
  print("        time \(stats(Array(tEnc.dropFirst(5))))")

  // ---- model (teacher forced on the reference codes)
  let rm = try JSONDecoder().decode(RefModel.self, from: Data(contentsOf: URL(fileURLWithPath: "\(ref)/model.json")))
  let mw = try Weights.load(URL(fileURLWithPath: "\(assets)/\(model)/model.safetensors"))
  func tap(_ n: String) -> [Float] { readBin("\(ref)/taps_\(n).f32", Float.self) }
  let tapPh0 = tap("perc0.ph"), tapGr0 = tap("perc0.gr"), tapPh1 = tap("perc1.ph"), tapR = tap("mind.r"), tapMu0 = tap("perc0.mu")
  let nPh = rm.taps["perc0.ph"]!, nGr = rm.taps["perc0.gr"]!, nR = rm.taps["mind.r"]!, nMu = rm.taps["perc0.mu"] ?? 0
  let me = try ModelEngine(mw, cfg: cfg, seed: 1, sampling: Sampling(temp: 0, topK: 250, tempAc: 0, topKAc: 250), gate: 0.4)   // runs step 0
  let mind = me.mind!
  var fEq = 0, firstDiv = -1, heardEq = 0, thoughtEq = 0, estEq = 0
  var gErr: Float = 0, sErr: Float = 0, oErr: Float = 0, phErr: Float = 0, grErr: Float = 0, rErr: Float = 0, muErr: Float = 0, tgErr: Float = 0
  var ctcArgEq = 0, ctcArgN = 0
  var tModel: [Double] = []
  func amax(_ a: ArraySlice<Float>) -> Int { var b = a.startIndex; for i in a.indices where a[i] > a[b] { b = i }; return b - a.startIndex }
  let steps = min(N + 1, rm.steps.count)
  for s in 0 ..< steps {
    let rs = rm.steps[s]
    var f = me.frame0                         // step 0 ran in the engine's init
    let t0 = now()
    if s > 0 { guard case .codes(let o) = me.run(.codes(Array(refCodes[(s - 1) * 12 ..< s * 12]))) else { fatalError() }; f = o }
    if s > 0 { tModel.append(now() - t0) }
    let same = f == rs.frame
    if same { fEq += 1 } else if firstDiv < 0 { firstDiv = s }
    let ok = firstDiv < 0 || s < firstDiv       // continuous metrics until the first divergence
    if ok {
      gErr = max(gErr, abs(me.cortex.lastGate - rs.gate)); sErr = max(sErr, abs(me.cortex.lastSurprise - rs.surprise))
      oErr = max(oErr, abs(me.cortex.lastSoon - rs.soon)); tgErr = max(tgErr, abs(mind.lastThoughtGate - rs.tgate))
      if s > 0 && !mind.lastPerc.isEmpty {
        let p = mind.lastPerc, S = nMu > 0 ? 5 : 3
        for i in 0 ..< nPh { phErr = max(phErr, abs(p[0][i] - tapPh0[s * nPh + i])) }
        for i in 0 ..< nGr { grErr = max(grErr, abs(p[1][i] - tapGr0[s * nGr + i])) }
        for i in 0 ..< nPh { phErr = max(phErr, abs(p[S][i] - tapPh1[s * nPh + i])) }
        if nMu > 0 { for i in 0 ..< nMu { muErr = max(muErr, abs(p[4][i] - tapMu0[s * nMu + i])) } }
        ctcArgN += 2
        if amax(p[0][...]) == amax(tapPh0[(s * nPh) ..< ((s + 1) * nPh)]) { ctcArgEq += 1 }
        if amax(p[S][...]) == amax(tapPh1[(s * nPh) ..< ((s + 1) * nPh)]) { ctcArgEq += 1 }
      }
      for i in 0 ..< nR { rErr = max(rErr, abs(mind.lastR[i] - tapR[s * nR + i])) }
    }
    let h = mind.lastHeard.map { [Double($0.ch), Double($0.tok), $0.t0, $0.t1] }
    if h.count == rs.heard.count && zip(h, rs.heard).allSatisfy({ zip($0, $1).allSatisfy { abs($0 - $1) < 1e-6 } }) { heardEq += 1 }
    if mind.lastThought == rs.thought { thoughtEq += 1 }
    if mind.est == rs.est { estEq += 1 }
    if s < 3 || (!same && s == firstDiv) { print("  step \(s): \(same ? "=" : "≠") gate \(me.cortex.lastGate) / \(rs.gate)  ev \(mind.ev.count)/\(rs.nev)  \(f.map(String.init).joined(separator: ",")) | \(rs.frame.map(String.init).joined(separator: ","))") }
  }
  print("MODEL   frames identical \(fEq)/\(steps)  first divergence \(firstDiv)  heard-events equal \(heardEq)/\(steps)  thoughts equal \(thoughtEq)/\(steps)  thought canvases (argmax) equal \(estEq)/\(steps)")
  print(String(format: "        until divergence: max |Δ| gate %.2e  surprise %.2e  soon %.2e  thought-gate %.2e  readout r %.2e", gErr, sErr, oErr, tgErr, rErr))
  print(String(format: "        perception logits max |Δ| phones %.2e  letters %.2e  music %.2e  CTC argmax equal %d/%d", phErr, grErr, muErr, ctcArgEq, ctcArgN))
  print("        time \(stats(Array(tModel.dropFirst(5))))")

  // ---- decode (on the reference model frames)
  let refPcm = readBin("\(ref)/dec_pcm.f32", Float.self)
  let dec = DecodeEngine(mimi, rate: k, ane: ane?.dec)
  var err = 0.0, en = 0.0, mx: Float = 0
  var tDec: [Double] = []
  for i in 0 ..< N {
    let t0 = now()
    guard case .pcm(let y) = dec.run(.codes(rm.steps[i + 1].frame)) else { fatalError() }
    tDec.append(now() - t0)
    for j in 0 ..< hop { let d = Double(y[j] - refPcm[i * hop + j]); err += d * d; en += Double(refPcm[i * hop + j] * refPcm[i * hop + j]); mx = max(mx, abs(Float(d))) }
  }
  print(String(format: "DECODE  pcm rel err %.2e  max |Δ| %.2e", (err / max(en, 1e-20)).squareRoot(), mx))
  print("        time \(stats(Array(tDec.dropFirst(5))))")

  // ---- sampled run (seed 1)
  if let sd = try? JSONDecoder().decode(RefSampled.self, from: Data(contentsOf: URL(fileURLWithPath: "\(ref)/sampled.json"))) {
    let m2 = try ModelEngine(mw, cfg: cfg, seed: 1, sampling: Sampling(), gate: 0.4)
    var eq = 0, c0 = 0, codesEq = 0, first = -1
    for s in 1 ..< sd.steps.count {
      guard case .codes(let f) = m2.run(.codes(Array(refCodes[(s - 1) * 12 ..< s * 12]))) else { fatalError() }
      let r = sd.steps[s].frame
      if f == r { eq += 1 } else if first < 0 { first = s }
      if f[0] == r[0] { c0 += 1 }
      codesEq += zip(f, r).filter { $0 == $1 }.count
    }
    let n = sd.steps.count - 1
    print("SAMPLED frames identical \(eq)/\(n) (first divergence \(first))  c0 equal \(c0)/\(n)  codes equal \(codesEq)/\(n * 12)")
  }
  let te = tEnc.dropFirst(5).reduce(0, +) / Double(max(1, tEnc.count - 5)), tm = tModel.dropFirst(5).reduce(0, +) / Double(max(1, tModel.count - 5)), td = tDec.dropFirst(5).reduce(0, +) / Double(max(1, tDec.count - 5))
  print(String(format: "TOTAL   encode %.2f + model %.2f + decode %.2f = %.2f ms per %d ms frame", te, tm, td, te + tm + td, 80 / k))
}

@MLXActor func bench(_ assets: String, _ model: String, _ n: Int) async throws {
  let ane = try await mimiANE(assets)
  let cfg = try loadCfg(assets, model)
  let k = cfg.rate ?? 1, hop = Mimi.frame / k
  let pcm = readPcm("\(assets)/\(model)/sample_user.i16")
  let mimi = try Weights.load(URL(fileURLWithPath: "\(assets)/mimi.safetensors"))
  let mw = try Weights.load(URL(fileURLWithPath: "\(assets)/\(model)/model.safetensors"))
  let enc = EncodeEngine(mimi, rate: k, ane: ane?.enc), dec = DecodeEngine(mimi, rate: k, ane: ane?.dec), me = try ModelEngine(mw, cfg: cfg, seed: 7)
  var te: [Double] = [], tm: [Double] = [], td: [Double] = []
  for i in 0 ..< n {
    var t0 = now()
    let c = enc.run(.pcm(Array(pcm[i * hop ..< (i + 1) * hop]))); te.append(now() - t0); t0 = now()
    let f = me.run(c); tm.append(now() - t0); t0 = now()
    _ = dec.run(f); td.append(now() - t0)
  }
  print("encode \(stats(Array(te.dropFirst(10))))\nmodel  \(stats(Array(tm.dropFirst(10))))\ndecode \(stats(Array(td.dropFirst(10))))")
  let tot = zip(zip(te, tm), td).map { $0.0 + $0.1 + $1 }
  print("total  \(stats(Array(tot.dropFirst(10)))) per \(80 / k) ms frame")
  if Prof.on { print(Prof.report()) }
}

@MLXActor func runFile(_ assets: String, _ model: String, _ input: String, _ out: String, _ n: Int?) async throws {
  let ane = try await mimiANE(assets)
  let cfg = try loadCfg(assets, model)
  let k = cfg.rate ?? 1, hop = Mimi.frame / k
  let pcm = readPcm(input)
  let mimi = try Weights.load(URL(fileURLWithPath: "\(assets)/mimi.safetensors"))
  let mw = try Weights.load(URL(fileURLWithPath: "\(assets)/\(model)/model.safetensors"))
  let enc = EncodeEngine(mimi, rate: k, ane: ane?.enc), dec = DecodeEngine(mimi, rate: k, ane: ane?.dec), me = try ModelEngine(mw, cfg: cfg, seed: UInt64.random(in: 1 ... 1 << 31), gate: 0.4)
  var y: [Float] = []
  let N = min(n ?? Int.max, pcm.count / hop)
  for i in 0 ..< N {
    let f = me.run(enc.run(.pcm(Array(pcm[i * hop ..< (i + 1) * hop]))))
    if case .pcm(let p) = dec.run(f) { y += p }
    if let m = me.mind, !m.lastHeard.isEmpty || m.lastThought != nil {
      let h = m.lastHeard.map { "\($0.ch == 0 ? "other" : "self"):\(m.mc.tokens[$0.tok])" }.joined(separator: " ")
      print(String(format: "%6.2f s  gate %.2f  %@ %@", Double(i) * Double(hop) / 24000, me.cortex.lastGate, h, m.lastThought.map { "thought:\($0)" } ?? ""))
    }
  }
  // the model's voice + 0.7 x the input, as the app plays it
  let mix = y.indices.map { y[$0] + 0.7 * (($0 < pcm.count) ? pcm[$0] : 0) }
  writeWav(out, mix)
  print("wrote \(out) (\(y.count) samples)")
}

/// Mimi encoder intermediates vs the WebGPU taps (canvas/web/gpu/test/tap_test.ts output)
@MLXActor func mimiDebug(_ mimiPath: String, _ pcmPath: String, _ tapsPath: String) throws {
  let W = try Weights.load(URL(fileURLWithPath: mimiPath))
  let ref = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: tapsPath))) as! [String: [Double]]
  let pcm = readBin(pcmPath, Float.self)
  useCompile = false                        // taps need the plain graph
  let enc = MimiEncoder(W, codebooks: Codebooks(W))
  var f = 0
  enc.tap = { name, x in
    guard let r = ref["f\(f)_\(name)"] else { return }
    let a = x.T.asArray(Float.self)          // ours (l, c) -> (c, l) as the WebGPU buffers
    let b = ["pretr", "tr", "n1", "att", "o", "ff2", "x1", "z"].contains(name) ? x.asArray(Float.self) : a
    var m = 0.0, sc = 0.0
    var so = 0.0
    for i in 0 ..< min(b.count, r.count) { m = max(m, abs(Double(b[i]) - r[i])); sc = max(sc, abs(r[i])); so = max(so, abs(Double(b[i]))) }
    print("f\(f) \(name.padding(toLength: 7, withPad: " ", startingAt: 0)) n \(b.count)/\(r.count)  max|Δ| \(String(format: "%.3e", m))  scale \(String(format: "%.3e", sc)) ours \(String(format: "%.3e", so))")
  }
  for i in 0 ..< 2 { f = i; let c = enc.step(Array(pcm[i * 1920 ..< (i + 1) * 1920])); eval(c); print("codes", c.asArray(Int32.self)) }
}

@MLXActor func selftest() {
  let m = MLXArray([true, false, true, true], [2, 2])
  print("mask", m.asArray(Bool.self), m.dtype)
  let q = MLXArray((0 ..< 8).map { Float($0) * 0.1 }, [2, 1, 4]), k = MLXArray((0 ..< 8).map { Float($0) * 0.2 - 0.5 }, [2, 1, 4])
  let v = MLXArray((0 ..< 8).map { Float($0) }, [2, 1, 4])
  print("attend", attendForTest(q, k, v, m).asArray(Float.self))
  let r = MLXArray.zeros([3, 1, 4]); r[1] = v[0]
  print("ring set", r.asArray(Float.self))
  var arr = [MLXArray.zeros([3, 1, 4])]; arr[0][2] = v[1]
  print("array elem set", arr[0].asArray(Float.self))
}

/// single-stream Mimi (no polyphase) vs the reference implementation's codes / PCM (gpu_test/ref:
/// mimi_in.f32, mimi.codes.json, mimi.pcm.f32), for MLX and Core ML (CPU+ANE, CPU, GPU)
@MLXActor func mimiCheck(_ assets: String, _ ref: String) async throws {
  let W = try Weights.load(URL(fileURLWithPath: "\(assets)/mimi.safetensors"))
  let cb = Codebooks(W)
  let pcm = readBin("\(ref)/mimi_in.f32", Float.self), refPcm = readBin("\(ref)/mimi.pcm.f32", Float.self)
  let refCodes = try JSONDecoder().decode([[Int32]].self, from: Data(contentsOf: URL(fileURLWithPath: "\(ref)/mimi.codes.json")))
  let N = refCodes.count, F = Mimi.frame
  let dir = URL(fileURLWithPath: ProcessInfo.processInfo.environment["KAIROS_COREML"] ?? "\(assets)/coreml")
  let runs: [(String, MLComputeUnits?, Bool)] = [("mlx", nil, false), ("coreml ane", .cpuAndNeuralEngine, false), ("coreml cpu", .cpuOnly, false),
    ("coreml gpu", .cpuAndGPU, false), ("coreml32 cpu", .cpuOnly, true), ("coreml32 gpu", .cpuAndGPU, true)]
  for (name, units, fp32) in runs {
    var ane: MimiCoreML? = nil
    if let units {
      ane = try await MimiCoreML.load(dir, cache: dir.appendingPathComponent("compiled"), units: units, fp32: fp32)
      if name == "coreml ane" {
        for n in ["mimi_enc", "mimi_dec"] {
          let p = await MimiCoreML.placement(dir.appendingPathComponent("compiled/\(n).mlmodelc"), units: units)
          print("  \(n) op placement \(p.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", "))")
        }
      }
    }
    let enc = EncodeEngine(W, rate: 1, ane: ane?.enc), dec = DecodeEngine(W, rate: 1, ane: ane?.dec)
    _ = cb
    var match = 0, sem = 0, te: [Double] = [], td: [Double] = []
    var err = 0.0, en = 0.0
    for i in 0 ..< N {
      var t0 = now()
      guard case .codes(let c) = enc.run(.pcm(Array(pcm[i * F ..< (i + 1) * F]))) else { fatalError() }
      te.append(now() - t0)
      match += zip(c, refCodes[i]).filter { $0 == $1 }.count; if c[0] == refCodes[i][0] { sem += 1 }
      t0 = now()
      guard case .pcm(let y) = dec.run(.codes(refCodes[i])) else { fatalError() }
      td.append(now() - t0)
      for j in 0 ..< F { let d = Double(y[j] - refPcm[i * F + j]); err += d * d; en += Double(refPcm[i * F + j] * refPcm[i * F + j]) }
    }
    print(String(format: "%-12@ encode codes %d/%d (%.2f%%) semantic %d/%d  %.2f ms | decode pcm rel err %.2e (SNR %.1f dB)  %.2f ms",
                 name, match, N * 12, 100 * Double(match) / Double(N * 12), sem, N, te.dropFirst(3).reduce(0, +) / Double(N - 3),
                 (err / en).squareRoot(), 10 * log10(en / max(err, 1e-30)), td.dropFirst(3).reduce(0, +) / Double(N - 3)))
  }
}

@MLXActor func perf(_ assets: String) throws {
  for (n, ms) in mimiPerf(try Weights.load(URL(fileURLWithPath: "\(assets)/mimi.safetensors"))) { print(n.padding(toLength: 34, withPad: " ", startingAt: 0), String(format: "%.2f ms", ms)) }
}

let a = CommandLine.arguments
switch a.count > 1 ? a[1] : "" {
case "mimi" where a.count >= 4: try await mimiCheck(a[2], a[3])
case "parity" where a.count >= 5: try await parity(a[2], a[3], a[4], a.count > 5 ? Int(a[5]) : nil)
case "bench" where a.count >= 4: try await bench(a[2], a[3], a.count > 4 ? Int(a[4])! : 200)
case "mimidebug" where a.count >= 5: try await mimiDebug(a[2], a[3], a[4])
case "selftest": await selftest()
case "audiotest":
  let au = DuplexAudio { _ in }
  try au.ensure()                                // does the output device pull? (renders > 0)
  au.core.run(true, hop: 960, sample: [Float](repeating: 0.1, count: 48000))
  for _ in 0 ..< 4 { try await Task.sleep(for: .milliseconds(500)); print(au.core.playStats(), au.engineInfo) }
case "perf" where a.count >= 3: try await perf(a[2])
case "run" where a.count >= 6: try await runFile(a[2], a[3], a[4], a[5], a.count > 6 ? Int(a[6]) : nil)
default:
  print("usage:\n  kairos-cli mimi <assets> <ref dir>\n  kairos-cli parity <assets> <model> <ref dir> [frames]\n  kairos-cli bench <assets> <model> [frames]\n  kairos-cli run <assets> <model> <in.i16|wav> <out.wav> [frames]")
}
