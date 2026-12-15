import AVFoundation
import CryptoKit
import Foundation
import WatchKit

@_implementationOnly import CPhonon

private let models = ["hda192pw.15"]
private let labels = ["5M + 3M"]
private let voices = [("Reuben", "CF0NgaMwHMMrHZn0")]

private final class Stream: @unchecked Sendable {
  let data = NSMutableData(length: speech_bytes())!
  let dir: String, voice: String
  private(set) var inputDigest: Data?
  // The authenticated playback receipt is required even after Keychain restore.


  // One thread owns synthesis. The C queue publishes frames atomically to the audio thread.
  init(_ model: Int, _ preset: Int, root: URL) {
    dir = root.appendingPathComponent(models[model]).path
    voice = model == 0 ? voices[preset].1 + ".ba7a5a45@300" : ""
    _ = speech_init(data.mutableBytes)
  }
  var q: UnsafeMutablePointer<SpeechQueue> {
    data.mutableBytes.assumingMemoryBound(to: SpeechQueue.self)
  }
  private static let decoder = DispatchQueue(label: "Phonon.Chat.decoder", qos: .userInitiated)

  // Rust blocks while iterating PCM and joining its workers. Leave the
  // cooperative executor available for HTTP pulls and audio activation.
  func generateSegment(_ phrase: String) async throws -> Metrics {
    try Task.checkCancellation()
    return try await withCheckedThrowingContinuation { continuation in
      Self.decoder.async {
        continuation.resume(with: Result { try self.generate(phrase) })
      }
    }
  }

  func generate(_ phrase: String) throws -> Metrics {
    inputDigest = Data(SHA256.hash(data: Data(phrase.utf8)))
    var m = Metrics()
    if let error = synthesize(q, dir, voice, phrase, "", &m) {
      defer { phonon_free(error) }
      throw NSError(
        domain: "Phonon", code: 1, userInfo: [NSLocalizedDescriptionKey: String(cString: error)])
    }
    return m
  }
}

public struct SpeechReport: Codable, Sendable {
  public let model: String, warm: Bool
  public let milestonesMS: [String: Double]
  public let pcmMS: Double, renderMS: Double, hostMS: Double
  public let gapsMS: Double, duration: Double, generationMS: Double
  public let route: String
  public let inputDigest: Data?
  public var simulatorDigest: Data? {
    #if targetEnvironment(simulator)
      return inputDigest
    #else
      return nil
    #endif
  }
  public let audioDiagnostics: [String: Double]?
  public let summary: String, details: String, trace: String
}

/// One primed session shared across requests. All times are measured on Watch.
@MainActor public final class PhononSpeaker {
  nonisolated public static let checkpoints = models
  nonisolated public static let modelLabels = labels
  nonisolated public static let presets = voices.map { $0.0 }
  private let root: URL
  private var current: [Stream] = []
  private var stopped = false
  private var cancelDecoder: (() -> Void)?
  public var outputConsumed: Bool {
    guard !current.isEmpty else { return false }
    return current.allSatisfy { stream in
      speech_done(stream.q) && read_frames(stream.q) == queued_frames(stream.q)
    }
  }
  private var conversationEngine: AVAudioEngine?
  private var conversationBus: NSMutableData?

  public func attachDuplexOutput(to graph: AVAudioEngine) throws {
    guard current.isEmpty, conversationEngine == nil, !graph.isRunning,
      let bus = NSMutableData(length: speech_bus_size()),
      let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1),
      let source = speech_bus_node(bus, format)
    else { throw URLError(.cannotCreateFile) }
    graph.attach(source)
    if #available(watchOS 27, *) {
      try graph.connectNode(source, to: graph.mainMixerNode, format: format)
    } else {
      graph.connect(source, to: graph.mainMixerNode, format: format)
    }
    conversationEngine = graph
    conversationBus = bus
  }

  public func detachDuplexOutput() {
    if let bus = conversationBus { speech_bus_clear(bus.mutableBytes) }
    conversationBus = nil
    conversationEngine = nil
  }

  /// First nonempty source pull, using the scheduled presentation clock when supplied.
  public var firstPlayoutHost: UInt64? {
    guard let stream = current.first else { return nil }
    let ticks = speech_first_playout_host(stream.q)
    return ticks == 0 ? nil : ticks
  }

  /// Timestamp of the first native PCM chunk, independent of UI scheduling.
  public var firstPCMHostMS: Double? {
    guard let stream = current.first else { return nil }
    let ticks = speech_first_pcm_host(stream.q)
    return ticks == 0 ? nil : AVAudioTime.seconds(forHostTime: ticks) * 1000
  }
  private var onBuiltInSpeaker: Bool {
    AVAudioSession.sharedInstance().currentRoute.outputs.map(\.portType) == [.builtInSpeaker]
  }
  public private(set) var interruptedDigest: Data?
  public private(set) var rejectedAfterFrames: UInt32?
  public init(modelsDirectory: URL = Bundle.main.bundleURL.appendingPathComponent("Models")) {
    root = modelsDirectory
  }

  private func validate(_ model: Int, _ voice: Int) throws {
    guard models.indices.contains(model), voices.indices.contains(voice), current.isEmpty else {
      throw NSError(
        domain: "Phonon", code: 3,
        userInfo: [NSLocalizedDescriptionKey: "Invalid selection or speaker busy"])
    }
  }

  public func prepare(model: Int = 0, voice: Int = 0) async throws {
    try validate(model, voice)
    let stream = Stream(model, voice, root: root)
    current = [stream]
    defer { current = [] }
    // Exercise the decoder and PCM path as well as loading the voice.
    // The throwaway stream is never connected to audio.
    stopped = false
    _ = try await Task.detached(priority: .userInitiated) {
      try await stream.generateSegment(model == 0 ? "Hi." : "")
    }.value
    try Task.checkCancellation()
  }

  public func stop() {
    stopped = true
    for stream in current { speech_cancel(stream.q) }
    cancelDecoder?()
  }

  private func checkStop() throws {
    if stopped || Task.isCancelled { throw CancellationError() }
  }

  // Fetch one clause ahead while the single decoder renders its predecessor.
  // Timestamp text on return from the provider, including all subsequent queueing.
  private nonisolated static func fetch(
    _ stream: Stream, _ i: Int,
    _ provider: @Sendable (Int) async throws -> String?
  ) async throws -> String? {
    guard let phrase = try await provider(i) else { return nil }
    speech_commit(stream.q)
    try Task.checkCancellation()
    guard !phrase.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      !phrase.utf8.contains(0), phrase.count <= 160
    else {
      throw NSError(
        domain: "Phonon", code: 4,
        userInfo: [NSLocalizedDescriptionKey: "Enter 1–160 characters"])
    }
    return phrase
  }

  /// A nil clause ends a live turn. One to four nonempty clauses, fetched one ahead.
  /// onFirstPCM observes published samples on the main actor, never on the audio callback.
  public func speakStream(
    model: Int = 0, voice: Int = 0, play: Bool = true,
    nextSegment: @escaping @Sendable (Int) async throws -> String?,
    onFirstPCM: () -> Void = {}, onPlaying: (String) -> Void = { _ in }
  ) async throws -> [SpeechReport] {
    try await synthesizeTurn(
      segmentCount: Int(SpeechTurnLimit), model: model, voice: voice,
      play: play, nextSegment: nextSegment, onFirstPCM: onFirstPCM,
      onPlaying: onPlaying)
  }

  private func synthesizeTurn(
    segmentCount: Int, model: Int, voice: Int, play: Bool,
    nextSegment: @escaping @Sendable (Int) async throws -> String?,
    onFirstPCM: () -> Void, onPlaying: (String) -> Void
  ) async throws -> [SpeechReport] {
    try validate(model, voice)
    try Task.checkCancellation()
    guard (1...Int(SpeechTurnLimit)).contains(segmentCount) else {
      throw NSError(
        domain: "Phonon", code: 6,
        userInfo: [NSLocalizedDescriptionKey: "Use 1–4 segments."])
    }
    let cue = mach_absolute_time()
    stopped = false
    rejectedAfterFrames = nil
    interruptedDigest = nil
    defer { current = [] }
    let streams = (0..<segmentCount).map { _ in Stream(model, voice, root: root) }
    current = streams
    func sinceCue() -> Double { speech_since(cue) }
    let lead: UInt32 = [3840, 9600, 19200][model]
    var activated = -1.0
    var start = -1.0
    var latency = -1.0
    var route = "silent"
    var diagnostics: [String: Double]?
    var inactiveMS = -1.0
    var stamps: [String: Double] = [:]
    stamps.reserveCapacity(14)
    let bus = play ? conversationBus : nil
    let shared = bus != nil
    let engine = play ? (conversationEngine ?? AVAudioEngine()) : nil
    defer { if let bus { speech_bus_clear(bus.mutableBytes) } }
    let session = AVAudioSession.sharedInstance()
    defer {
      if !shared { engine?.stop() }
      if activated >= 0 { try? session.setActive(false, options: .notifyOthersOnDeactivation) }
    }
    for stream in streams { speech_prepare_gain(stream.q) }
    stamps["providerStarted"] = sinceCue()
    let worker = Task.detached(priority: .userInitiated) {
      defer { speech_finish_worker(streams[0].q) }
      var results: [Metrics] = []
      guard var phrase = try await Self.fetch(streams[0], 0, nextSegment) else {
        throw URLError(.zeroByteResource)
      }
      for i in streams.indices {
        try Task.checkCancellation()
        if i + 1 < streams.count {
          async let following = Self.fetch(streams[i + 1], i + 1, nextSegment)
          results.append(try await streams[i].generateSegment(phrase))
          guard let next = try await following else {
            for unused in streams.dropFirst(i + 1) { speech_skip(unused.q) }
            break
          }
          phrase = next
        } else {
          results.append(try await streams[i].generateSegment(phrase))
        }
      }
      return results
    }
    cancelDecoder = { worker.cancel() }
    defer { cancelDecoder = nil }
    do {
      // Synthesis and the next text request run during audio activation.
      // Resolve gain on the actual output before connecting the source.
      if play && !shared {
        try session.setCategory(.playback, mode: .default, policy: .longFormAudio, options: [])
        stamps["categorySet"] = sinceCue()
        try await session.activate()
        activated = sinceCue()
        stamps["activated"] = activated
        try checkStop()
      }
      let boosted = play && !shared && onBuiltInSpeaker
      if boosted {
        for stream in streams { speech_enable_loud_speech(stream.q) }
      }
      #if targetEnvironment(simulator)
        // The simulator's output is discarded by the offline drain.
        if !play { for stream in streams { speech_enable_loud_speech(stream.q) } }
      #endif
      if !play { for stream in streams { speech_hold_for_route(stream.q, false) } }
      let routeObserver = NotificationCenter.default.addObserver(
        forName: AVAudioSession.routeChangeNotification, object: nil, queue: nil
      ) { [weak self] _ in
        guard boosted,
          AVAudioSession.sharedInstance().currentRoute.outputs.map(\.portType) != [
            .builtInSpeaker
          ]
        else { return }
        // Block the next render on the notification thread without waiting for SwiftUI.
        for stream in streams { speech_cancel(stream.q) }
        Task { @MainActor in
          guard let self, self.current.first === streams[0] else { return }
          if !shared { engine?.stop() }
          self.stop()
        }
      }
      defer { NotificationCenter.default.removeObserver(routeObserver) }
      if let engine {
        stamps["engineCreated"] = sinceCue()
        route = session.currentRoute.outputs.map { $0.portType.rawValue }.joined(separator: ",")
        if shared {
          guard engine.isRunning, engine.inputNode.isVoiceProcessingEnabled,
            !engine.inputNode.isVoiceProcessingBypassed,
            let bus, speech_bus_publish(bus.mutableBytes, streams.map(\.data), lead)
          else { throw URLError(.cannotConnectToHost) }
        } else {
          let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
          guard let node = speech_source(streams.map(\.data), format, lead) else {
            throw NSError(
              domain: "Phonon", code: 5,
              userInfo: [NSLocalizedDescriptionKey: "Cannot create audio source"])
          }
          engine.attach(node)
          stamps["nodeAttached"] = sinceCue()
          if #available(watchOS 27, *) {
            try engine.connectNode(node, to: engine.mainMixerNode, format: format)
          } else {
            engine.connect(node, to: engine.mainMixerNode, format: format)
          }
          stamps["connected"] = sinceCue()
          engine.prepare()
          stamps["prepared"] = sinceCue()
          // Start hardware concurrently with synthesis. The source node owns
          // the initial PCM gate and never consumes speech before it is ready.
          try checkStop()
          stamps["startCalled"] = sinceCue()
          if boosted && !onBuiltInSpeaker { throw CancellationError() }
          try engine.start()
        }
        if boosted {
          guard onBuiltInSpeaker else { throw CancellationError() }
          try checkStop()
        }
        for stream in streams { speech_hold_for_route(stream.q, false) }
        route = session.currentRoute.outputs.map { $0.portType.rawValue }.joined(separator: ",")
        start = sinceCue()
        stamps["startReturned"] = start
        latency = session.outputLatency * 1000
        diagnostics = [
          "sessionRateHz": session.sampleRate, "outputLatencyMS": latency,
          "ioBufferMS": session.ioBufferDuration * 1000,
        ]
        onPlaying(route)
        diagnostics?["boosted"] = boosted ? 1 : 0
        diagnostics?["outputVolume"] = Double(session.outputVolume)
      }
      // Bound the pre-roll and tail. Never hold an idle playback session for a listener.
      #if targetEnvironment(simulator)
        // Silent, clocked pulls use the exact same queue and 24 kHz callback
        // as hardware. No AVAudioSession, output device or file is involved.
        let simulate = !play && streams.count == 4
        var turn = SpeechTurn()
        var output = [Float](repeating: 0, count: 480)
        var nextPull = sinceCue()
        if simulate {
          turn.count = 4
          turn.lead = lead
          turn.slots = (streams[0].q, streams[1].q, streams[2].q, streams[3].q)
        }
      #else
        let simulate = false
      #endif
      var idleSince: Double?
      var head = 0
      var announced = false
      while true {
        try checkStop()
        if boosted && !onBuiltInSpeaker { throw CancellationError() }
        if inactiveMS < 0 && WKApplication.shared().applicationState != .active {
          inactiveMS = sinceCue()
        }
        if !announced && queued_frames(streams[0].q) > 0 {
          announced = true
          onFirstPCM()
        }
        if speech_worker_finished(streams[0].q) {
          _ = try await worker.value
          if !play && !simulate { break }
        }
        #if targetEnvironment(simulator)
          if simulate && sinceCue() >= nextPull {
            _ = speech_pull(&turn, mach_absolute_time(), 480, &output)
            nextPull += 20
          }
        #endif
        while head < streams.count {
          let q = streams[head].q
          if !speech_done(q) || read_frames(q) < queued_frames(q) { break }
          head += 1
        }
        if head == streams.count { break }
        if sinceCue() > Double(segmentCount) * 34000 + 2000 {
          throw URLError(.timedOut)
        }
        if engine != nil || simulate {
          if engine?.isRunning == false {
            throw NSError(
              domain: "Audio", code: 2,
              userInfo: [NSLocalizedDescriptionKey: "Audio interrupted · tap Speak"])
          }
          if !speech_committed(streams[head].q) {
            if idleSince == nil { idleSince = head == 0 ? 0 : sinceCue() }
            // Allow a late continuation or final marker over the Watch proxy.
            // Bound the idle graph even if the outstanding HTTP pull stalls.
            let idleLimit = 2000.0
            if sinceCue() - (idleSince ?? 0) > idleLimit {
              throw URLError(.timedOut)
            }
          } else {
            idleSince = nil
          }
        }
        try await Task.sleep(nanoseconds: announced ? 10_000_000 : 2_000_000)
      }
      let results = try await worker.value
      if let engine {
        try await Task.sleep(nanoseconds: UInt64((max(latency, 0) + 150) * 1e6))
        try checkStop()
        diagnostics?["endVolume"] = Double(session.outputVolume)
        if let bus { speech_bus_clear(bus.mutableBytes) }
        if !shared { engine.stop() }
        let source = streams[0].q.pointee
        diagnostics?["sourceCallbacks"] = Double(source.callbacks)
        diagnostics?["sourceMinFrames"] = Double(source.minBlock)
        diagnostics?["sourceMaxFrames"] = Double(source.maxBlock)
        diagnostics?["missingSampleTimes"] = Double(source.missingTimes)
        diagnostics?["sampleDiscontinuities"] = Double(source.discontinuities)
      }
      return results.indices.map { index in
        let q = streams[index].q
        let metrics = results[index]
        let commit = -elapsed_ms(q, cue)
        var stamps = index == 0 ? stamps.mapValues { $0 - commit } : [:]
        stamps["commitFromCue"] = commit
        stamps["peakMiB"] = peak_footprint_mib()
        stamps["inactiveFromCueMS"] = inactiveMS
        stamps["textUptimeMS"] = AVAudioTime.seconds(forHostTime: cue) * 1000 + commit
        stamps["inferenceStart"] = dispatch_ms(q)
        stamps["boundaryGap"] = boundary_ms(q)
        stamps["sessionLoad"] = metrics.load_ms
        stamps["firstAfterLoad"] = metrics.first_ms
        stamps["signalOffset"] = metrics.onset_ms
        let first = ready_ms(q, 0)
        let speed =
          metrics.synthesis_ms > 0 ? 1000 * metrics.audio_seconds / metrics.synthesis_ms : 0
        let summary = String(format: "%.1f× real time", speed)
        var details = String(
          format: "%.2f s audio in %.0f ms\nLoad %.0f ms\nFirst PCM %.0f ms", metrics.audio_seconds,
          metrics.synthesis_ms, metrics.load_ms, first)
        if play {
          details += String(
            format: "\nRender %.0f ms\nGaps %.0f ms", render_ms(q), Double(empty_frames(q)) / 24)
        }
        details += String(format: "\nPeak %.1f MiB", peak_footprint_mib())
        var trace =
          String(
            format:
              "warm=%d firstAfterLoad=%.2f voiceAfterLoad=%.2f onset=%.2f activate=%.2f start=%.2f render=%.2f host=%.2f latency=%.2f end=%.2f gaps=%u samples=%u route=",
            metrics.cached, metrics.first_ms, metrics.voice_ms, metrics.onset_ms,
            stamps["activated"] ?? -1, stamps["startReturned"] ?? -1,
            render_ms(q), host_ms(q), latency, last_ms(q), empty_frames(q), queued_frames(q))
          + route
          + String(format: " inactive=%.2f", inactiveMS)
        trace +=
          "\nchunks "
          + (0..<Int32(chunk_count(q))).map {
            String(format: "%u@%.2f", offset_frames(q, $0), ready_ms(q, $0))
          }.joined(separator: " ")
        stamps["firstPCM"] = first
        stamps["pcmChunks"] = Double(chunk_count(q))
        stamps["lastPCM"] = ready_ms(q, Int32(chunk_count(q)) - 1)
        if play {
          stamps["firstCallback"] = callback_ms(q)
          stamps["firstRender"] = render_ms(q)
          stamps["host"] = host_ms(q)
        }
        var earliest = 0.0
        for i in 0..<Int32(chunk_count(q)) {
          let offsetMS = Double(offset_frames(q, i)) / 24
          earliest = max(earliest, ready_ms(q, i) - offsetMS)
          if stamps["leadReady"] == nil && offset_frames(q, i) < lead {
            let end = i + 1 < Int32(chunk_count(q)) ? offset_frames(q, i + 1) : queued_frames(q)
            if end >= min(lead, queued_frames(q)) {
              stamps["leadReady"] = ready_ms(q, i)
            }
          }
        }
        stamps["earliestContinuous"] = earliest
        return SpeechReport(
          model: models[model], warm: metrics.cached != 0,
          milestonesMS: stamps, pcmMS: first, renderMS: render_ms(q), hostMS: host_ms(q),
          gapsMS: Double(empty_frames(q)) / 24, duration: metrics.audio_seconds,
          generationMS: metrics.synthesis_ms, route: route,
          inputDigest: streams[index].inputDigest,
          audioDiagnostics: index == 0 ? diagnostics : nil,
          summary: summary, details: details, trace: trace)
      }
    } catch {
      for stream in streams { speech_cancel(stream.q) }
      if !shared { engine?.stop() }
      worker.cancel()
      _ = await worker.result
      if let aborted = streams.first(where: { speech_rejected($0.q) }) {
        rejectedAfterFrames = queued_frames(aborted.q)
        interruptedDigest = play ? nil : aborted.inputDigest
      }
      if stopped { throw CancellationError() }
      throw error
    }
  }
}
