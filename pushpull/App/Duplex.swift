import AVFAudio
import Foundation
import PhononKit
import WatchKit

// The input tap can deliver stale frames during a voice I/O format change.
// Do not start the converter or establish a sample clock until stable.
private final class StartupTap: @unchecked Sendable {
  private let lock = NSLock()
  private var armed = false
  private var latest: Int?
  var lastTap: Int? { lock.withLock { latest } }
  func arm() { lock.withLock { armed = true } }
  func admit() -> Bool {
    lock.withLock {
      if !armed { latest = Int(stamp()) }
      return armed
    }
  }
}

/// One foreground graph. A tap owns its converter and only delivers independent
/// 80 ms batches. VAD and network work never run on the render thread.
@MainActor final class Duplex {
  typealias Sink = EndpointDetector.Events.Continuation
  private let vad: Silero
  private var graph: AVAudioEngine?
  private var sessionActive = false
  private var tap: Sink?
  private var reader: Task<Void, Never>?
  private var watchdog: Task<Void, Never>?
  private var lastBatch = ContinuousClock.now
  private var starting = false
  private var guardEnd: UInt64?
  private(set) var guardedBatches = 0
  private var full = false
  private var batches = 0
  private var began = stamp()
  private var startup = StreamStartup(at: 0)
  private var changes = 0
  private var restarts = 0
  var stoppedGraph: Bool { graph?.isRunning == false }
  var diagnostics: [String: Int] {
    [
      "micRestarts": restarts, "graphChanges": changes, "micBatches": batches,
      "micElapsedMS": Int(max(0, stamp() - began)),
    ]
  }
  private var destination: Sink?
  private var pending: [([Int16], UInt64?)] = []
  private var monitoring = false
  private var detected = false
  var voicePending: Bool { detected }
  private var origin: UInt64?
  private var onVoice: (() -> Void)?
  private var onFault: ((Conversation.StopCause) -> Void)?
  private(set) var triggeredMS: Double?
  private(set) var monitorBatches = 0
  private var speaker: PhononSpeaker?
  #if targetEnvironment(simulator)
    private var fixture: Task<Void, Never>?
    private var fixtureEnded = false
  #endif

  init() throws { vad = try Silero(mode: .pipecat) }

  func start(_ speaker: PhononSpeaker, onFault: @escaping (Conversation.StopCause) -> Void)
    async throws
  {
    self.speaker = speaker
    self.onFault = onFault
    #if !targetEnvironment(simulator)
      let session = AVAudioSession.sharedInstance()
      try session.setCategory(.playAndRecord, mode: .voiceChat, options: [])
      try session.setActive(true)
      sessionActive = true
      let graph = AVAudioEngine()
      self.graph = graph
      let node = graph.inputNode
      try node.setVoiceProcessingEnabled(true)
      guard node.isVoiceProcessingEnabled, !node.isVoiceProcessingBypassed,
        !AVAudioApplication.shared.isInputMuted
      else { throw RecorderError.format }
      try speaker.attachDuplexOutput(to: graph)
      let (events, input) = EndpointDetector.Events.makeStream(bufferingPolicy: .bufferingOldest(8))
      let gate = StartupTap()
      func attachTap() throws {
        let format = node.outputFormat(forBus: 0)
        let converter = try Converter(format, sink: input, timestampBatches: true)
        node.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, time in
          if buffer.frameLength > 0 && gate.admit() { converter.tap(buffer, time) }
        }
        tap = input
      }
      let center = NotificationCenter.default
      let changed = center.addObserver(
        forName: .AVAudioEngineConfigurationChange,
        object: graph, queue: nil
      ) { [weak self] _ in
        Task { @MainActor [weak self] in
          self?.changes += 1
          self?.startup.changed(at: Int(stamp()))
        }
      }
      let route = center.addObserver(
        forName: AVAudioSession.routeChangeNotification,
        object: session, queue: nil
      ) { [weak self] _ in
        Task { @MainActor [weak self] in self?.startup.changed(at: Int(stamp())) }
      }
      defer {
        center.removeObserver(changed)
        center.removeObserver(route)
      }
      try attachTap()
      graph.prepare()
      try graph.start()
      began = stamp()
      startup = StreamStartup(at: Int(began))
      // Only one restart is permitted,
      // before any microphone samples have been admitted or uploaded.
      settle: while true {
        try await Task.sleep(for: .milliseconds(40))
        try Task.checkCancellation()
        let state = WKApplication.shared().applicationState
        guard state == .active else {
          onFault(state == .background ? .background : .inactive)
          throw CancellationError()
        }
        guard session.category == .playAndRecord, session.mode == .voiceChat,
          node.isVoiceProcessingEnabled, !node.isVoiceProcessingBypassed,
          !AVAudioApplication.shared.isInputMuted
        else {
          onFault(.processingOff)
          throw CancellationError()
        }
        switch startup.next(at: Int(stamp()), running: graph.isRunning, lastTap: gate.lastTap) {
        case .wait: continue
        case .abort:
          onFault(graph.isRunning ? .noInput : .engineStopped)
          throw CancellationError()
        case .arm:
          gate.arm()
          break settle
        case .restart:
          restarts += 1
          node.removeTap(onBus: 0)
          tap = nil
          try attachTap()
          graph.prepare()
          try graph.start()
        }
      }
      lastBatch = .now
      watchdog = Task { [weak self] in
        do {
          while true {
            try await Task.sleep(for: .milliseconds(250))
            guard let self, !Task.isCancelled else { return }
            if !graph.isRunning {
              self.onFault?(.engineStopped)
              return
            }
            let limit = self.batches == 0 ? 3000 : 1200
            if self.lastBatch.duration(to: .now) > .milliseconds(limit) {
              self.onFault?(self.batches == 0 ? .noInput : .tapStalled)
              return
            }
          }
        } catch {}
      }
      reader = Task { [weak self] in
        do {
          for try await event in events {
            guard let self, !Task.isCancelled else { return }
            let state = WKApplication.shared().applicationState
            guard state == .active else {
              self.onFault?(state == .background ? .background : .inactive)
              return
            }
            guard graph.isRunning else {
              self.onFault?(.engineStopped)
              return
            }
            guard node.isVoiceProcessingEnabled else {
              self.onFault?(.processingOff)
              return
            }
            guard !node.isVoiceProcessingBypassed else {
              self.onFault?(.bypassed)
              return
            }
            guard !AVAudioApplication.shared.isInputMuted else {
              self.onFault?(.muted)
              return
            }
            if case .audio(let samples, let anchor) = event {
              self.batches += 1
              self.lastBatch = .now
              try self.accept(samples, at: anchor)
            }
          }
        } catch {
          guard !Task.isCancelled else { return }
          let reason: Conversation.StopCause
          switch error as? RecorderError {
          case .discontinuity: reason = .inputGap
          case .overflow: reason = .inputOverflow
          case .capture, .format: reason = .conversion
          default: reason = .captureLost
          }
          self?.onFault?(reason)
        }
      }
      // Remain in Preparing until the voice I/O tap has delivered a full
      // batch. Never open a speculative request for a dead microphone.
      while batches == 0 { try await Task.sleep(for: .milliseconds(10)) }
      try Task.checkCancellation()
    #endif
  }

  func shutdown() {
    onVoice = nil
    onFault = nil
    watchdog?.cancel()
    watchdog = nil
    reader?.cancel()
    reader = nil
    destination?.finish()
    destination = nil
    if let tap {
      graph?.inputNode.removeTap(onBus: 0)
      tap.finish()
    }
    tap = nil
    graph?.stop()
    speaker?.detachDuplexOutput()
    speaker = nil
    graph = nil
    if sessionActive {
      try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
    sessionActive = false
    pending.removeAll()
    #if targetEnvironment(simulator)
      fixture?.cancel()
      fixture = nil
    #endif
  }

  func listen(_ sink: Sink) throws {
    monitoring = false
    onVoice = nil
    destination = sink
    origin = pending.first?.1
    for (samples, _) in pending { try send(samples, to: sink) }
    if full {
      // Deliver exactly one bounded window. The detector can still accept
      // a turn within it even after a slow acknowledgement.
      destination = nil
      sink.finish(throwing: RecorderError.timeout)
      full = false
    }
    pending.removeAll(keepingCapacity: true)
    triggeredMS = nil
    detected = false
  }

  func detachInput() { destination = nil }

  func accepted(allowNext: Bool) {
    // Monitor locally while awaiting the first text as well. A new utterance
    // here can supersede the old answer before its first sample plays.
    vad.reset()
    starting = false
    guardEnd = nil
    guardedBatches = 0
    monitoring = allowNext
    monitorBatches = 0
    destination = nil
    origin = nil
    #if targetEnvironment(simulator)
      fixtureEnded = false
      fixture?.cancel()
      fixture = nil
    #endif
  }

  func monitor(onVoice: @escaping () -> Void) {
    self.onVoice = onVoice
    if detected { fire() }
  }

  private func fire() {
    guard let callback = onVoice else { return }
    onVoice = nil
    triggeredMS = stamp()
    callback()
  }

  func replyFinished(interrupted: Bool) {
    onVoice = nil
    if !interrupted {
      triggeredMS = nil
      // Discard idle playback samples. Preserve a real onset through the
      // output-latency drain or the played acknowledgement.
      if !starting && !detected {
        vad.reset()
        pending.removeAll(keepingCapacity: true)
      }
    }
  }

  private func send(_ pcm: [Int16], to sink: Sink) throws {
    guard case .enqueued = sink.yield(.audio(pcm, originHostTime: origin)) else {
      throw RecorderError.overflow
    }
  }

  private func accept(_ samples: [Int16], at time: UInt64?) throws {
    if let destination {
      if origin == nil { origin = time }
      try send(samples, to: destination)
    } else if monitoring {
      // Compare capture time with first playout, not decoder or network
      // time. Suppress any batch overlapping the 500 ms AEC settling period.
      // Do not seed the replacement utterance or VAD with startup echo.
      if !detected {
        if guardEnd == nil, let began = speaker?.firstPlayoutHost {
          guardEnd = began + AVAudioTime.hostTime(forSeconds: 0.5)
          pending.removeAll(keepingCapacity: true)
          starting = false
          vad.reset()
        }
        if let guardEnd {
          let captured = time ?? (mach_absolute_time() - AVAudioTime.hostTime(forSeconds: 0.08))
          if captured < guardEnd {
            guardedBatches += 1
            return
          }
        }
      }
      guard pending.count < EndpointDetector.maximum / EndpointDetector.batch else {
        full = true
        monitoring = false
        return
      }
      pending.append((samples, time))
      if !detected {
        // Keep a bounded local pre-roll. No playback-time upload. Freeze the
        // first word and queue new batches until the old turn is retired.
        if pending.count > 16 { pending.removeFirst() }
        monitorBatches += 1
        let state = try vad.process(mono16k: samples[...]).state
        starting = state == .starting
        if state == .speaking {
          detected = true
          fire()
        }
      }
    }
  }

  #if targetEnvironment(simulator)
    // Real microphone and speaker stay off. Feed the same monitor and FIFO
    // from the next prerecorded question while Phonon is still draining.
    func simulate(_ data: Data, duringPlayback: Bool = false) {
      if fixtureEnded {
        destination?.finish(throwing: RecorderError.timeout)
        return
      }
      guard fixture == nil else { return }
      guard !data.isEmpty, data.count.isMultiple(of: 2560) else {
        onFault?(.captureLost)
        return
      }
      let pcm = data.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
      fixture = Task { [weak self] in
        do {
          if duringPlayback {
            // Feed 480 ms of synthetic speech at playout onset. None may
            // trigger VAD or leak into the next utterance. Then speak normally.
            while self?.speaker?.firstPlayoutHost == nil {
              try await Task.sleep(for: .milliseconds(5))
            }
            guard let start = self?.speaker?.firstPlayoutHost, pcm.count >= 20480 else {
              throw RecorderError.format
            }
            for i in 0..<6 {
              try await Task.sleep(for: .milliseconds(80))
              let base = (10 + i) * 1280
              try self?.accept(
                Array(pcm[base..<base + 1280]),
                at: start + AVAudioTime.hostTime(forSeconds: Double(i) * 0.08))
            }
            try await Task.sleep(for: .milliseconds(40))
          }
          let anchor = mach_absolute_time()
          let clock = ContinuousClock()
          let begin = clock.now
          for i in stride(from: 0, to: pcm.count, by: 1280) {
            try await clock.sleep(until: begin.advanced(by: .milliseconds((i + 1280) / 16)))
            try Task.checkCancellation()
            guard let self, i + 1280 <= pcm.count else { throw RecorderError.format }
            try self.accept(
              Array(pcm[i..<i + 1280]),
              at: anchor + AVAudioTime.hostTime(forSeconds: Double(i) / 16000))
          }
          self?.fixtureEnded = true
          self?.fixture = nil
          self?.destination?.finish(throwing: RecorderError.timeout)
        } catch { if !Task.isCancelled { self?.onFault?(.captureLost) } }
      }
    }
  #endif
}
