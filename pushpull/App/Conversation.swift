import AVFAudio
import PhononKit
import SwiftUI
import WatchKit

@MainActor final class Conversation: ObservableObject {
  @Published var trace = EndpointTrace()
  @Published var status = "Ready"
  @Published var number = 0
  @Published var listening = false
  @Published var active = false
  @Published var available = false
  @Published var responseMS: Int?
  var recognizer: String { config?.nemotron == true ? "Nemotron" : "Gradium" }
  private var config: Launch?
  private var task: Task<Void, Never>?
  private var engine: AVAudioEngine?
  private var recordingSession = false
  private let speaker = PhononSpeaker()
  private var duplex: Duplex?
  private var cutReply = false
  @Published var handsFree = false
  private var loaded = false
  private var draining = false

  enum StopCause: Int {
    case button = 1
    case inactive, background, interruption, mediaReset, routeLost, cancelled, captureLost
    case engineStopped, noInput, tapStalled, processingOff, bypassed, muted, inputGap,
      inputOverflow, conversion
    var label: String {
      switch self {
      case .button: return "Ended"
      case .inactive: return "Watch inactive"
      case .background: return "App in background"
      case .interruption: return "Audio interrupted"
      case .mediaReset: return "Audio service reset"
      case .routeLost: return "Audio route lost"
      case .cancelled: return "Task cancelled"
      case .captureLost: return "Mic interrupted"
      case .engineStopped: return "Audio engine stopped"
      case .noInput: return "No mic input"
      case .tapStalled: return "Mic stalled"
      case .processingOff: return "Voice processing off"
      case .bypassed: return "Voice bypassed"
      case .muted: return "Mic muted"
      case .inputGap: return "Mic timing gap"
      case .inputOverflow: return "Mic queue full"
      case .conversion: return "Mic conversion failed"
      }
    }
  }
  private var firstStop: StopCause?
  private var micStats: [String: Int]?

  func sceneChanged(_ phase: ScenePhase) {
    if phase == .background || (phase == .inactive && (duplex != nil || (number > 0 && !draining)))
    {
      stop(phase == .background ? .background : .inactive)
    }
  }

  func prepare() {
    guard !loaded else { return }
    loaded = true
    do {
      config = try Launch.load()
      handsFree = config?.duplex == true
      available = true
      #if targetEnvironment(simulator)
        start()
      #endif
    } catch { status = "Launch from Mac" }
  }

  private func closeInput() {
    if let duplex { micStats = duplex.diagnostics }
    duplex?.shutdown()
    duplex = nil
    if let engine {
      engine.inputNode.removeTap(onBus: 0)
      engine.stop()
      self.engine = nil
    }
    if recordingSession {
      try? AVAudioSession.sharedInstance().setActive(false)
      recordingSession = false
    }
    listening = false
  }

  func stop(_ cause: StopCause) {
    guard active, firstStop == nil else { return }
    #if !targetEnvironment(simulator)
      let state = WKApplication.shared().applicationState
      if cause.rawValue >= StopCause.captureLost.rawValue && state != .active {
        firstStop = state == .background ? .background : .inactive
      } else {
        firstStop = cause
      }
    #else
      firstStop = cause
    #endif
    task?.cancel()
    closeInput()
    speaker.stop()
    status = "Ending"
  }

  private func foreground(allowInactive: Bool = false) throws {
    try Task.checkCancellation()
    #if !targetEnvironment(simulator)
      let state = WKApplication.shared().applicationState
      guard state == .active || (duplex == nil && allowInactive && state == .inactive) else {
        if firstStop == nil { firstStop = state == .background ? .background : .inactive }
        throw CancellationError()
      }
    #endif
  }

  func start() {
    guard available, !active, task == nil, var pairing = config else { return }
    number = 0
    responseMS = nil
    micStats = nil
    trace = EndpointTrace()
    cutReply = false
    let repeated = pairing.sessions != nil
    let serial = (pairing.serial ?? 0) + 1
    pairing.serial = serial
    #if targetEnvironment(simulator)
      if serial > 1 { pairing.fault = nil }
    #endif
    firstStop = nil
    available = false
    config = repeated ? pairing : nil
    active = true
    status = "Preparing"
    task = Task {
      var result = 0
      var link: Link?
      defer {
        closeInput()
        task = nil
        active = false
        available = repeated
        #if targetEnvironment(simulator)
          if serial < (pairing.sessions ?? 0), result == 0 || (result == 1 && firstStop == .button)
          {
            start()
          }
        #endif
      }
      do {
        let launch: Launch
        if repeated {
          #if !targetEnvironment(simulator)
            try WatchPairing.replace(pairing)
          #endif
          status = "Connecting"
          try foreground()
          let control = try Link(pairing)
          launch = try await control.startConversation(pairing, serial: serial)
          status = "Preparing"
        } else {
          launch = pairing
        }
        let client = try Link(launch)
        link = client
        try Task.checkCancellation()
        #if !targetEnvironment(simulator)
          guard await AVAudioApplication.requestRecordPermission() else {
            throw RecorderError.denied
          }
          // Allow a dismissed permission sheet to return the scene to active.
          for _ in 0..<20 {
            if WKApplication.shared().applicationState != .inactive { break }
            try await Task.sleep(for: .milliseconds(50))
          }
        #endif
        try foreground()
        try await SmartTurn().warmUp()
        try await speaker.prepare()
        try foreground()
        if handsFree {
          let input = try Duplex()
          duplex = input
          try await input.start(speaker) { [weak owner = self] cause in owner?.stop(cause) }
        }
        while launch.turns == 0 || number < launch.turns {
          try foreground()
          number += 1
          try await exchange(client, launch)
        }
        status = "Complete"
      } catch {
        if firstStop == nil && duplex?.stoppedGraph == true && number > 0 {
          firstStop = .engineStopped
        }
        if firstStop != nil || Task.isCancelled || error is CancellationError {
          result = 1
          if firstStop == nil { firstStop = .cancelled }
          status = firstStop?.label ?? "Ended"
        } else if let e = error as? RecorderError {
          result = e == .timeout ? 2 : 3
          switch e {
          case .denied: status = "Mic permission needed"
          case .timeout: status = "Listening timed out"
          default: status = "Audio interrupted"
          }
        } else {
          result = status == "Thinking" ? 4 : status == "Speaking" ? 5 : 6
          if let detail = await link?.failure {
            if let code = detail["http"], code >= 300 {
              status = "HTTP \(code) · Turn \(number)"
            } else if let code = detail["urlError"], detail["stage"] == 2 {
              status = "Network \(code)"
            } else {
              status = "Link error · Turn \(number)"
            }
          } else {
            status = status == "Connecting" ? "Check Mac connection" : "Stopped · " + status
          }
        }
      }
      closeInput()
      active = false
      if let link {
        let n = number
        let cause = result == 1 ? firstStop?.rawValue : nil
        let mic = handsFree && result == 1 ? micStats : nil
        await Task.detached { [result] in
          await link.end(n, result: result, stopCause: cause, mic: mic)
        }
        .value
      }

    }
  }

  private func record(
    _ launch: Launch, mode: Transport, upload: URLSessionUploadTask?, worker: Task<Void, Error>,
    encoder: AsyncStream<[Int16]>.Continuation, _ stats: inout [String: Double]
  ) async throws -> (
    EndpointDetector.Turn, Double
  ) {
    trace = EndpointTrace()
    responseMS = nil
    let (events, sink) = EndpointDetector.Events.makeStream(
      bufferingPolicy: .bufferingOldest(duplex == nil ? 6 : 380))
    let detector = try EndpointDetector(events: sink)
    var producer: Task<Void, Never>?
    let timer = Task {
      do {
        try await Task.sleep(for: .seconds(30))
        duplex?.detachInput()
        sink.finish(throwing: RecorderError.timeout)
      } catch {}
    }
    defer {
      producer?.cancel()
      timer.cancel()
      sink.finish()
      if let duplex {
        duplex.accepted(allowNext: launch.turns == 0 || number < launch.turns)
        listening = false
      } else {
        closeInput()
      }
    }
    try foreground()
    if let duplex {
      try duplex.listen(sink)
      #if targetEnvironment(simulator)
        duplex.simulate(launch.fixtures[(number - 1) % launch.fixtures.count])
        if launch.fault == "inactive-input" || launch.fault == "cancel-input" {
          producer = Task {
            do {
              try await Task.sleep(for: .milliseconds(800))
              if launch.fault == "inactive-input" {
                sceneChanged(.inactive)
                stop(.interruption)
              } else {
                stop(.button)
              }
            } catch {}
          }
        }
      #endif
    } else {
      #if targetEnvironment(simulator)
        let data = launch.fixtures[(number - 1) % launch.fixtures.count]
        guard data.count.isMultiple(of: 2560) else { throw RecorderError.format }
        let samples = data.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
        let clock = ContinuousClock()
        let start = clock.now
        let anchor = mach_absolute_time()
        producer = Task {
          for n in stride(from: 0, to: samples.count, by: 1280) {
            do {
              try await clock.sleep(until: start.advanced(by: .milliseconds((n + 1280) / 16)))
            } catch { return }
            if launch.fault == "inactive-input" && n == 12800 {
              sceneChanged(.inactive)
              stop(.interruption)  // a later notification must not replace the first cause
              return
            }
            if launch.fault == "cancel-input" && n == 12800 {
              stop(.button)
              return
            }
            guard
              case .enqueued = sink.yield(
                .audio(Array(samples[n..<n + 1280]), originHostTime: anchor))
            else {
              sink.finish(throwing: RecorderError.overflow)
              return
            }
          }
          sink.finish(throwing: RecorderError.timeout)
        }
      #else
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.record, mode: .default)
        try session.setActive(true)
        recordingSession = true
        let input = AVAudioEngine()
        let node = input.inputNode
        let format = node.outputFormat(forBus: 0)
        let converter = try Converter(format, sink: sink)
        node.installTap(onBus: 0, bufferSize: 1024, format: format, block: converter.tap)
        engine = input
        try input.start()
      #endif
    }
    var submitted = 0
    listening = true
    status = "Listening"
    var origin: UInt64?
    for try await event in events {
      try Task.checkCancellation()
      if let upload, upload.state == .completed || upload.response != nil {
        // No final response is valid before the local decision and commit.
        throw upload.error ?? URLError(.badServerResponse)
      }
      if case .audio(_, let anchor) = event { origin = anchor }
      let update = try await detector.consume(event)
      try Task.checkCancellation()
      let now = mach_absolute_time()
      let seconds = origin.flatMap { now > $0 ? AVAudioTime.seconds(forHostTime: now - $0) : nil }
      trace.observe(event, update, elapsed: seconds, now: DispatchTime.now().uptimeNanoseconds)
      if let turn = update.turn {
        let decision = AVAudioTime.seconds(forHostTime: now) * 1000
        if let seconds {
          let ms = (seconds - Double(turn.stopSample - 3200) / 16000) * 1000
          if ms >= 0 && ms < 31000 {
            stats["endpointMS"] = ms
          }
        }
        stats["held"] = Double(update.stats.held)
        stats["resumed"] = Double(update.stats.resumed)
        stats["fallback"] = turn.reason == .silence ? 1 : 0
        stats["modelMS"] = update.stats.modelMS.last
        stats["detectorDeliveryMS"] = update.stats.deliveryMS
        return (turn, decision)
      }
      if mode != .baseline, update.phase == .speaking {
        let stable = await detector.stableAudio(from: submitted)
        if !stable.isEmpty {
          switch encoder.yield(stable) {
          case .enqueued: break
          case .terminated:
            try await worker.value
            throw CancellationError()
          default: throw RecorderError.overflow
          }
          submitted += stable.count
        }
      }
      let next: String
      switch update.phase {
      case .evaluating: next = "Checking pause"
      case .incomplete: next = "Still listening"
      case .speaking: next = "Speech detected"
      default: next = "Listening"
      }
      if status != next { status = next }
    }
    throw CancellationError()
  }

  private func exchange(_ link: Link, _ launch: Launch) async throws {
    var stats = [String: Double]()
    let mode = (launch.transport ?? .baseline).selected(number)
    if let input = duplex {
      stats["duplex"] = 1
      if let triggered = input.triggeredMS {
        stats["speechToListenMS"] = stamp() - triggered
      }
      #if !targetEnvironment(simulator)
        stats["voiceProcessing"] = 1
      #endif
    }
    let upload = try await link.begin(mode, turn: number)
    let (samples, sink) = AsyncStream<[Int16]>.makeStream(
      bufferingPolicy: .bufferingOldest(duplex == nil ? 16 : 380))
    let worker = Task.detached(priority: .userInitiated) {
      defer { sink.finish() }
      for await batch in samples { try await link.encode(batch) }
    }
    defer {
      sink.finish()
      worker.cancel()
    }
    let turn: EndpointDetector.Turn
    let decision: Double
    do {
      (turn, decision) = try await record(
        launch, mode: mode, upload: upload, worker: worker, encoder: sink, &stats)
    } catch {
      if upload != nil, error is URLError { await link.uploadFailed(error) }
      throw error
    }
    if duplex == nil {
      stats["micCloseMS"] = stamp() - decision
    } else {
      stats["inputHandoffMS"] = stamp() - decision
    }
    sink.finish()
    try foreground()
    status = "Sending"
    let encodeStart = stamp()
    let data: Data?
    if mode == .baseline {
      data = try await compress(turn.pcm)
    } else {
      try await worker.value
      data = try await link.finalize(turn.pcm)
    }
    stats["encodeMS"] = stamp() - encodeStart
    try foreground()
    status = "Thinking"
    let sent = stamp()
    #if targetEnvironment(simulator)
      let earlySpeech = launch.interruptBeforeReply == true && launch.interruptAt == number
      if earlySpeech {
        duplex?.simulate(launch.fixtures[number % launch.fixtures.count])
      }
      let stopWaiting = Task {
        guard launch.fault == "cancel-wait" else { return }
        do {
          try await Task.sleep(for: .milliseconds(60))
          stop(.button)
        } catch {}
      }
      defer { stopWaiting.cancel() }
    #endif
    let first = try await link.exchange(
      Message(op: "push", turn: number, samples: turn.pcm.count, audio: data))
    #if targetEnvironment(simulator)
      // Simulate a delayed first response while the local monitor processes speech.
      if earlySpeech { try await Task.sleep(for: .milliseconds(1250)) }
    #endif
    stats["firstReplyMS"] = stamp() - sent
    stats.merge(await link.telemetry) { _, new in new }
    try foreground()
    let sentences = Sentences(link, turn: number, first: first)
    // An inactive screen may still drain speech. Never reopen the mic
    // without the next loop's strict active-state check.
    draining = true
    defer { draining = false }
    status = "Speaking"
    #if targetEnvironment(simulator)
      let play = false
    #else
      let play = true
    #endif
    // The estimated speech end precedes the decision by endpointMS, including
    // all 200 ms of real trailing quiet. Never substitute a network timestamp.
    let speechEndMS = stats["endpointMS"].map { decision - $0 }
    var notice: Double?
    cutReply = false
    let replyStart = stamp()
    // Do not discard the replacement utterance at a finite test limit.
    let canInterrupt = launch.turns == 0 || number < launch.turns
    var continuation: Task<Bool, Error>?
    defer { continuation?.cancel() }
    duplex?.monitor { [weak self] in
      guard let self, canInterrupt, self.active, self.firstStop == nil, !self.speaker.outputConsumed
      else { return }
      self.cutReply = true
      continuation?.cancel()
      self.speaker.stop()
      self.status = "Speech detected"
      self.listening = true
    }
    #if targetEnvironment(simulator)
      if launch.interruptAt == number && !earlySpeech {
        duplex?.simulate(launch.fixtures[number % launch.fixtures.count], duringPlayback: true)
      }
    #endif
    var reports: [SpeechReport] = []
    do {
      if cutReply { throw CancellationError() }
      while true {
        let base = reports.count
        let group = try await speaker.speakStream(
          play: play, nextSegment: { index in try await sentences.fetch(base + index) },
          onFirstPCM: {
            guard base == 0 else { return }
            notice = stamp()
            if let start = speechEndMS, let first = self.speaker.firstPCMHostMS, first >= start {
              self.responseMS = Int((first - start).rounded())
            }
            #if targetEnvironment(simulator)
              if launch.fault == "cancel-reply" { self.stop(.button) }
            #endif
          })
        reports.append(contentsOf: group)
        if cutReply { throw CancellationError() }
        if group.count < 4 { break }
        if canInterrupt && duplex?.voicePending == true {
          cutReply = true
          throw CancellationError()
        }
        let pull = Task { try await sentences.advance() }
        continuation = pull
        let more = try await withTaskCancellationHandler {
          try await pull.value
        } onCancel: {
          pull.cancel()
        }
        continuation = nil
        guard more else { break }
        try foreground(allowInactive: true)
        if cutReply || (canInterrupt && duplex?.voicePending == true) {
          cutReply = true
          throw CancellationError()
        }
      }
      // Success and interruption are mutually exclusive, including the
      // last main-actor hop back from the decoder.
      if cutReply { throw CancellationError() }
    } catch is CancellationError where cutReply && !Task.isCancelled && firstStop == nil {
      guard let input = duplex, let triggered = input.triggeredMS else { throw CancellationError() }
      try foreground()
      input.replyFinished(interrupted: true)
      let measurements = [
        "speechAtMS": max(0, triggered - replyStart),
        "stopWorkMS": max(0, stamp() - triggered),
        "monitorBatches": Double(input.monitorBatches),
        "guardedBatches": Double(input.guardedBatches),
      ]
      let ack = try await link.exchange(
        Message(op: "interrupt", turn: number, metrics: measurements))
      guard ack.last, ack.text == nil else { throw URLError(.badServerResponse) }
      #if targetEnvironment(simulator)
        if mode != .baseline { try await link.verifyOpus(turn.pcm) }
      #endif
      return
    }
    duplex?.replyFinished(interrupted: false)
    if let input = duplex {
      stats["monitorBatches"] = Double(input.monitorBatches)
      stats["guardedBatches"] = Double(input.guardedBatches)
    }
    try foreground(allowInactive: true)
    let digests = try await sentences.verified(reports.map(\.inputDigest))
    guard let firstReport = reports.first, firstReport.pcmMS >= 0,
      let finished = await sentences.finished,
      let commit = firstReport.milestonesMS["textUptimeMS"]
    else { throw URLError(.badServerResponse) }
    stats["pcmMS"] = firstReport.pcmMS
    stats["firstSegmentChunks"] = firstReport.milestonesMS["pcmChunks"]
    if let last = firstReport.milestonesMS["lastPCM"] {
      stats["firstSegmentEndPCMFromDecisionMS"] = commit + last - decision
    }
    if let activation = firstReport.milestonesMS["activated"] {
      stats["activationFromDecisionMS"] = commit + activation - decision
    }
    stats["engineStartMS"] = firstReport.milestonesMS["startReturned"]
    stats["firstPCMFromDecisionMS"] = commit + firstReport.pcmMS - decision
    stats["displayedResponseMS"] = responseMS.map { Double($0) }
    stats["firstPCMNoticeMS"] = notice.map { $0 - decision }
    stats["pullMS"] = await sentences.pullMS
    stats["replyCompleteMS"] = finished - decision
    stats["durationMS"] = reports.reduce(0) { $0 + $1.duration * 1000 }
    stats["peakMiB"] = firstReport.milestonesMS["peakMiB"]
    guard reports.allSatisfy({ $0.renderMS >= 0 && $0.duration > 0 }) else {
      throw URLError(.zeroByteResource)
    }
    stats["boundaryMS"] = reports.reduce(0) { $0 + ($1.milestonesMS["boundaryGap"] ?? 0) }
    stats["gapsMS"] = reports.reduce(0) { $0 + $1.gapsMS }
    #if targetEnvironment(simulator)
      stats["offlineRenderMS"] = firstReport.renderMS
      stats["offlineFromDecisionMS"] = commit + firstReport.renderMS - decision
    #else
      for field in ["outputVolume", "endVolume", "boosted"] {
        stats[field] = firstReport.audioDiagnostics?[field]
      }
      stats["outputLatencyMS"] = firstReport.audioDiagnostics?["outputLatencyMS"]
      stats["renderMS"] = firstReport.renderMS
      stats["renderFromDecisionMS"] = commit + firstReport.renderMS - decision
    #endif
    try foreground(allowInactive: true)
    // Omit unavailable optional diagnostics. Required timings remain
    // mandatory on the Mac even if the platform reports an invalid value.
    stats = stats.filter { $0.value.isFinite && (0..<1e7).contains($0.value) }
    status = "Finishing"
    #if targetEnvironment(simulator)
      if mode != .baseline { try await link.verifyOpus(turn.pcm) }
    #endif
    _ = try await link.exchange(
      Message(op: "played", turn: number, digests: digests, metrics: stats))
  }
}
