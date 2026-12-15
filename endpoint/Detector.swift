import Foundation

/// Single-turn, sample-clock endpoint detector. One instance per stream.
/// Submit samples in order from one producer. The audio callback never waits
/// for classification. The caller owns a completed recording until upload.
actor EndpointDetector {
  enum Failure: Error { case stopped, invalidBatch, tooLong, invalidScore }
  enum Phase: String, Codable, Sendable {
    case listening, speaking, evaluating, incomplete, complete, cancelled, failed
  }
  // Complete batches and result notifications share a FIFO. A decision
  // never overtakes audio already submitted by the capture producer.
  enum Event: Sendable {
    case audio([Int16], originHostTime: UInt64? = nil)
    case ready(Int)
  }
  typealias Events = AsyncThrowingStream<Event, Error>
  enum Reason: String, Codable, Sendable { case model, silence }
  struct Turn: Sendable {
    let pcm: [Int16]
    let reason: Reason
    let probability: Float
    let stopSample: Int
  }
  struct Stats: Codable, Sendable {
    var batches = 0, starts = 0, candidates = 0, resumed = 0, held = 0
    var peakVADms = 0.0
    var modelMS: [Double] = []
    var probabilities: [Float] = []
    var stopSamples: [Int] = []
    var candidateBatches: [Int] = []
    var deliveryMS: Double?
  }
  // Transient display data only. These fields never enter a saved receipt.
  struct Check: Sendable {
    let start: UInt64
    var end: UInt64?
    var probability: Float?
  }
  private var lastFrame: Silero.Result?
  private var checks: [Check] = []
  struct Update: Sendable {
    let frame: Silero.Result?
    let checks: [Check]
    let phase: Phase
    let turn: Turn?
    let stats: Stats
  }
  typealias Inference = @Sendable ([Int16]) async throws -> Float
  static let batch = 1280
  static let maximum = 30 * 16000
  private let vad: Silero
  private let infer: Inference
  private let events: Events.Continuation?
  private var readyPending = false
  private var candidateTime: UInt64 = 0
  private var quietNow = false
  private var work: Task<Void, Never>?
  private var phase = Phase.listening
  private var history: [Int16] = []
  private var stats = Stats()
  private var candidateEnd: Int?
  private var score: Float?
  private var speaking = false
  private var error: (any Error)?
  private var ended: Bool { phase == .complete || phase == .cancelled || phase == .failed }

  init(
    events: Events.Continuation? = nil,
    infer: @escaping Inference = { samples in
      try await SmartTurn().evaluate(mono16k: samples).probability
    }
  ) throws {
    vad = try Silero(mode: .pipecat)
    self.infer = infer
    self.events = events
  }

  deinit { work?.cancel() }

  private func terminate(_ next: Phase) {
    work?.cancel()
    work = nil
    candidateEnd = nil
    history.removeAll(keepingCapacity: false)
    vad.reset()
    phase = next
  }

  func cancel() { if !ended { terminate(.cancelled) } }

  #if PUSH_PULL
    // The leading edge is fixed at speech onset. Hold one whole batch for
    // VAD alignment, and freeze progress across every pending pause.
    func stableAudio(from offset: Int) -> [Int16] {
      guard speaking, !ended, candidateEnd == nil else { return [] }
      let received = stats.batches * Self.batch
      let lastPositive = received / 512 * 512 - vad.quietSamples
      let earliestCut = history.count - (received - lastPositive) + 3200
      let end = max(0, min(history.count - Self.batch, earliestCut)) / 320 * 320
      // Keep at least 80 ms per incremental emission even if VAD batches
      // shrink. Only the final flush can be smaller (<=376 records in 30 s).
      return end - offset >= 1280 ? Array(history[offset..<end]) : []
    }
  #endif

  func snapshot() -> Update {
    Update(frame: lastFrame, checks: checks, phase: phase, turn: nil, stats: stats)
  }

  // The Pipecat state transition can occur after only 6 x 32 ms.
  // Cut exactly at 200 ms after the last speech-positive frame, once
  // the VAD has classified the full span. Never count partial frames.
  static func boundary(received: Int, quiet: Int) -> Int? {
    guard quiet >= 3200 else { return nil }
    return received / 512 * 512 - quiet + 3200
  }

  private func startEvaluation(stop: Int) {
    candidateTime = DispatchTime.now().uptimeNanoseconds
    checks.append(Check(start: candidateTime))
    readyPending = false
    stats.candidates += 1
    let id = stats.candidates
    let end = history.count - (stats.batches * Self.batch - stop)
    stats.stopSamples.append(stop)
    stats.candidateBatches.append(stats.batches)
    candidateEnd = end
    phase = .evaluating
    score = nil
    let audio = Array(history.prefix(end).suffix(128_000))
    let run = infer
    work = Task { [weak self] in
      let start = DispatchTime.now().uptimeNanoseconds
      do {
        let p = try await run(audio)
        guard (0...1).contains(p) else { throw Failure.invalidScore }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        await self?.receive(id, p, ms)
      } catch {
        await self?.fail(id, error)
      }
    }
  }

  private func receive(_ id: Int, _ value: Float, _ ms: Double) {
    guard phase == .evaluating, candidateEnd != nil, id == stats.candidates else { return }
    work = nil
    checks[id - 1].end = DispatchTime.now().uptimeNanoseconds
    checks[id - 1].probability = value
    score = value
    stats.modelMS.append(ms)
    stats.probabilities.append(value)
    if value <= 0.5 {
      phase = .incomplete
      stats.held += 1
    } else if events != nil {
      announce(id)
    }
  }

  private func fail(_ id: Int, _ cause: any Error) {
    guard phase == .evaluating, candidateEnd != nil, id == stats.candidates else { return }
    events?.finish(throwing: cause)
    error = cause
    terminate(.failed)
  }

  private func announce(_ id: Int) {
    guard let events, !readyPending else { return }
    switch events.yield(.ready(id)) {
    case .enqueued: readyPending = true
    case .dropped, .terminated: fail(id, Failure.stopped)
    @unknown default: fail(id, Failure.stopped)
    }
  }

  private func finish(_ end: Int, _ p: Float) -> Update {
    stats.deliveryMS = Double(DispatchTime.now().uptimeNanoseconds - candidateTime) / 1e6
    let turn = Turn(
      pcm: Array(history.prefix(end)), reason: p > 0.5 ? .model : .silence,
      probability: p, stopSample: stats.batches * Self.batch - (history.count - end))
    terminate(.complete)
    return Update(frame: lastFrame, checks: checks, phase: .complete, turn: turn, stats: stats)
  }

  func consume(_ event: Event) throws -> Update {
    switch event {
    case .audio(let pcm, _): return try feed(pcm)
    case .ready(let id):
      if let error { throw error }
      guard !ended else { throw Failure.stopped }
      guard id == stats.candidates, readyPending, let end = candidateEnd,
        let p = score, p > 0.5
      else { return snapshot() }
      readyPending = false
      guard quietNow else { return snapshot() }
      return finish(end, p)
    }
  }

  func feed(_ samples: [Int16]) throws -> Update {
    if let error { throw error }
    guard !ended else { throw Failure.stopped }
    guard samples.count == Self.batch else {
      terminate(.failed)
      throw Failure.invalidBatch
    }
    // Bound memory. Never turn a truncated recording into a request.
    guard history.count + samples.count <= Self.maximum else {
      terminate(.failed)
      throw Failure.tooLong
    }
    let start = DispatchTime.now().uptimeNanoseconds
    let row: Silero.Result
    do { row = try vad.process(mono16k: samples[...]) } catch {
      terminate(.failed)
      throw error
    }
    stats.peakVADms = max(
      stats.peakVADms, Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
    lastFrame = row
    quietNow = row.state == .quiet && vad.quietSamples >= 3200
    stats.batches += 1
    history.append(contentsOf: samples)
    if !speaking {
      // Cover attack latency, the 400 ms volume window and soft onsets.
      if history.count > 16000 { history.removeFirst(history.count - 16000) }
      if row.state == .speaking {
        speaking = true
        phase = .speaking
        stats.starts += 1
      }
    } else if row.state == .speaking, candidateEnd != nil {
      // Retain the whole buffer across incomplete pauses. A late
      // callback can never commit the old generation.
      if work != nil {
        checks[stats.candidates - 1].end = DispatchTime.now().uptimeNanoseconds
      }
      work?.cancel()
      work = nil
      candidateEnd = nil
      score = nil
      stats.resumed += 1
      stats.starts += 1
      phase = .speaking
    } else if row.state == .quiet, candidateEnd == nil,
      let stop = Self.boundary(received: stats.batches * Self.batch, quiet: vad.quietSamples)
    {
      startEvaluation(stop: stop)
    } else if let end = candidateEnd, let p = score, row.state == .quiet {
      if p > 0.5 && quietNow {
        if events == nil { return finish(end, p) }
        // A tentative onset may have held an earlier notification.
        announce(stats.candidates)
      } else if p <= 0.5 && history.count - end >= 3 * 16000 + 4480 {
        return finish(end, p)
      }
    }
    return snapshot()
  }
}
