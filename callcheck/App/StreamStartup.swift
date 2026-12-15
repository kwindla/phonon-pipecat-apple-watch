/// The input clock starts before the first tap, including graph restarts.
struct StreamCaptureWindow: Sendable {
  static let blocks = 1450
  let began: ContinuousClock.Instant
  var cutoff: ContinuousClock.Instant { began.advanced(by: .milliseconds(119750)) }
  func accepts(at now: ContinuousClock.Instant) -> Bool { now < cutoff }
  func elapsed(at now: ContinuousClock.Instant) -> Int {
    Int(began.duration(to: now) / .milliseconds(1))
  }
}

/// Milliseconds from the same monotonic clock. No restart is permitted
/// once live audio is admitted to the encoder.
struct StreamStartup {
  enum Decision { case wait, restart, arm, abort }
  let began: Int
  private var lastStart: Int
  private var lastChange: Int
  private var restarted = false

  init(at time: Int) {
    began = time
    lastStart = time
    lastChange = time
  }
  mutating func changed(at time: Int) { lastChange = time }
  mutating func next(at now: Int, running: Bool, lastTap: Int?) -> Decision {
    if now - began >= 2400 { return .abort }
    guard now - lastChange >= 320 else { return .wait }
    if !running {
      guard !restarted else { return .abort }
      restarted = true
      lastStart = now
      lastChange = now
      return .restart
    }
    guard now - lastStart >= 600, let lastTap, lastTap > lastChange,
      now - lastTap < 250
    else { return .wait }
    return .arm
  }
}
