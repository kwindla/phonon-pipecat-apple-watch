import Foundation
import WatchSmartTurn

/// Runs blocking CPU inference off Swift's cooperative pool and the VAD worker.
/// A shared queue bounds scratch memory even across rapid session restarts.
public struct SmartTurn: Sendable {
  public enum Failure: Error { case invalidInput, invalidScore }
  public struct Decision: Sendable {
    public let probability: Float
    public var complete: Bool { probability > 0.5 }
  }
  private static let worker = DispatchQueue(label: "phonon.smart-turn", qos: .userInitiated)
  public init() {}

  public func evaluate(mono16k samples: [Int16]) async throws -> Decision {
    try Task.checkCancellation()
    guard !samples.isEmpty else { throw Failure.invalidInput }
    let score: Float = await withCheckedContinuation { reply in
      Self.worker.async {
        let p = samples.suffix(128_000).withUnsafeBufferPointer {
          phonon_smart_turn($0.baseAddress, $0.count)
        }
        reply.resume(returning: p)
      }
    }
    try Task.checkCancellation()
    guard (0...1).contains(score) else { throw Failure.invalidScore }
    return Decision(probability: score)
  }

  /// Page the model in before capture. This score must never produce a turn.
  public func warmUp() async throws {
    _ = try await evaluate(mono16k: [0])
  }
}
