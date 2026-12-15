import WatchSilero

/// Keep this non-Sendable object on the capture worker for one stream.
/// Never share it with the Smart Turn worker or invoke it on a real-time tap.
public final class Silero {
    public enum Mode { case raw, pipecat }
    public enum State: String, Codable, Sendable { case quiet, starting, speaking, stopping }
    public enum Failure: Error { case allocation, frameSize, inference }
    public struct Result: Codable, Sendable {
        public let scores: [Float]
        public let state: State?
        public let resets: UInt32
        public let volume: Double
    }

    public let frameSize: Int
    private let handle: OpaquePointer
    public init(mode: Mode) throws {
        frameSize = mode == .raw ? 512 : 1280
        guard let handle = phonon_vad_create(mode == .pipecat) else { throw Failure.allocation }
        self.handle = handle
    }
    deinit { phonon_vad_destroy(handle) }

    public var quietSamples: Int { Int(phonon_vad_quiet_samples(handle)) }

    public func reset() { phonon_vad_reset(handle) }

    /// Exactly one 32 ms raw frame or one 80 ms Pipecat batch, oldest sample first.
    public func process(mono16k samples: ArraySlice<Int16>) throws -> Result {
        guard samples.count == frameSize else { throw Failure.frameSize }
        var row = PhononVADResult()
        let ok = samples.withUnsafeBufferPointer {
            phonon_vad_process(handle, $0.baseAddress, $0.count, &row)
        }
        guard ok, (1...3).contains(row.count), row.state < 4 else { throw Failure.inference }
        let state: State? = frameSize == 512 ? nil :
            [State.quiet, .starting, .speaking, .stopping][Int(row.state)]
        let scores = [row.scores.0, row.scores.1, row.scores.2]
        return Result(scores: Array(scores.prefix(Int(row.count))), state: state,
                      resets: row.resets, volume: row.volume)
    }
}
