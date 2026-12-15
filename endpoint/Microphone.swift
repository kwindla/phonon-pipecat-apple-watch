#if os(watchOS)
  import AVFAudio
  import Foundation

  enum RecorderError: String, Error {
    case format, capture, overflow, timeout, denied, discontinuity
  }

  // AVAudioEngine supplies the buffers serially. Convert while the tap owns
  // them, then send only independent PCM batches to the inference worker.
  final class Converter: @unchecked Sendable {
    private let converter: AVAudioConverter
    private let sink: EndpointDetector.Events.Continuation
    private var pending = [Int16]()
    private var origin: UInt64?
    private var nextSample: AVAudioFramePosition?
    private var first = true
    private let timestampBatches: Bool
    init(
      _ format: AVAudioFormat, sink: EndpointDetector.Events.Continuation,
      timestampBatches: Bool = false
    ) throws {
      self.timestampBatches = timestampBatches
      guard format.sampleRate > 0, format.channelCount > 0,
        let mono = AVAudioFormat(
          commonFormat: .pcmFormatInt16, sampleRate: 16000,
          channels: 1, interleaved: false),
        let c = AVAudioConverter(from: format, to: mono)
      else { throw RecorderError.format }
      if format.channelCount > 1 { c.downmix = true }
      converter = c
      self.sink = sink
    }
    // The input block is called synchronously inside convert.
    func tap(_ input: AVAudioPCMBuffer, _ time: AVAudioTime) {
      guard input.frameLength > 0 else { return }
      if first {
        if time.isHostTimeValid { origin = time.hostTime }
        first = false
      }
      if time.isSampleTimeValid {
        if let expected = nextSample, time.sampleTime != expected {
          sink.finish(throwing: RecorderError.discontinuity)
          return
        }
        nextSample = time.sampleTime + AVAudioFramePosition(input.frameLength)
      }
      let count = ceil(Double(input.frameLength) * 16000 / input.format.sampleRate)
      guard
        let output = AVAudioPCMBuffer(
          pcmFormat: converter.outputFormat,
          frameCapacity: AVAudioFrameCount(count) + 256)
      else {
        sink.finish(throwing: RecorderError.format)
        return
      }
      var error: NSError?
      var supplied = false
      let status = converter.convert(to: output, error: &error) { _, flag in
        if supplied {
          flag.pointee = .noDataNow
          return nil
        }
        supplied = true
        flag.pointee = .haveData
        return input
      }
      guard status != .error, let data = output.int16ChannelData else {
        sink.finish(throwing: RecorderError.capture)
        return
      }
      // The first output sample precedes this tap by the unconsumed tail.
      // Refresh the anchor for each continuous batch to bound hardware drift.
      var offset = -pending.count
      pending.append(
        contentsOf: UnsafeBufferPointer(start: data[0], count: Int(output.frameLength)))
      while pending.count >= EndpointDetector.batch {
        let batch = Array(pending.prefix(EndpointDetector.batch))
        pending.removeFirst(EndpointDetector.batch)
        var timestamp = origin
        if timestampBatches {
          timestamp = nil
          if time.isHostTimeValid {
            let delta = AVAudioTime.hostTime(forSeconds: Double(abs(offset)) / 16000)
            if offset >= 0 {
              timestamp = time.hostTime + delta
            } else if time.hostTime >= delta {
              timestamp = time.hostTime - delta
            }
          }
          offset += EndpointDetector.batch
        }
        guard case .enqueued = sink.yield(.audio(batch, originHostTime: timestamp)) else {
          sink.finish(throwing: RecorderError.overflow)
          return
        }
      }
    }
  }
#endif
