import Foundation
import WatchOpus

/// One encoder per stream. Call only from the parent task in sequence order.
final class VoiceEncoder {
  private let handle: OpaquePointer

  init() throws {
    guard let handle = voice_create() else { throw URLError(.cannotDecodeContentData) }
    self.handle = handle
  }

  deinit { opus_encoder_destroy(handle) }

  func syntheticPacket(seed: UInt16, index: Int, packetMS: Int) throws -> Data {
    // Change the tone every packet. Integral cycles per 20 ms maintain phase continuity.
    let bin = 9 + (Int(seed) + 7 * index) % 23
    let pcm = (0..<320).map { sample -> Int16 in
      let phase = Double(bin * sample) * (Double.pi / 160)
      return Int16(8000 * sin(phase))
    }
    return try encode(Array(repeating: pcm, count: packetMS / 20).flatMap { $0 })
  }

  func encode(_ pcm: [Int16]) throws -> Data {
    guard !pcm.isEmpty, pcm.count % 320 == 0 else { throw URLError(.cannotDecodeContentData) }
    var payload = Data(capacity: pcm.count / 8)
    var frame = [UInt8](repeating: 0, count: 40)
    for start in stride(from: 0, to: pcm.count, by: 320) {
      let count = pcm.withUnsafeBufferPointer { buffer in
        opus_encode(handle, buffer.baseAddress!.advanced(by: start), 320, &frame, 40)
      }
      guard count == 40 else {
        throw URLError(.cannotDecodeContentData)
      }
      payload.append(contentsOf: frame)
    }
    return payload
  }
}
