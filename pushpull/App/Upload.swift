import CryptoKit
import Foundation

enum Transport: String, Codable {
  case baseline, warm, stream, compare
  func selected(_ turn: Int) -> Transport {
    guard self == .compare else { return self }
    // Repeating the triplet pairs each mode with both alternating fixtures.
    return [Transport.baseline, .warm, .stream][(turn - 1) % 3]
  }
  var code: Double { self == .baseline ? 0 : self == .warm ? 1 : 2 }
}

// Delegate callbacks run on the serial URLSession delegate queue. Only the
// numeric snapshot crosses queues. Never retain a transaction URL in receipts.
final class Transfer: NSObject, URLSessionDataDelegate, @unchecked Sendable {
  private let lock = NSLock()
  private var metrics = [String: Double]()
  var snapshot: [String: Double] { lock.withLock { metrics } }
  private var input: InputStream?
  private var packet = Data()
  typealias Response = (Data, URLResponse)
  private let channel = AsyncThrowingStream<Response, Error>.makeStream()
  init(input: InputStream? = nil) { self.input = input }

  func response(for task: URLSessionTask) async throws -> Response {
    try await withTaskCancellationHandler {
      var it = channel.stream.makeAsyncIterator()
      guard let reply = try await it.next() else { throw CancellationError() }
      return reply
    } onCancel: {
      task.cancel()
    }
  }

  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
    completionHandler: @escaping (URLRequest?) -> Void
  ) {
    completionHandler(nil)
  }

  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    needNewBodyStream completionHandler: @escaping (InputStream?) -> Void
  ) {
    let source = input
    input = nil  // no retries, including after redirects or authentication
    completionHandler(source)
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
    let result = channel.continuation
    guard packet.count + data.count <= 4096 else {
      result.finish(throwing: URLError(.dataLengthExceedsMaximum))
      dataTask.cancel()
      return
    }
    packet.append(data)
  }

  func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
    let result = channel.continuation
    if let error {
      result.finish(throwing: error)
    } else if let response = task.response {
      result.yield((packet, response))
      result.finish()
    } else {
      result.finish(throwing: URLError(.badServerResponse))
    }
  }

  func urlSession(
    _ session: URLSession, task: URLSessionTask, didFinishCollecting report: URLSessionTaskMetrics
  ) {
    guard let t = report.transactionMetrics.last else { return }
    var m: [String: Double] = [
      "netMetrics": 1, "netTransactions": Double(report.transactionMetrics.count),
      "netProtocol": ["h2": 2, "h3": 3, "http/1.1": 1][t.networkProtocolName ?? ""] ?? 0,
      "netReused": t.isReusedConnection ? 1 : 0, "netProxy": t.isProxyConnection ? 1 : 0,
      "netCellular": t.isCellular ? 1 : 0,
    ]
    func duration(_ key: String, _ a: Date?, _ b: Date?) {
      if let a, let b, b >= a, b.timeIntervalSince(a) < 100 {
        m[key] = b.timeIntervalSince(a) * 1000
      }
    }
    duration("netDNSMS", t.domainLookupStartDate, t.domainLookupEndDate)
    duration("netConnectMS", t.connectStartDate, t.connectEndDate)
    duration("netTLSMS", t.secureConnectionStartDate, t.secureConnectionEndDate)
    duration("netStartMS", t.fetchStartDate, t.requestStartDate)
    duration("netRequestMS", t.requestStartDate, t.requestEndDate)
    duration("netWaitMS", t.requestEndDate, t.responseStartDate)
    duration("netReceiveMS", t.responseStartDate, t.responseEndDate)
    duration("netDurationMS", t.fetchStartDate, t.responseEndDate)
    lock.withLock { metrics = m }
  }
}

// The Link actor is the only writer. The bounded pipe is larger than the
// maximum legal wire body, so a stalled network cannot block encoding.
final class Upload {
  let token: Data
  let secret = SymmetricKey(size: .bits256)
  let task: URLSessionUploadTask
  let delegate: Transfer
  private let output: OutputStream
  private(set) var chunks = 0
  private(set) var bytes = 0

  init(session: URLSession, url: URL, header: Data, timeout: TimeInterval) throws {
    var read: InputStream?
    var write: OutputStream?
    Stream.getBoundStreams(withBufferSize: 131072, inputStream: &read, outputStream: &write)
    guard let read, let write else { throw URLError(.cannotCreateFile) }
    output = write
    token = header.prefix(12)
    delegate = Transfer(input: read)
    var request = URLRequest(url: url)
    request.httpMethod = "POST"
    request.setValue("application/vnd.phonon.stream", forHTTPHeaderField: "Content-Type")
    request.timeoutInterval = timeout
    task = session.uploadTask(withStreamedRequest: request)
    task.delegate = delegate
    output.open()
    do { try writeRecord(header) } catch {
      cancel()
      throw error
    }
    task.resume()
  }

  private func writeRecord(_ block: Data, final: Bool = false) throws {
    try Task.checkCancellation()
    guard (28...4096).contains(block.count), bytes + 2 + block.count <= 90000 else {
      throw URLError(.dataLengthExceedsMaximum)
    }
    let header = block.count | (final ? 0x8000 : 0)
    let frame = Data([UInt8(header >> 8), UInt8(header & 255)]) + block
    guard output.hasSpaceAvailable else { throw task.error ?? URLError(.networkConnectionLost) }
    let n = frame.withUnsafeBytes {
      output.write($0.bindMemory(to: UInt8.self).baseAddress!, maxLength: frame.count)
    }
    guard n == frame.count else { throw task.error ?? URLError(.networkConnectionLost) }
    bytes += n
  }

  func append(_ bytes: Data, context: Data) throws {
    guard chunks < 400 else { throw URLError(.dataLengthExceedsMaximum) }
    let aad = context + Data("/frame/".utf8) + token + Data(String(chunks).utf8)
    guard let sealed = try AES.GCM.seal(bytes, using: secret, authenticating: aad).combined else {
      throw URLError(.cannotDecodeContentData)
    }
    try writeRecord(sealed)
    chunks += 1
  }

  func commit(_ commit: Data) throws {
    do {
      try writeRecord(commit, final: true)
    } catch {
      if !Task.isCancelled, task.response != nil || task.error != nil {
        output.close()
        return
      }
      throw error
    }
    output.close()
  }

  func cancel() {
    task.cancel()
    output.close()
  }
}
