import AVFAudio
import CryptoKit
import Foundation

private final class NoRedirect: NSObject, URLSessionTaskDelegate {
  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
    completionHandler: @escaping (URLRequest?) -> Void
  ) { completionHandler(nil) }
}

struct Launch: Codable {
  var run: String
  var key: Data
  let sessions: Int?
  var serial: Int?
  let url: URL
  let pin: Data?
  let ngrok: Bool
  let turns: Int
  let transport: Transport?
  let duplex: Bool?
  let nemotron: Bool
  #if targetEnvironment(simulator)
    let fixtures: [Data]
    let interruptAt: Int?
    let interruptBeforeReply: Bool?
    var fault: String?
  #endif

  static func load() throws -> Launch {
    let env = ProcessInfo.processInfo.environment
    #if !targetEnvironment(simulator)
      if env["PHONON_HTTPS_TEST"] == nil {
        return try WatchPairing.restore()
      }
    #endif
    guard let id = env["PHONON_HTTPS_TEST"], UUID(uuidString: id)?.uuidString == id,
      env["PHONON_SILENT_TEST"] == id
    else { throw URLError(.badURL) }
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(
      "https-" + id + ".json")
    let raw = try Data(contentsOf: file)
    try FileManager.default.removeItem(at: file)
    let config = try JSONDecoder().decode(Launch.self, from: raw)
    guard config.run == id, config.key.count == 32, config.turns >= 0,
      config.duplex != true || config.transport == .stream
    else {
      throw URLError(.cannotParseResponse)
    }
    #if targetEnvironment(simulator)
      guard config.turns > 0, !config.fixtures.isEmpty else { throw URLError(.badURL) }
    #else
      guard config.ngrok, config.sessions == nil || config.sessions == 0 else {
        throw URLError(.badURL)
      }
      try WatchPairing.replace(config.sessions == 0 ? config : nil)
    #endif
    return config
  }
}

struct Message: Encodable, Sendable {
  let op: String, turn: Int
  var sent = Date().timeIntervalSince1970
  var result: Int?
  var stopCause: Int?
  var mic: [String: Int]?
  var failure: [String: Int]?
  var index: Int?
  var samples: Int?
  var unlock: Data?
  var chunks: Int?
  var audio: Data?
  var digests: [Data]?
  var metrics: [String: Double]?
}

struct Answer: Decodable, Sendable {
  let op: String, turn: Int, last: Bool
  let text: String?
  let run: String?
  let key: Data?
}

actor Link {
  private(set) var failure: [String: Int]?
  private let session: URLSession
  #if targetEnvironment(simulator)
    private let fault: String?
  #endif
  private let key: SymmetricKey
  private let outbound: SymmetricKey
  private let url: URL
  private let aad: Data
  init(_ config: Launch) throws {
    #if targetEnvironment(simulator)
      fault = config.fault
    #endif
    let delegate: URLSessionTaskDelegate
    if config.ngrok {
      guard config.pin == nil,
        config.url.absoluteString.range(
          of: #"\Ahttps://[a-z0-9-]{1,63}\.ngrok\.app/[a-f0-9]{32}/turn\z"#,
          options: .regularExpression) != nil
      else { throw URLError(.badURL) }
      delegate = NoRedirect()
    } else {
      guard let pin = config.pin else { throw URLError(.badURL) }
      delegate = try DirectTrust(url: config.url, pin: pin)
    }
    url = config.url
    let master = SymmetricKey(data: config.key)
    let context = Data(("phonon-push-1/" + config.run).utf8)
    aad = context
    key = SymmetricKey(
      data: HMAC<SHA256>.authenticationCode(for: context + Data("/push".utf8), using: master))
    outbound = SymmetricKey(
      data: HMAC<SHA256>.authenticationCode(for: context + Data("/pull".utf8), using: master))
    let policy = URLSessionConfiguration.ephemeral
    policy.urlCache = nil
    policy.httpCookieStorage = nil
    policy.urlCredentialStorage = nil
    policy.timeoutIntervalForResource =
      config.transport == .stream || config.transport == .compare ? 82 : 44
    session = URLSession(configuration: policy, delegate: delegate, delegateQueue: nil)
  }

  private var upload: Upload?
  private var currentTurn = 0
  private var encoder: VoiceEncoder?
  private var prepared = Data()
  #if targetEnvironment(simulator)
    private var reference: Data?
    func verifyOpus(_ pcm: [Int16]) async throws {
      defer { reference = nil }
      guard let encoded = reference, try await compress(pcm) == encoded else {
        throw URLError(.cannotDecodeContentData)
      }
    }
  #endif
  private var warm: Task<Void, Never>?
  private(set) var telemetry = [String: Double]()

  func begin(_ mode: Transport, turn: Int) throws -> URLSessionUploadTask? {
    try Task.checkCancellation()
    warm?.cancel()
    warm = nil
    guard upload == nil, encoder == nil else { throw URLError(.badServerResponse) }
    currentTurn = turn
    telemetry = ["transport": mode.code, "netMetrics": 0]
    failure = nil
    if mode == .baseline { return nil }
    encoder = try VoiceEncoder()
    prepared = Data()
    if mode == .warm {
      telemetry["warmComplete"] = 0
      warm = Task { [weak self] in
        guard let self else { return }
        do { try await self.ping(turn) } catch {
          if !Task.isCancelled { await self.pingFailed(turn) }
        }
      }
    } else {
      let header = try seal(Message(op: "open", turn: turn), Data("/open".utf8))
      var timeout: TimeInterval = 42
      #if targetEnvironment(simulator)
        if fault == "timeout" { timeout = 1 }
      #endif
      upload = try Upload(session: session, url: url, header: header, timeout: timeout)
    }
    return upload?.task
  }

  func uploadFailed(_ error: Error) {
    guard let upload, !Task.isCancelled else { return }
    var detail = ["operation": 1, "turn": currentTurn, "stage": 2, "sentBytes": upload.bytes]
    if let http = upload.task.response as? HTTPURLResponse {
      detail["stage"] = 3
      detail["http"] = http.statusCode
    } else if let urlError = (upload.task.error ?? error) as? URLError {
      detail["urlError"] = urlError.errorCode
    }
    failure = detail
  }

  private func pingFailed(_ turn: Int) {
    if turn == currentTurn && warm != nil { telemetry["warmFailed"] = 1 }
  }

  private func ping(_ turn: Int) async throws {
    let start = stamp()
    _ = try await exchange(Message(op: "ping", turn: turn))
    try Task.checkCancellation()
    guard turn == currentTurn, warm != nil else { return }
    telemetry["warmMS"] = stamp() - start
    telemetry["warmComplete"] = 1
  }

  private func seal(_ msg: Message, _ suffix: Data) throws -> Data {
    guard
      let body = try AES.GCM.seal(
        JSONEncoder().encode(msg), using: key,
        authenticating: aad + suffix
      ).combined
    else { throw URLError(.cannotDecodeContentData) }
    return body
  }

  func encode(_ pcm: [Int16]) throws {
    try Task.checkCancellation()
    guard let encoder else { throw URLError(.cannotDecodeContentData) }
    let start = stamp()
    let encoded = try encoder.encode(pcm)
    telemetry["encodeDuringMS", default: 0] += stamp() - start
    try append(encoded)
  }

  private func append(_ encoded: Data) throws {
    prepared.append(encoded)
    guard let upload else { return }
    do {
      for start in stride(from: encoded.startIndex, to: encoded.endIndex, by: 2000) {
        try upload.append(encoded[start..<min(start + 2000, encoded.endIndex)], context: aad)
      }
    } catch {
      uploadFailed(error)
      throw error
    }
  }

  func finalize(_ pcm: [Int16]) throws -> Data? {
    try Task.checkCancellation()
    guard let encoder else { throw URLError(.cannotDecodeContentData) }
    defer {
      self.encoder = nil
      prepared = Data()
    }
    // Fixed-rate Opus uses 40 bytes for 320 samples.
    let offset = prepared.count * 8
    guard offset <= pcm.count else { throw URLError(.cannotDecodeContentData) }
    telemetry["preparedBytes"] = Double(prepared.count)
    let padding = ((pcm.count + 423) / 320) * 320 - pcm.count
    try append(encoder.encode(Array(pcm.dropFirst(offset)) + [Int16](repeating: 0, count: padding)))
    #if targetEnvironment(simulator)
      // Compare after playback so the reference work does not inflate time to first PCM.
      reference = prepared
    #endif
    return upload == nil ? prepared : nil
  }

  func startConversation(_ pairing: Launch, serial: Int) async throws -> Launch {
    defer { session.invalidateAndCancel() }
    let answer = try await exchange(Message(op: "start", turn: serial))
    guard answer.last, answer.text == nil, let run = answer.run,
      UUID(uuidString: run)?.uuidString == run, run != pairing.run,
      let key = answer.key, key.count == 32, key != pairing.key
    else {
      throw URLError(.badServerResponse)
    }
    var child = pairing
    child.run = run
    child.key = key
    return child
  }

  func exchange(_ msg: Message) async throws -> Answer {
    try Task.checkCancellation()
    if msg.op == "push" {
      failure = nil
      if warm != nil {
        telemetry["warmBeforePush"] = telemetry["warmComplete"]
        warm?.cancel()
        warm = nil
      }
    }
    let endpoint =
      msg.op == "start" ? url.deletingLastPathComponent().appendingPathComponent("start") : url
    let started = stamp()
    // Only fixed numeric fields cross the link. NSError.userInfo can contain a URL.
    let operation = ["push": 1, "pull": 2, "played": 3, "interrupt": 4][msg.op] ?? 0
    var info = ["operation": operation, "stage": 1, "turn": msg.turn]
    do {
      let transfer: Transfer
      let body: Data
      let packet: Data
      let response: URLResponse
      if msg.op == "push", let stream = upload {
        defer {
          stream.cancel()
          upload = nil
        }
        var commit = msg
        commit.unlock = stream.secret.withUnsafeBytes { Data($0) }
        commit.chunks = stream.chunks
        body = try seal(commit, Data("/commit/".utf8) + stream.token)
        transfer = stream.delegate
        info["sentBytes"] = stream.bytes + body.count + 2
        info["stage"] = 2
        try stream.commit(body)
        (packet, response) = try await transfer.response(for: stream.task)
      } else {
        body = try seal(msg, Data("/request".utf8))
        info["sentBytes"] = body.count
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        request.timeoutInterval = msg.op == "push" ? 42 : msg.op == "end" ? 3 : 10
        #if targetEnvironment(simulator)
          if fault == "timeout" && msg.op == "push" { request.timeoutInterval = 1 }
        #endif
        transfer = Transfer()
        info["stage"] = 2
        let task = session.dataTask(with: request)
        task.delegate = transfer
        task.resume()
        (packet, response) = try await transfer.response(for: task)
      }
      try Task.checkCancellation()
      if msg.op == "push" {
        telemetry["requestBytes"] = Double(info["sentBytes"] ?? 0)
        telemetry.merge(transfer.snapshot) { _, new in new }
      }
      info["stage"] = 3
      info["http"] = (response as? HTTPURLResponse)?.statusCode ?? 0
      info["receivedBytes"] = packet.count
      guard let http = response as? HTTPURLResponse, http.statusCode == 200,
        http.url == endpoint, http.mimeType == "application/octet-stream",
        http.expectedContentLength == -1 || (28...4096).contains(http.expectedContentLength)
      else {
        throw URLError(.badServerResponse)
      }
      guard (28...4096).contains(packet.count) else { throw URLError(.dataLengthExceedsMaximum) }
      try Task.checkCancellation()
      info["stage"] = 4
      let raw = try AES.GCM.open(
        AES.GCM.SealedBox(combined: packet), using: outbound,
        authenticating: aad + Data("/reply/".utf8) + body.prefix(12))
      info["stage"] = 5
      let result = try JSONDecoder().decode(Answer.self, from: raw)
      guard result.turn == msg.turn, result.op == msg.op else { throw URLError(.badServerResponse) }
      return result
    } catch {
      try Task.checkCancellation()
      if operation != 0 && !(error is CancellationError) {
        info["elapsedMS"] = Int(max(0, stamp() - started))
        if let urlError = error as? URLError { info["urlError"] = urlError.errorCode }
        failure = info
      }
      throw error
    }
  }

  func end(_ turn: Int, result: Int, stopCause: Int?, mic: [String: Int]?) async {
    warm?.cancel()
    upload?.cancel()
    upload = nil
    encoder = nil
    prepared = Data()
    _ = try? await exchange(
      Message(
        op: "end", turn: turn, result: result, stopCause: stopCause, mic: mic,
        failure: result >= 4 && failure?["turn"] == turn ? failure : nil))
    session.invalidateAndCancel()
  }
}

func stamp() -> Double { AVAudioTime.seconds(forHostTime: mach_absolute_time()) * 1000 }

/// The decoder asks for one clause ahead. A terminal flag can arrive with
/// the final text, or alone if generation ends after a sentence boundary.
actor Sentences {
  private let link: Link
  private let turn: Int
  private var last: Answer
  private var next = 0
  private var digests: [Data] = []
  private(set) var pullMS = 0.0
  private(set) var finished: Double?

  init(_ link: Link, turn: Int, first: Answer) {
    self.link = link
    self.turn = turn
    last = first
    if first.last { finished = stamp() }
  }

  func fetch(_ index: Int) async throws -> String? {
    try Task.checkCancellation()
    guard index == next, index < 24 else { throw URLError(.badServerResponse) }
    next += 1
    if index % 4 != 0 {
      if last.last { return nil }
      let start = stamp()
      last = try await link.exchange(Message(op: "pull", turn: turn, index: index))
      pullMS += stamp() - start
      if last.last { finished = stamp() }
    }
    try Task.checkCancellation()
    guard let text = last.text else {
      if index > 0 && last.last { return nil }
      throw URLError(.badServerResponse)
    }
    guard !text.isEmpty, text.count <= 160, index < 23 || last.last else {
      throw URLError(.badServerResponse)
    }
    digests.append(Data(SHA256.hash(data: Data(text.utf8))))
    return text
  }

  // Keep the native decoder's four audio slots bounded. Fetch the first
  // text of any continuation before starting another group of four.
  func advance() async throws -> Bool {
    try Task.checkCancellation()
    guard !last.last else { return false }
    guard next > 0, next.isMultiple(of: 4), next < 24 else { throw URLError(.badServerResponse) }
    let start = stamp()
    last = try await link.exchange(Message(op: "pull", turn: turn, index: next))
    pullMS += stamp() - start
    if last.last { finished = stamp() }
    if last.text == nil && last.last { return false }
    return true
  }

  func verified(_ generated: [Data?]) throws -> [Data] {
    guard last.last, !digests.isEmpty, generated.count == digests.count,
      generated.compactMap({ $0 }) == digests
    else { throw URLError(.cannotDecodeContentData) }
    return digests
  }
}

func compress(_ samples: [Int16]) async throws -> Data {
  try Task.checkCancellation()
  let count = ((samples.count + 104 + 319) / 320) * 320
  return try VoiceEncoder().encode(samples + [Int16](repeating: 0, count: count - samples.count))
}
