import CryptoKit
import Foundation
import Security

/// An ephemeral leaf for one developer launch. Never change system trust.
final class DirectTrust: NSObject, URLSessionTaskDelegate, Sendable {
  private let host: String
  private let port: Int
  private let pin: Data

  init(url: URL, pin: Data) throws {
    guard url.scheme == "https", let host = url.host, let port = url.port, url.path == "/turn",
      url.user == nil, url.password == nil, url.query == nil, url.fragment == nil, pin.count == 32
    else { throw URLError(.badURL) }
    let bytes = host.split(separator: ".", omittingEmptySubsequences: false).compactMap {
      UInt8($0)
    }
    guard bytes.count == 4, bytes.map({ String($0) }).joined(separator: ".") == host,
      host == "127.0.0.1" || bytes[0] == 10 || (bytes[0] == 172 && (16...31).contains(bytes[1]))
        || (bytes[0] == 192 && bytes[1] == 168)
    else { throw URLError(.badURL) }
    self.host = host
    self.port = port
    self.pin = pin
  }

  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse,
    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void
  ) { completionHandler(nil) }

  func urlSession(
    _ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
  ) {
    let space = challenge.protectionSpace
    guard space.authenticationMethod == NSURLAuthenticationMethodServerTrust,
      space.host == host, space.port == port, challenge.previousFailureCount == 0,
      let trust = space.serverTrust,
      let leaf = (SecTrustCopyCertificateChain(trust) as? [SecCertificate])?.first,
      Data(SHA256.hash(data: SecCertificateCopyData(leaf) as Data)) == pin,
      SecTrustSetAnchorCertificates(trust, [leaf] as CFArray) == errSecSuccess,
      SecTrustSetAnchorCertificatesOnly(trust, true) == errSecSuccess,
      SecTrustSetNetworkFetchAllowed(trust, false) == errSecSuccess,
      SecTrustEvaluateWithError(trust, nil)
    else {
      completionHandler(.cancelAuthenticationChallenge, nil)
      return
    }
    completionHandler(.useCredential, URLCredential(trust: trust))
  }
}
