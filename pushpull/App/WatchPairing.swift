#if !targetEnvironment(simulator)
  import Foundation
  import Security

  /// Only the launcher pairing is reusable. Turn keys, audio and history
  /// never go into the keychain. The Mac revokes the pairing by exiting.
  enum WatchPairing {
    private static var query: [String: Any] {
      [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: "PhononChat.Pairing",
        kSecAttrAccount as String: "Mac",
      ]
    }
    static func replace(_ pairing: Launch?) throws {
      guard let pairing else {
        let status = SecItemDelete(query as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else {
          throw URLError(.cannotWriteToFile)
        }
        return
      }
      let fields: [String: Any] = [
        kSecAttrAccessible as String: kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
        kSecValueData as String: try JSONEncoder().encode(pairing),
      ]
      var status = SecItemUpdate(query as CFDictionary, fields as CFDictionary)
      if status == errSecItemNotFound {
        status = SecItemAdd(query.merging(fields) { _, new in new } as CFDictionary, nil)
      }
      guard status == errSecSuccess else { throw URLError(.cannotWriteToFile) }
    }
    static func restore() throws -> Launch {
      var request = query
      request[kSecReturnData as String] = true
      var result: CFTypeRef?
      guard SecItemCopyMatching(request as CFDictionary, &result) == errSecSuccess,
        let data = result as? Data
      else { throw URLError(.userAuthenticationRequired) }
      let pairing = try JSONDecoder().decode(Launch.self, from: data)
      guard pairing.ngrok, pairing.sessions == 0, pairing.key.count == 32,
        pairing.turns >= 0, (0..<1_000_000_000).contains(pairing.serial ?? 0)
      else { throw URLError(.badURL) }
      return pairing
    }
  }
#endif
