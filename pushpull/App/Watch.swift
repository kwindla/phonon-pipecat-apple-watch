import AVFAudio
import Combine
import SwiftUI
import WatchKit

private struct WatchVolume: WKInterfaceObjectRepresentable {
  let wantsFocus: Bool
  final class Coordinator { var focused = false }
  func makeCoordinator() -> Coordinator { Coordinator() }
  func makeWKInterfaceObject(context: Context) -> WKInterfaceVolumeControl {
    let control = WKInterfaceVolumeControl(origin: .local)
    control.setTintColor(UIColor(red: 0.32, green: 0.94, blue: 0.77, alpha: 1))
    return control
  }
  func updateWKInterfaceObject(_ control: WKInterfaceVolumeControl, context: Context) {
    guard context.coordinator.focused != wantsFocus else { return }
    context.coordinator.focused = wantsFocus
    if wantsFocus { control.focus() } else { control.resignFocus() }
  }
  static func dismantleWKInterfaceObject(
    _ control: WKInterfaceVolumeControl, coordinator: Coordinator
  ) {
    control.resignFocus()
  }
}

@main struct PhononChat: App {
  @StateObject private var chat = Conversation()
  @Environment(\.scenePhase) private var phase
  var body: some Scene {
    WindowGroup {
      VStack(spacing: 5) {
        if chat.number > 0 {
          HStack(spacing: 4) {
            Image(
              systemName: (chat.listening || (chat.handsFree && chat.active))
                ? "mic.fill" : "waveform"
            )
            .foregroundStyle(
              (chat.listening || (chat.handsFree && chat.active)) ? Color.orange : .mint)
            Text(chat.status).fontWeight(.semibold)
            Spacer(minLength: 1)
            if chat.status == "Speaking", let ms = chat.responseMS {
              Text("\(ms) ms").monospacedDigit().foregroundStyle(.mint)
                .accessibilityLabel("Time to first audio, \(ms) milliseconds")
            }
          }.font(.system(size: 15)).lineLimit(1).minimumScaleFactor(0.6).padding(.horizontal, 6)
          TraceView(trace: chat.trace, frozen: !chat.active).frame(minHeight: 62, maxHeight: 110)
        } else {
          Text("Phonon").font(.headline)
          if chat.available && chat.status == "Ready" {
            Text(chat.handsFree ? "Speak to interrupt" : "Speak with the Mac agent").font(.footnote)
            Text("\(chat.recognizer) · PhoneLLM").font(.caption).foregroundStyle(.secondary)
          } else {
            Text(chat.status).font(.footnote)
          }
        }
        if chat.active || chat.available {
          HStack(spacing: 7) {
            WatchVolume(wantsFocus: chat.active && phase == .active).frame(width: 40, height: 40)
              .accessibilityLabel("Watch volume")
            Button {
              if chat.active { chat.stop(.button) } else { chat.start() }
            } label: {
              Text(chat.active ? "End conversation" : "Start conversation")
                .font(.system(size: 14, weight: .medium)).lineLimit(1).minimumScaleFactor(0.74)
                .padding(.horizontal, 5)
                .frame(maxWidth: .infinity, minHeight: 40)
                .background(
                  chat.active ? Color(white: 0.18) : Color.mint.opacity(0.26), in: Capsule())
            }.buttonStyle(.plain)
          }.padding(.horizontal, 7)
        } else if chat.number > 0 {
          Text("Session ended").font(.footnote).foregroundStyle(.secondary)
        }
      }
      .task { chat.prepare() }
      .onChange(of: phase) { _, value in
        chat.sceneChanged(value)
      }
      .onReceive(
        NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification).receive(
          on: DispatchQueue.main)
      ) { note in
        if (note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt)
          != AVAudioSession.InterruptionType.ended.rawValue
        {
          chat.stop(.interruption)
        }
      }
      .onReceive(
        NotificationCenter.default.publisher(for: AVAudioSession.mediaServicesWereResetNotification)
          .receive(on: DispatchQueue.main)
      ) { _ in chat.stop(.mediaReset) }
      .onReceive(
        NotificationCenter.default.publisher(for: AVAudioSession.routeChangeNotification).receive(
          on: DispatchQueue.main)
      ) { note in
        if (note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt)
          == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue
        {
          chat.stop(.routeLost)
        }
      }
    }
  }
}
