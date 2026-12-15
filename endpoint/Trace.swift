import Foundation

/// A single 30-second attempt. No samples or absolute times are kept here.
/// Array indices stay on the 16 kHz sample clock through the entire turn.
struct EndpointTrace {
  struct Check {
    let start: Double
    let end: Double?
    let p: Float?
  }
  private(set) var levels: [Float] = []
  private(set) var confidence: [Float] = []
  private(set) var states: [Silero.State] = []
  private(set) var checks: [Check] = []
  private(set) var reason: EndpointDetector.Reason?
  private(set) var duration = 0.0
  var maxRewind: Double { max(0, duration - 3) }

  mutating func observe(
    _ event: EndpointDetector.Event, _ update: EndpointDetector.Update,
    elapsed: Double?, now: UInt64
  ) {
    if case .audio(let batch, _) = event, let row = update.frame, let state = row.state {
      // Five 16 ms RMS bins from the original signal, before Silero gain.
      for offset in stride(from: 0, to: batch.count, by: 256) {
        var power: Float = 0
        for sample in batch[offset..<(offset + 256)] {
          let a = Float(sample) / 32768
          power += a * a
        }
        let db = 10 * log10f(max(1e-8, power / 256))
        levels.append(min(1, max(0, (db + 62) / 55)))
      }
      confidence.append(contentsOf: row.scores)
      states.append(state)
    }
    let audioEnd = Double(states.count) * 0.080
    let fallback =
      update.stats.candidateBatches.last.map {
        Double($0) * 0.08 + (update.stats.deliveryMS ?? 0) / 1000
      } ?? 0
    duration = max(duration, audioEnd, elapsed ?? fallback)
    // Convert worker time to the same relative clock as the mic. For
    // queued audio, a result may precede the most recently consumed batch.
    func seconds(_ tick: UInt64) -> Double {
      let ago = Double(now - min(now, tick)) / 1e9
      return max(0, (elapsed ?? duration) - ago)
    }
    checks = update.checks.map {
      Check(start: seconds($0.start), end: $0.end.map(seconds), p: $0.probability)
    }
    reason = update.turn?.reason
  }

  func window(rewind: Double) -> ClosedRange<Double> {
    let end = duration - min(maxRewind, max(0, rewind))
    return (end - 3)...end
  }
}

#if os(watchOS)
  import SwiftUI

  struct TraceView: View {
    let trace: EndpointTrace
    let frozen: Bool
    @State private var rewind = 0.0
    @FocusState private var focused: Bool
    private let cyan = Color(red: 0.27, green: 0.84, blue: 0.94)
    private let mint = Color(red: 0.35, green: 0.93, blue: 0.68)
    private let amber = Color(red: 1, green: 0.74, blue: 0.34)
    private let muted = Color(white: 0.68)
    private var canScroll: Bool { frozen && trace.maxRewind > 0 }
    var body: some View {
      Canvas { ctx, sz in
        let range = trace.window(rewind: frozen ? rewind : 0)
        let end = range.upperBound
        let start = range.lowerBound
        let w = sz.width - 10
        let h = sz.height / 120
        func x(_ t: Double) -> Double { 5 + (t - start) * w / 3 }
        func line(
          _ x1: Double, _ y1: Double, _ x2: Double, _ y2: Double, _ col: Color,
          _ weight: Double = 0.5
        ) {
          var p = Path()
          p.move(to: CGPoint(x: x1, y: y1 * h))
          p.addLine(to: CGPoint(x: x2, y: y2 * h))
          ctx.stroke(p, with: .color(col), lineWidth: weight)
        }
        func label(
          _ s: String, _ a: Double, _ b: Double, _ c: Color, _ anchor: UnitPoint = .leading,
          _ size: Double = 10
        ) {
          ctx.draw(
            Text(s).font(.system(size: size * min(1, h + 0.12), weight: .medium)).foregroundColor(
              c), at: CGPoint(x: a, y: b * h), anchor: anchor)
        }
        func visible(_ step: Double, _ count: Int) -> Range<Int> {
          let first = min(count, max(0, Int(floor(start / step))))
          return first..<max(first, min(count, Int(ceil(end / step))))
        }
        let gray = Color(white: 0.25)
        for i in 0...3 {
          let pos = x(end - Double(i))
          line(pos, 13, pos, 102, gray.opacity(0.65))
          let back = trace.duration - end + Double(i)
          let tick =
            back < 0.01
            ? (frozen ? "end" : "now") : String(format: rewind > 0 ? "−%.1fs" : "−%.0fs", back)
          label(tick, pos, 112, muted, i == 0 ? .trailing : i == 3 ? .leading : .center, 9)
        }
        label("Mic", 5, 6, muted)
        if canScroll { label("Crown to review", w + 5, 6, muted, .trailing, 9) }
        line(5, 31, w + 5, 31, gray)
        var bars = Path()
        for i in visible(0.016, trace.levels.count) {
          let t = Double(i) * 0.016
          if range.contains(t), trace.levels[i] > 0.01 {
            bars.move(to: CGPoint(x: x(t), y: 31 * h))
            bars.addLine(to: CGPoint(x: x(t), y: (31 - 18 * Double(trace.levels[i])) * h))
          }
        }
        ctx.stroke(bars, with: .color(.white), lineWidth: 0.85)
        label("Silero", 5, 41, muted)
        let states = visible(0.08, trace.states.count)
        // A state transition becomes visible at the end of the batch.
        let stateCount = min(trace.states.count, Int(end / 0.08))
        if stateCount > 0 {
          label(trace.states[stateCount - 1].rawValue.capitalized, w + 5, 41, cyan, .trailing)
        }
        line(5, 53.5, w + 5, 53.5, gray)
        for i in states where i > 0 {
          let t = Double(i) * 0.08
          let v = trace.states[i - 1]
          if v != .quiet {
            line(
              x(max(t, start)), 67, x(min(t + 0.08, end)), 67,
              cyan.opacity(v == .speaking ? 1 : 0.36), 2)
          }
        }
        var path = Path()
        for i in visible(0.032, trace.confidence.count) {
          let t = Double(i + 1) * 0.032
          if range.contains(t) {
            let pt = CGPoint(x: x(t), y: (64 - Double(trace.confidence[i]) * 15) * h)
            if path.isEmpty { path.move(to: pt) } else { path.addLine(to: pt) }
          }
        }
        ctx.stroke(path, with: .color(cyan), lineWidth: 1)
        label("Smart Turn", 5, 78, muted)
        line(5, 94, w + 5, 94, gray)
        if let last = trace.checks.last(where: { $0.start <= end }) {
          if let done = last.end, done <= end {
            if let p = last.p {
              let s = String(format: "%@ %.2f", p > 0.5 ? "End" : "Hold", p)
              label(s, w + 5, 78, p > 0.5 ? mint : amber, .trailing)
            } else {
              label("Resumed", w + 5, 78, muted, .trailing)
            }
          } else {
            label("Checking", w + 5, 78, .white, .trailing)
          }
        }
        for check in trace.checks where check.start <= end && (check.end ?? end) >= start {
          let done = check.end ?? end
          let result = done <= end ? check.p : nil
          let yes = (result ?? 0) > 0.5
          let col = result == nil ? muted : (yes ? mint : amber)
          let y = 102 - Double(result ?? 0.5) * 16
          line(x(max(check.start, start)), y, x(min(done, end)), y, col, 1.5)
          if result != nil {
            let dot = Path(
              ellipseIn: CGRect(x: x(done) - 2.6, y: y * h - 2.6, width: 5.2, height: 5.2))
            ctx.fill(dot, with: .color(yes ? col : .black))
            ctx.stroke(dot, with: .color(col), lineWidth: 1.3)
          }
        }
        if trace.reason == .silence && rewind < 0.001 {
          let p = CGRect(x: w + 2, y: 94 * h - 3, width: 6, height: 6)
          ctx.stroke(Path(p), with: .color(amber), lineWidth: 1.5)
        }
      }
      .accessibilityLabel(
        "Three seconds of microphone level, Silero speech probability and Smart Turn checks"
      )
      .accessibilityValue("\(trace.checks.count) checks")
      .focusable(canScroll)
      .focused($focused)
      .digitalCrownRotation(
        $rewind, from: 0, through: max(0.01, trace.maxRewind), by: 0.1, sensitivity: .medium,
        isContinuous: false, isHapticFeedbackEnabled: false
      )
      .onChange(of: canScroll, initial: true) { _, enabled in
        rewind = 0
        focused = enabled
      }
    }
  }
#endif
