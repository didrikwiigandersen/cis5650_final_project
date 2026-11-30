// Lamp indices are red = 0, amber = 1, green = 2.
fn signalLamp(approach: u32, time: f32, encodedPhase: u32) -> u32 {
  if (encodedPhase != 0u) {
    let phaseAndStage = encodedPhase - 1u;
    let phase = phaseAndStage & 1u;
    let stage = phaseAndStage >> 1u;
    if (phase != approach || stage == 2u) { return 0u; }
    return 2u - stage;
  }

  let cycle = time - floor(time / 26.0) * 26.0;
  let phaseTime = select(cycle, cycle - 13.0, approach == 1u);
  if (phaseTime >= 0.0 && phaseTime < 10.0) { return 2u; }
  if (phaseTime >= 10.0 && phaseTime < 12.0) { return 1u; }
  return 0u;
}
