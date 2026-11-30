// Lamp indices are red = 0, amber = 1, green = 2.
// The first three words store controlled node IDs plus one; zero is for an unused slot.
// "What color is the light for this approach at this junction" => 
// Controlled junction: checks up to 3 slots in signalState, decodes active phase. If the other approach has active phase or junction is all red, return red
// else; use time to decide color from our original 26-sec cycle 
fn signalLamp(junctionId: u32, approach: u32, time: f32, signalState: vec4u) -> u32 {
  for (var slot = 0u; slot < 3u; slot++) {
    if (signalState[slot] == junctionId + 1u) {
      let phaseAndStage = (signalState.w >> (3u * slot)) & 7u;
      let phase = phaseAndStage & 1u;
      let stage = phaseAndStage >> 1u;
      if (phase != approach || stage == 2u) { return 0u; }
      return 2u - stage;
    }
  }

  let cycle = time - floor(time / 26.0) * 26.0;
  let phaseTime = select(cycle, cycle - 13.0, approach == 1u);
  if (phaseTime >= 0.0 && phaseTime < 10.0) { return 2u; }
  if (phaseTime >= 10.0 && phaseTime < 12.0) { return 1u; }
  return 0u;
}
