struct Cell {
  capacity: f32,
  sendLimit: f32,
  receiveLimit: f32,
  sendFactor: f32,
  receiveFactor: f32,
  queueThreshold: f32,
  spillbackThreshold: f32,
  spillbackWeight: f32,
  incomingStart: u32,
  incomingEnd: u32,
  outgoingStart: u32,
  outgoingEnd: u32,
}

struct Movement {
  fromCell: u32,
  toCell: u32,
  allowedSignalBits: u32,
  turnFraction: f32,
  flowLimit: f32,
}

struct Topology {
  cellCount: u32,
  movementCount: u32,
  junctionCount: u32,
  padding: u32,
  cells: array<Cell, MAX_CELLS>,
  movements: array<Movement, MAX_MOVEMENTS>,
  incoming: array<u32, MAX_MOVEMENTS>,
  outgoing: array<u32, MAX_MOVEMENTS>,
}

struct ForecastState {
  count: f32,
  cost: f32,
}

struct CandidateScore {
  score: f32,
  index: u32,
}

struct NeighborhoodRegion {
  cellOffset: u32,
  candidateOffset: u32,
  candidateCount: u32,
}

const INVALID_INDEX = 0xffffffffu;

@group(0) @binding(0) var<storage, read> topologies: array<Topology>;
@group(0) @binding(1) var<storage, read> snapshotCounts: array<u32>;
@group(0) @binding(2) var<storage, read> plans: array<u32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;
@group(0) @binding(4) var<storage, read> previousStates: array<ForecastState>;
@group(0) @binding(5) var<storage, read_write> nextStates: array<ForecastState>;
@group(0) @binding(6) var<uniform> baselineStepIndex: u32;
@group(0) @binding(7) var<storage, read_write> winner: array<u32>;
@group(0) @binding(8) var<storage, read> neighborhoods: array<NeighborhoodRegion>;

var<workgroup> counts: array<f32, MAX_CELLS>;
var<workgroup> costs: array<f32, MAX_CELLS>;
var<workgroup> requests: array<f32, MAX_MOVEMENTS>;
var<workgroup> receivingScales: array<f32, MAX_CELLS>;
var<workgroup> best: array<CandidateScore, MAX_CANDIDATES>;

fn requestFlow(neighborhood: u32, movement: Movement, greenMask: u32) -> f32 {
  if (movement.allowedSignalBits != INVALID_INDEX && (greenMask & movement.allowedSignalBits) == 0u) {
    return 0.0;
  }
  let source = topologies[neighborhood].cells[movement.fromCell];
  let sending = min(source.sendLimit, max(0.0, counts[movement.fromCell]) * source.sendFactor);
  return min(movement.flowLimit, sending * movement.turnFraction);
}

fn realizedFlow(neighborhood: u32, index: u32) -> f32 {
  let destination = topologies[neighborhood].movements[index].toCell;
  if (destination == INVALID_INDEX) {
    return requests[index];
  }
  return requests[index] * receivingScales[destination];
}

fn advanceForecast(neighborhood: u32, lane: u32, greenMask: u32) {
  for (var index = lane; index < topologies[neighborhood].movementCount; index += MAX_CELLS) {
    requests[index] = requestFlow(neighborhood, topologies[neighborhood].movements[index], greenMask);
  }
  workgroupBarrier();

  if (lane < topologies[neighborhood].cellCount) {
    let cell = topologies[neighborhood].cells[lane];
    let receiving = min(cell.receiveLimit, max(0.0, cell.capacity - counts[lane]) * cell.receiveFactor);
    var incoming = 0.0;
    for (var index = cell.incomingStart; index < cell.incomingEnd; index++) {
      incoming += requests[topologies[neighborhood].incoming[index]];
    }
    receivingScales[lane] = 1.0;
    if (incoming > receiving) {
      receivingScales[lane] = receiving / incoming;
    }
  }
  workgroupBarrier();

  if (lane < topologies[neighborhood].cellCount) {
    let cell = topologies[neighborhood].cells[lane];
    var incoming = 0.0;
    var outgoing = 0.0;
    for (var index = cell.incomingStart; index < cell.incomingEnd; index++) {
      incoming += realizedFlow(neighborhood, topologies[neighborhood].incoming[index]);
    }
    for (var index = cell.outgoingStart; index < cell.outgoingEnd; index++) {
      outgoing += realizedFlow(neighborhood, topologies[neighborhood].outgoing[index]);
    }
    let nextCount = counts[lane] + (incoming - outgoing);
    let queue = max(0.0, nextCount - cell.queueThreshold);
    let spillback = max(0.0, nextCount - cell.spillbackThreshold) * cell.spillbackWeight;
    counts[lane] = nextCount;
    costs[lane] += queue + spillback;
  }
  // All readers must have finished before the next step reuses the scratch arrays.
  workgroupBarrier();
}

fn writeScore(lane: u32, candidate: u32) {
  for (var stride = MAX_CELLS / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      costs[lane] += costs[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    scores[candidate] = costs[0];
  }
}

@compute @workgroup_size(MAX_CELLS)
fn forecastBaseline(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let candidate = group.x;
  let stateIndex = candidate * topologies[0].cellCount + lane;
  costs[lane] = 0.0;
  if (lane < topologies[0].cellCount) {
    if (baselineStepIndex == 0u) {
      counts[lane] = f32(snapshotCounts[lane]);
    } else {
      let state = previousStates[stateIndex];
      counts[lane] = state.count;
      costs[lane] = state.cost;
    }
  }
  workgroupBarrier();

  advanceForecast(0u, lane, plans[candidate * PLAN_WORDS + 1u + baselineStepIndex]);
  if (baselineStepIndex == FORECAST_STEPS - 1u) {
    writeScore(lane, candidate);
  } else if (lane < topologies[0].cellCount) {
    nextStates[stateIndex] = ForecastState(counts[lane], costs[lane]);
  }
}

fn evaluateFused(neighborhood: u32, cellOffset: u32, candidate: u32, lane: u32) {
  costs[lane] = 0.0;
  if (lane < topologies[neighborhood].cellCount) {
    counts[lane] = f32(snapshotCounts[cellOffset + lane]);
  }
  workgroupBarrier();

  for (var step = 0u; step < FORECAST_STEPS; step++) {
    advanceForecast(neighborhood, lane, plans[candidate * PLAN_WORDS + 1u + step]);
  }
  writeScore(lane, candidate);
}

@compute @workgroup_size(MAX_CELLS)
fn forecastFused(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  evaluateFused(0u, 0u, group.x, lane);
}

@compute @workgroup_size(MAX_CELLS)
fn forecastBatch(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let region = neighborhoods[group.y];
  if (group.x >= region.candidateCount) { return; }
  evaluateFused(group.y, region.cellOffset, region.candidateOffset + group.x, lane);
}

fn isBetter(challenger: CandidateScore, incumbent: CandidateScore) -> bool {
  return challenger.index != INVALID_INDEX && (
    incumbent.index == INVALID_INDEX ||
    challenger.score < incumbent.score ||
    (challenger.score == incumbent.score && challenger.index < incumbent.index)
  );
}

fn selectWinner(neighborhood: u32, candidateOffset: u32, candidateCount: u32, lane: u32) {
  best[lane] = CandidateScore(0.0, INVALID_INDEX);
  if (lane < candidateCount) {
    best[lane] = CandidateScore(scores[candidateOffset + lane], lane);
  }
  workgroupBarrier();

  for (var stride = MAX_CANDIDATES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      let challenger = best[lane + stride];
      if (isBetter(challenger, best[lane])) {
        best[lane] = challenger;
      }
    }
    workgroupBarrier();
  }

  if (lane == 0u) {
    let candidate = best[0].index;
    let actions = plans[(candidateOffset + candidate) * PLAN_WORDS];
    let winnerOffset = neighborhood * (1u + MAX_JUNCTIONS);
    winner[winnerOffset] = candidate;
    for (var junction = 0u; junction < MAX_JUNCTIONS; junction++) {
      winner[winnerOffset + junction + 1u] = select(0u, (actions >> junction) & 1u,
        junction < topologies[neighborhood].junctionCount);
    }
  }
}

@compute @workgroup_size(MAX_CANDIDATES)
fn reduceScores(@builtin(local_invocation_index) lane: u32) {
  selectWinner(0u, 0u, arrayLength(&scores), lane);
}

@compute @workgroup_size(MAX_CANDIDATES)
fn reduceBatchScores(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let region = neighborhoods[group.x];
  selectWinner(group.x, region.candidateOffset, region.candidateCount, lane);
}
