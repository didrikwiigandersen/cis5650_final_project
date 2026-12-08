// Vehicle compute state is deliberately path-based: polyline road distance and
// connector arc distance are both metres.  The CPU adapter owns all topology
// and curve construction; these passes only advance a fixed snapshot.

const NONE: u32 = 0xffffffffu;
const PHASE_ROAD: u32 = 0u;
const PHASE_CONNECTOR: u32 = 1u;
const MINIMUM_GAP: f32 = 2.0;
const FOLLOWING_HEADWAY: f32 = 1.0;
const JUNCTION_SPEED_LIMIT: f32 = 3.0;
// Storage math is f32, so an exact reserved clearance can otherwise be
// approached forever from below. This spends only 1 mm of the 2 m gap.
const JUNCTION_CLEARANCE_EPSILON: f32 = 0.001;
const LARGE_DISTANCE: f32 = 1.0e20;
const ARC_INTERVALS: u32 = 32u;

struct SimParams {
  dt: f32,
  time: f32,
  tick: u32,
  vehicleCount: u32,
  schedulerMode: u32,
  padding0: u32,
  padding1: u32,
  padding2: u32,
  signalState: array<vec4u, SIGNAL_LOOKUP_VECTORS>,
}

// 48 bytes. route = segment, next segment, connector, phase.
// motion.x is path distance and motion.y is speed, both in SI units.
// status = type, routing RNG, owned junction (or NONE), active flag.
struct VehicleState {
  route: vec4u,
  motion: vec4f,
  status: vec4u,
}

// 64 bytes. geometry0 = start.xz, destination-approach tangent.xz.
// geometry1 = length, speed limit, lane width, guard distance.
// ids = source node, destination node, transition offset/count.
struct Road {
  geometry0: vec4f,
  geometry1: vec4f,
  ids: vec4u,
  path: vec4u, // point offset/count and longitudinal bin offset/count
}

// 208 bytes. The LUT contains 33 cumulative arc lengths in metres; the final
// three float lanes are padding so every row remains naturally aligned.
struct Connector {
  p0p1: vec4f,
  p2p3: vec4f,
  metric: vec4f,
  ids: vec4u,
  lut: array<vec4f, 9>,
}

// motion = free gap, stop-line gap, target without/with stop line.
// request = junction, outgoing segment, eligible flag, EW(0)/NS(1).
struct Proposal {
  motion: vec4f,
  request: vec4u,
}

struct Junction {
  owner: u32,
  cursor: u32,
  padding0: u32,
  padding1: u32,
}

// Stable renderer ABI: two vec4f values, exactly 32 bytes.
struct VehicleRenderState {
  pose: vec4f,
  dimensions: vec4f,
}

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> sourceVehicles: array<VehicleState>;
@group(0) @binding(2) var<storage, read> roads: array<Road>;
@group(0) @binding(3) var<storage, read> connectors: array<Connector>;
@group(0) @binding(4) var<storage, read> transitionConnectorIds: array<u32>;
@group(0) @binding(5) var<storage, read_write> proposals: array<Proposal>;
@group(0) @binding(6) var<storage, read_write> junctions: array<Junction>;
@group(0) @binding(7) var<storage, read_write> destinationVehicles: array<VehicleState>;
@group(0) @binding(8) var<storage, read_write> renderVehicles: array<VehicleRenderState>;
@group(0) @binding(9) var<storage, read> pathPoints: array<vec4f>;
// Header: link base, capacity, entering-connector head base, request head base.
// Heads follow the header, then three per-vehicle link arrays. No bin overflow.
@group(0) @binding(10) var<storage, read_write> spatial: array<atomic<u32>>;
// The arbitration entry point has exactly eight storage bindings (WebGPU's portable limit).
@group(0) @binding(11) var<storage, read> maskTables: array<u32>;
@group(0) @binding(12) var<storage, read_write> reservations: array<atomic<u32>>;
override PER_ZONE: bool = false;
const BIN_SIZE: f32 = 12.0;

fn reservationBase(vehicleId: u32) -> u32 {
  return atomicLoad(&reservations[2]) + vehicleId * 8u;
}


@compute @workgroup_size(64)
fn clearSpatialIndex(@builtin(global_invocation_id) id: vec3u) {
  let head = 4u + id.x;
  if (head < atomicLoad(&spatial[0])) { atomicStore(&spatial[head], NONE); }
  if (id.x < atomicLoad(&reservations[1])) { atomicStore(&reservations[4u + id.x], NONE); }
}

@compute @workgroup_size(64)
fn buildSpatialIndex(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vehicleCount) { return; }
  let v = sourceVehicles[i];
  if (v.status.w == 0u) { return; }
  let base = reservationBase(i);
  let owned = atomicLoad(&reservations[base]);
  if (owned != NONE) {
    let previousOwner = atomicExchange(&reservations[4u + owned], i);
    atomicStore(&reservations[base + 3u], previousOwner);
  }
  let road = roads[v.route.x];
  let localBin = select(min(u32(v.motion.x / BIN_SIZE), road.path.w - 1u), road.path.w - 1u, v.route.w == PHASE_CONNECTOR);
  let previous = atomicExchange(&spatial[road.path.z + localBin], i);
  let links = atomicLoad(&spatial[0]);
  atomicStore(&spatial[links + i], previous);
  if (v.route.w == PHASE_CONNECTOR) {
    let exitId = connectors[v.route.z].ids.y;
    let previousEntry = atomicExchange(&spatial[atomicLoad(&spatial[2]) + exitId], i);
    atomicStore(&spatial[links + atomicLoad(&spatial[1]) + i], previousEntry);
  }
}

fn vehicleLength(typeId: u32) -> f32 {
  return select(4.5, 12.0, typeId == 1u);
}

fn vehicleHeight(typeId: u32) -> f32 {
  return select(1.6, 3.2, typeId == 1u);
}

fn vehicleWidth(typeId: u32) -> f32 {
  return select(1.8, 2.5, typeId == 1u);
}

fn vehicleAcceleration(typeId: u32) -> f32 {
  return select(2.5, 1.0, typeId == 1u);
}

fn vehicleBraking(typeId: u32) -> f32 {
  return select(4.0, 2.0, typeId == 1u);
}

fn profileSpeedLimit(typeId: u32, roadLimit: f32) -> f32 {
  return select(roadLimit, min(roadLimit, 8.9), typeId == 1u);
}

fn connectorLutValue(connector: Connector, index: u32) -> f32 {
  let word = index / 4u;
  let component = index % 4u;
  return connector.lut[word][component];
}

fn connectorTAtDistance(connector: Connector, distance: f32) -> f32 {
  let clampedDistance = clamp(distance, 0.0, connector.metric.x);
  if (connector.metric.x <= 0.0) {
    return 0.0;
  }

  var interval = ARC_INTERVALS - 1u;
  var index = 1u;
  loop {
    if (index > ARC_INTERVALS) {
      break;
    }
    if (clampedDistance <= connectorLutValue(connector, index)) {
      interval = index - 1u;
      break;
    }
    index += 1u;
  }

  let lower = connectorLutValue(connector, interval);
  let upper = connectorLutValue(connector, interval + 1u);
  let fraction = select(
    0.0,
    clamp((clampedDistance - lower) / (upper - lower), 0.0, 1.0),
    upper > lower,
  );
  return (f32(interval) + fraction) / f32(ARC_INTERVALS);
}

fn bezierPoint(connector: Connector, t: f32) -> vec2f {
  let p0 = connector.p0p1.xy;
  let p1 = connector.p0p1.zw;
  let p2 = connector.p2p3.xy;
  let p3 = connector.p2p3.zw;
  let u = 1.0 - t;
  return
    u * u * u * p0 +
    3.0 * u * u * t * p1 +
    3.0 * u * t * t * p2 +
    t * t * t * p3;
}

fn bezierTangent(connector: Connector, t: f32) -> vec2f {
  let p0 = connector.p0p1.xy;
  let p1 = connector.p0p1.zw;
  let p2 = connector.p2p3.xy;
  let p3 = connector.p2p3.zw;
  let u = 1.0 - t;
  return
    3.0 * u * u * (p1 - p0) +
    6.0 * u * t * (p2 - p1) +
    3.0 * t * t * (p3 - p2);
}

fn safeTargetSpeed(
  limit: f32,
  obstacleDistance: f32,
  margin: f32,
  brake: f32,
) -> f32 {
  if (obstacleDistance >= LARGE_DISTANCE * 0.5) {
    return limit;
  }
  let usable = max(0.0, obstacleDistance - margin);
  let headwaySpeed = usable / FOLLOWING_HEADWAY;
  let stoppingSpeed = sqrt(2.0 * brake * usable);
  return min(limit, min(headwaySpeed, stoppingSpeed));
}

// Returns distance between this vehicle's front and another vehicle's rear
// along the held route, or LARGE_DISTANCE when the other vehicle is not ahead
// within the current road plus one downstream transition.
fn routeBumperGap(subject: VehicleState, other: VehicleState) -> f32 {
  if (other.status.w == 0u) {
    return LARGE_DISTANCE;
  }

  let selfHalf = vehicleLength(subject.status.x) * 0.5;
  let otherHalf = vehicleLength(other.status.x) * 0.5;
  var centerDistance = LARGE_DISTANCE;

  if (subject.route.w == PHASE_ROAD) {
    if (
      other.route.w == PHASE_ROAD &&
      other.route.x == subject.route.x &&
      other.motion.x > subject.motion.x
    ) {
      centerDistance = other.motion.x - subject.motion.x;
    }

    if (subject.route.z < arrayLength(&connectors)) {
      let connector = connectors[subject.route.z];
      let road = roads[subject.route.x];
      let toConnector =
        (road.geometry1.x - road.geometry1.z) - subject.motion.x;

      if (
        other.route.w == PHASE_CONNECTOR &&
        other.route.z == subject.route.z
      ) {
        centerDistance = min(centerDistance, toConnector + other.motion.x);
      } else if (
        other.route.w == PHASE_ROAD &&
        other.route.x == subject.route.y
      ) {
        centerDistance = min(
          centerDistance,
          toConnector + connector.metric.x +
            (other.motion.x - road.geometry1.z),
        );
      } else if (other.route.w == PHASE_CONNECTOR) {
        let otherConnector = connectors[other.route.z];
        if (otherConnector.ids.x == subject.route.y) {
          let nextRoad = roads[subject.route.y];
          centerDistance = min(
            centerDistance,
            toConnector + connector.metric.x +
              (nextRoad.geometry1.x - 2.0 * nextRoad.geometry1.z) +
              other.motion.x,
          );
        }
      }
    }
  } else if (subject.route.z < arrayLength(&connectors)) {
    let connector = connectors[subject.route.z];
    let connectorRemaining = connector.metric.x - subject.motion.x;

    if (
      other.route.w == PHASE_CONNECTOR &&
      other.route.z == subject.route.z &&
      other.motion.x > subject.motion.x
    ) {
      centerDistance = other.motion.x - subject.motion.x;
    } else if (
      other.route.w == PHASE_ROAD &&
      other.route.x == connector.ids.y
    ) {
      let outgoingRoad = roads[connector.ids.y];
      centerDistance = connectorRemaining +
        (other.motion.x - outgoingRoad.geometry1.z);
    } else if (other.route.w == PHASE_CONNECTOR) {
      let otherConnector = connectors[other.route.z];
      if (otherConnector.ids.x == connector.ids.y) {
        let outgoingRoad = roads[connector.ids.y];
        centerDistance = connectorRemaining +
          (outgoingRoad.geometry1.x - 2.0 * outgoingRoad.geometry1.z) +
          other.motion.x;
      }
    }
  }

  if (centerDistance <= 0.0 || centerDistance >= LARGE_DISTANCE * 0.5) {
    return LARGE_DISTANCE;
  }
  return max(0.0, centerDistance - selfHalf - otherHalf);
}

fn approachIsGreen(junctionId: u32, orientation: u32) -> bool {
  var encodedPhase = 0u;
  if (junctionId / 4u < SIGNAL_LOOKUP_VECTORS) {
    encodedPhase = params.signalState[junctionId / 4u][junctionId % 4u];
  }
  return signalLamp(orientation, params.time, encodedPhase) == 2u;
}

@compute @workgroup_size(64)
fn prepareRequests(@builtin(global_invocation_id) globalId: vec3u) {
  let vehicleId = globalId.x;
  if (vehicleId >= params.vehicleCount) {
    return;
  }

  let subject = sourceVehicles[vehicleId];
  if (subject.status.w == 0u) {
    proposals[vehicleId] = Proposal(
      vec4f(LARGE_DISTANCE, LARGE_DISTANCE, 0.0, 0.0),
      vec4u(NONE, NONE, 0u, 0u),
    );
    return;
  }

  var freeGap = LARGE_DISTANCE;
  var incomingLeader = false;
  // Only the current and intended downstream road can contain leaders on the
  // held route. Connector occupants are indexed in their incoming road's last bin.
  for (var routeIndex = 0u; routeIndex < 2u; routeIndex++) {
    let roadId = select(subject.route.x, subject.route.y, routeIndex == 1u);
    if (roadId == NONE || roadId >= arrayLength(&roads)) { continue; }
    let indexedRoad = roads[roadId];
    for (var bin = 0u; bin < indexedRoad.path.w; bin++) {
      var otherId = atomicLoad(&spatial[indexedRoad.path.z + bin]);
      loop {
        if (otherId == NONE) { break; }
        if (otherId != vehicleId) {
          let other = sourceVehicles[otherId];
          freeGap = min(freeGap, routeBumperGap(subject, other));
          if (subject.route.w == PHASE_ROAD && other.status.w != 0u && other.route.w == PHASE_ROAD &&
              other.route.x == subject.route.x && other.motion.x > subject.motion.x) {
            let followsGrantedMovement = params.schedulerMode != 0u && maskTables[2] == 0u &&
              other.status.z == roads[subject.route.x].ids.y && other.route.z == subject.route.z;
            if (!followsGrantedMovement) { incomingLeader = true; }
          }
        }
        otherId = atomicLoad(&spatial[atomicLoad(&spatial[0]) + otherId]);
      }
    }
  }

  let road = roads[subject.route.x];
  let typeId = subject.status.x;
  let speedLimit = profileSpeedLimit(typeId, road.geometry1.y);
  let brake = vehicleBraking(typeId);
  var stopDistance = LARGE_DISTANCE;

  if (
    subject.route.w == PHASE_ROAD &&
    subject.status.z != road.ids.y
  ) {
    let front = subject.motion.x + vehicleLength(typeId) * 0.5;
    stopDistance = max(
      0.0,
      (road.geometry1.x - road.geometry1.w) - front,
    );
  }

  let targetFree = safeTargetSpeed(
    speedLimit,
    freeGap,
    MINIMUM_GAP,
    brake,
  );
  // The stop line is itself the desired front-bumper boundary, so unlike a
  // vehicle leader it must not reserve another MINIMUM_GAP.  Reserving two
  // metres here would leave the vehicle outside the one-metre request zone.
  let targetStopLine = safeTargetSpeed(
    speedLimit,
    stopDistance,
    0.0,
    brake,
  );
  let targetStopped = min(targetFree, targetStopLine);

  var request = vec4u(NONE, NONE, 0u, 0u);
  if (
    subject.route.w == PHASE_ROAD &&
    subject.status.z == NONE &&
    !incomingLeader &&
    stopDistance <= 1.0 &&
    subject.route.z < arrayLength(&connectors)
  ) {
    let orientation = select(
      1u,
      0u,
      abs(road.geometry0.z) >= abs(road.geometry0.w),
    );
    request = vec4u(road.ids.y, subject.route.y, 1u, orientation);
  }

  proposals[vehicleId] = Proposal(vec4f(freeGap, stopDistance, targetFree, targetStopped), request);
  if (request.z != 0u) {
    let previous = atomicExchange(&spatial[atomicLoad(&spatial[3]) + request.x], vehicleId);
    atomicStore(&spatial[atomicLoad(&spatial[0]) + 2u * atomicLoad(&spatial[1]) + vehicleId], previous);
  }
}

fn ownerStillInside(junctionId: u32, ownerId: u32) -> bool {
  if (ownerId >= params.vehicleCount) {
    return false;
  }
  let owner = sourceVehicles[ownerId];
  if (owner.status.w == 0u || owner.status.z != junctionId) {
    return false;
  }
  if (owner.route.w == PHASE_CONNECTOR) {
    return true;
  }

  let road = roads[owner.route.x];
  if (road.ids.x != junctionId) {
    return true;
  }
  let rear = owner.motion.x - vehicleLength(owner.status.x) * 0.5;
  return rear < road.geometry1.w - JUNCTION_CLEARANCE_EPSILON;
}

fn receivingLaneHasSpace(candidateId: u32, outgoingId: u32, following: bool) -> bool {
  let candidate = sourceVehicles[candidateId];
  let outgoing = roads[outgoingId];
  var requiredRear = outgoing.geometry1.w +
    vehicleLength(candidate.status.x) + MINIMUM_GAP;

  if (following) {
    // Include granted leaders on both the approach and connector. Exit-side
    // leaders are checked at their actual rear position in the road scan below.
    var otherId = atomicLoad(&reservations[4u + outgoing.ids.x]);
    loop {
      if (otherId == NONE) { break; }
      let base = reservationBase(otherId);
      let other = sourceVehicles[otherId];
      if (otherId != candidateId && atomicLoad(&reservations[base]) == outgoing.ids.x &&
          atomicLoad(&reservations[base + 1u]) == candidate.route.z &&
          !(other.route.w == PHASE_ROAD && other.route.x == outgoingId)) {
        requiredRear += vehicleLength(other.status.x) + MINIMUM_GAP;
      }
      otherId = atomicLoad(&reservations[base + 3u]);
    }
    if (requiredRear > outgoing.geometry1.x - outgoing.geometry1.w) { return false; }
  }

  // Inspect this receiving road, plus connectors currently entering it.
  for (var bin = 0u; bin <= outgoing.path.w; bin++) {
    let entryList = bin == outgoing.path.w;
    let head = select(outgoing.path.z + bin, atomicLoad(&spatial[2]) + outgoingId, entryList);
    var otherId = atomicLoad(&spatial[head]);
    loop {
      if (otherId == NONE) { break; }
      if (otherId != candidateId) {
        let other = sourceVehicles[otherId];
        let halfLength = vehicleLength(other.status.x) * 0.5;
        if (other.route.w == PHASE_ROAD) {
          if (other.motion.x - halfLength < requiredRear) { return false; }
        } else {
          let connector = connectors[other.route.z];
          if (connector.ids.y == outgoingId && connector.ids.z == outgoing.ids.x &&
              !(following && other.route.z == candidate.route.z)) { return false; }
          if (connector.ids.x == outgoingId && outgoing.geometry1.x - outgoing.geometry1.z + other.motion.x - halfLength < requiredRear) { return false; }
        }
      }
      let linkOffset = atomicLoad(&spatial[0]) + select(0u, atomicLoad(&spatial[1]), entryList);
      otherId = atomicLoad(&spatial[linkOffset + otherId]);
    }
  }

  return true;
}

fn receivingLaneIsClear(candidateId: u32, outgoingId: u32) -> bool {
  return receivingLaneHasSpace(candidateId, outgoingId, false);
}

fn arbitrateLegacy(junctionId: u32) {
  var junction = junctions[junctionId];
  if (junction.owner != NONE) {
    if (ownerStillInside(junctionId, junction.owner)) {
      return;
    }
    junction.cursor = junction.owner;
    junction.owner = NONE;
  }

  if (params.vehicleCount == 0u) {
    junctions[junctionId] = junction;
    return;
  }

  // Min cyclic rank reproduces round-robin fairness independently of atomic
  // insertion order, without scanning every vehicle for every junction.
  var best = NONE;
  var bestRank = NONE;
  var candidateId = atomicLoad(&spatial[atomicLoad(&spatial[3]) + junctionId]);
  loop {
    if (candidateId == NONE) { break; }
    let proposal = proposals[candidateId];
    let rank = select((candidateId + params.vehicleCount - ((junction.cursor + 1u) % params.vehicleCount)) % params.vehicleCount,
      candidateId, junction.cursor == NONE);
    if (rank < bestRank && approachIsGreen(junctionId, proposal.request.w) && receivingLaneIsClear(candidateId, proposal.request.y)) {
      best = candidateId;
      bestRank = rank;
    }
    candidateId = atomicLoad(&spatial[atomicLoad(&spatial[0]) + 2u * atomicLoad(&spatial[1]) + candidateId]);
  }
  if (best != NONE) { junction.owner = best; junction.cursor = best; }

  junctions[junctionId] = junction;
}

// Keep the original connector: finishConnector selects the next turn before rear clearance.
fn progressOnReservation(v: VehicleState, connectorId: u32) -> f32 {
  let connector = connectors[connectorId];
  if (v.route.w == PHASE_CONNECTOR) { return v.motion.x; }
  if (v.route.x == connector.ids.x) {
    let incoming = roads[connector.ids.x];
    return v.motion.x - (incoming.geometry1.x - incoming.geometry1.z);
  }
  return connector.metric.x + v.motion.x - roads[connector.ids.y].geometry1.z;
}

fn remainingZones(v: VehicleState, connectorId: u32, progress: f32) -> u32 {
  if (maskTables[2] != 0u) {
    let connector = connectors[connectorId];
    let outgoing = roads[connector.ids.y];
    let clearance = connector.metric.x + outgoing.geometry1.w - outgoing.geometry1.z +
      vehicleLength(v.status.x) * 0.5 - JUNCTION_CLEARANCE_EPSILON;
    return select(0u, 0xffffu, progress < clearance);
  }
  let metadata = maskTables[0] + (connectorId * 2u + v.status.x) * 8u;
  let origin = bitcast<f32>(maskTables[metadata + 4u]);
  let spacing = bitcast<f32>(maskTables[metadata + 5u]);
  let sample = min(u32(max(0.0, floor((progress - origin) / spacing))), maskTables[metadata + 2u] - 1u);
  return maskTables[maskTables[1] + maskTables[metadata + 1u] + sample];
}

fn requestNext(vehicleId: u32) -> u32 {
  return atomicLoad(&spatial[atomicLoad(&spatial[0]) + 2u * atomicLoad(&spatial[1]) + vehicleId]);
}

@compute @workgroup_size(64)
fn arbitrateJunctions(@builtin(global_invocation_id) globalId: vec3u) {
  let junctionId = globalId.x;
  if (junctionId >= arrayLength(&junctions)) { return; }
  if (params.schedulerMode == 0u) { arbitrateLegacy(junctionId); return; }

  // One invocation owns this junction. Other intersections run independently.
  // Existing reservations are rebuilt from a stable vehicle snapshot before grants.
  var junction = junctions[junctionId];
  var combined = 0u;
  var zones: array<u32, 16>;
  var owner = NONE;
  var activeCount = 0u;
  var requestCount = 0u;
  var grantCount = 0u;
  var conflictCount = 0u;
  var entryCount = 0u;
  var activeHead = atomicLoad(&reservations[4u + junctionId]);
  var occupant = activeHead;
  loop {
    if (occupant == NONE) { break; }
    let base = reservationBase(occupant);
    let v = sourceVehicles[occupant];
    let connectorId = atomicLoad(&reservations[base + 1u]);
    let progress = progressOnReservation(v, connectorId);
    let mask = remainingZones(v, connectorId, progress);
    atomicStore(&reservations[base + 2u], mask);
    atomicStore(&reservations[base + 4u], bitcast<u32>(progress));
    if (mask == 0u || v.status.w == 0u) {
      atomicStore(&reservations[base], NONE);
    } else {
      combined |= mask;
      if (PER_ZONE) {
        for (var zone = 0u; zone < 16u; zone++) {
          if ((mask & (1u << zone)) != 0u) { zones[zone] = 1u; }
        }
      }
      owner = min(owner, occupant);
      activeCount++;
    }
    occupant = atomicLoad(&reservations[base + 3u]);
  }

  // Atomic request insertion order is unspecified. Process by cyclic vehicle-ID
  // rank from a fixed cursor snapshot.
  var lastRank = NONE;
  loop {
    var candidate = atomicLoad(&spatial[atomicLoad(&spatial[3]) + junctionId]);
    var best = NONE;
    var bestRank = NONE;
    loop {
      if (candidate == NONE) { break; }
      let rank = select((candidate + params.vehicleCount - ((junction.cursor + 1u) % params.vehicleCount)) % params.vehicleCount,
        candidate, junction.cursor == NONE);
      if ((lastRank == NONE || rank > lastRank) && rank < bestRank) {
        best = candidate;
        bestRank = rank;
      }
      candidate = requestNext(candidate);
    }
    if (best == NONE) { break; }
    lastRank = bestRank;
    requestCount++;
    let proposal = proposals[best];
    let vehicle = sourceVehicles[best];
    let mask = remainingZones(vehicle, vehicle.route.z, 0.0);
    var conflict = false;
    if (PER_ZONE) {
      for (var zone = 0u; zone < 16u; zone++) {
        if ((mask & (1u << zone)) != 0u && zones[zone] != 0u) { conflict = true; }
      }
    } else {
      conflict = (mask & combined) != 0u;
    }
    // Identical paths may share zones as an ordered queue. Retain each car's
    // complete remaining mask so crossing movements still wait for every car.
    // Recheck individual holders only when the aggregate mask overlaps.
    var exitAvailable = true;
    occupant = activeHead;
    loop {
      if (occupant == NONE) { break; }
      let base = reservationBase(occupant);
      if (atomicLoad(&reservations[base]) == junctionId) {
        let sameMovement = maskTables[2] == 0u &&
          atomicLoad(&reservations[base + 1u]) == vehicle.route.z;
        if (sameMovement) {
          // A leader must have received its grant in an earlier step and be
          // ahead on this movement. Route following bounds the follower's travel.
          let leader = sourceVehicles[occupant];
          if (leader.status.z != junctionId ||
              progressOnReservation(leader, vehicle.route.z) <= progressOnReservation(vehicle, vehicle.route.z)) {
            exitAvailable = false;
          }
        } else {
          if (conflict && (atomicLoad(&reservations[base + 2u]) & mask) != 0u) {
            exitAvailable = false;
          }
          if (atomicLoad(&reservations[base + 6u]) == proposal.request.y) {
            exitAvailable = false;
          }
        }
      }
      occupant = atomicLoad(&reservations[base + 3u]);
    }
    if (conflict && !exitAvailable) { conflictCount++; continue; }
    if (!exitAvailable || !approachIsGreen(junctionId, proposal.request.w) ||
        !receivingLaneHasSpace(best, proposal.request.y, maskTables[2] == 0u)) { entryCount++; continue; }

    let base = reservationBase(best);
    atomicStore(&reservations[base], junctionId);
    atomicStore(&reservations[base + 1u], vehicle.route.z);
    atomicStore(&reservations[base + 2u], mask);
    atomicStore(&reservations[base + 3u], activeHead);
    atomicStore(&reservations[base + 4u], bitcast<u32>(progressOnReservation(vehicle, vehicle.route.z)));
    atomicStore(&reservations[base + 5u], params.tick);
    atomicStore(&reservations[base + 6u], proposal.request.y);
    activeHead = best;
    combined |= mask;
    if (PER_ZONE) {
      for (var zone = 0u; zone < 16u; zone++) {
        if ((mask & (1u << zone)) != 0u) { zones[zone] = 1u; }
      }
    }
    owner = min(owner, best);
    activeCount++;
    grantCount++;
    // Write the new cursor separately: priority during this pass remains fixed.
    junctions[junctionId].cursor = best;
  }
  junctions[junctionId].owner = owner;
  atomicStore(&reservations[4u + junctionId], activeHead);
  let stats = atomicLoad(&reservations[3]) + junctionId * 8u;
  atomicStore(&reservations[stats], combined);
  atomicStore(&reservations[stats + 1u], activeCount);
  atomicStore(&reservations[stats + 2u], requestCount);
  atomicStore(&reservations[stats + 3u], grantCount);
  atomicStore(&reservations[stats + 4u], conflictCount);
  atomicStore(&reservations[stats + 5u], entryCount);
}

fn nextRoutingRng(value: u32) -> u32 {
  var state = select(value, 0x6d2b79f5u, value == 0u);
  state = state ^ (state << 13u);
  state = state ^ (state >> 17u);
  state = state ^ (state << 5u);
  return state;
}

fn finishConnector(state: VehicleState, overflow: f32) -> VehicleState {
  var result = state;
  let connector = connectors[result.route.z];
  let outgoingId = connector.ids.y;
  let outgoing = roads[outgoingId];
  result.route.x = outgoingId;
  result.route.w = PHASE_ROAD;
  result.motion.x = outgoing.geometry1.z + overflow;

  let rng = nextRoutingRng(result.status.y);
  result.status.y = rng;
  if (outgoing.ids.w > 0u) {
    let choice = rng % outgoing.ids.w;
    let connectorId = transitionConnectorIds[outgoing.ids.z + choice];
    result.route.y = connectors[connectorId].ids.y;
    result.route.z = connectorId;
  } else {
    result.route.y = NONE;
    result.route.z = NONE;
  }
  return result;
}

fn advanceAlongRoute(state: VehicleState, distance: f32) -> VehicleState {
  var result = state;
  if (result.route.w == PHASE_ROAD) {
    let road = roads[result.route.x];
    let connectorStart = road.geometry1.x - road.geometry1.z;
    let nextDistance = result.motion.x + distance;
    if (nextDistance < connectorStart) {
      result.motion.x = nextDistance;
      return result;
    }

    let connectorDistance = max(0.0, nextDistance - connectorStart);
    result.route.w = PHASE_CONNECTOR;
    result.motion.x = connectorDistance;
    let connector = connectors[result.route.z];
    if (connectorDistance >= connector.metric.x) {
      return finishConnector(
        result,
        connectorDistance - connector.metric.x,
      );
    }
    return result;
  }

  let connector = connectors[result.route.z];
  let nextDistance = result.motion.x + distance;
  if (nextDistance >= connector.metric.x) {
    return finishConnector(result, nextDistance - connector.metric.x);
  }
  result.motion.x = nextDistance;
  return result;
}

@compute @workgroup_size(64)
fn moveVehicles(@builtin(global_invocation_id) globalId: vec3u) {
  let vehicleId = globalId.x;
  if (vehicleId >= params.vehicleCount) {
    return;
  }

  let source = sourceVehicles[vehicleId];
  if (source.status.w == 0u) {
    destinationVehicles[vehicleId] = source;
    return;
  }

  let proposal = proposals[vehicleId];
  var state = source;
  var hasJunctionPermission = state.route.w == PHASE_CONNECTOR;
  if (params.schedulerMode != 0u) {
    let base = reservationBase(vehicleId);
    let owned = atomicLoad(&reservations[base]);
    state.status.z = owned;
    if (state.route.w == PHASE_ROAD) {
      hasJunctionPermission = owned == roads[state.route.x].ids.y;
    }
  } else if (state.route.w == PHASE_ROAD) {
    let destinationNode = roads[state.route.x].ids.y;
    hasJunctionPermission = state.status.z == destinationNode ||
      junctions[destinationNode].owner == vehicleId;
    if (state.status.z == NONE && junctions[destinationNode].owner == vehicleId) {
      state.status.z = destinationNode;
    }
  }

  var targetSpeed = select(
    proposal.motion.w,
    proposal.motion.z,
    hasJunctionPermission,
  );
  // Permission may be granted while still on the guarded approach. The
  // ownership marker then carries this limit across the connector and down
  // the exit lane until the rear-clearance test releases the junction.
  let junctionSpeedLimited = hasJunctionPermission || state.status.z != NONE;
  if (junctionSpeedLimited) {
    targetSpeed = min(targetSpeed, JUNCTION_SPEED_LIMIT);
  }
  let acceleration = vehicleAcceleration(state.status.x);
  let braking = vehicleBraking(state.status.x);
  var nextSpeed = state.motion.y;
  if (nextSpeed < targetSpeed) {
    nextSpeed = min(targetSpeed, nextSpeed + acceleration * params.dt);
  } else {
    nextSpeed = max(targetSpeed, nextSpeed - braking * params.dt);
  }
  // Normal approach braking remains profile-bounded above. A high-speed debug
  // fixture or same-step grant still cannot cross road/curve geometry above
  // the hard junction limit.
  if (junctionSpeedLimited) {
    nextSpeed = min(nextSpeed, JUNCTION_SPEED_LIMIT);
  }

  // proposal.motion.x is the current bumper-to-bumper distance.  Freezing the
  // baseline leader and preserving the two-metre remainder is conservative,
  // but guarantees simultaneous movement can never consume the safety gap.
  var maximumTravel = max(0.0, proposal.motion.x - MINIMUM_GAP);
  if (!hasJunctionPermission && state.route.w == PHASE_ROAD) {
    maximumTravel = min(maximumTravel, max(0.0, proposal.motion.y));
  }
  var travel = max(0.0, nextSpeed * params.dt);
  if (travel > maximumTravel) {
    travel = maximumTravel;
    nextSpeed = select(0.0, travel / params.dt, params.dt > 0.0);
  }
  state.motion.y = nextSpeed;
  state = advanceAlongRoute(state, travel);

  // Arbitration is the only writer of ownership.  Once it has observed the
  // rear beyond D, movement drops the matching per-vehicle ownership marker.
  if (params.schedulerMode == 0u && state.status.z != NONE && state.route.w == PHASE_ROAD) {
    let ownedNode = state.status.z;
    let road = roads[state.route.x];
    let rear = state.motion.x - vehicleLength(state.status.x) * 0.5;
    if (
      road.ids.x == ownedNode &&
      rear >= road.geometry1.w - JUNCTION_CLEARANCE_EPSILON &&
      junctions[ownedNode].owner != vehicleId
    ) {
      state.status.z = NONE;
    }
  }

  destinationVehicles[vehicleId] = state;
}

@compute @workgroup_size(64)
fn writeRenderPoses(@builtin(global_invocation_id) globalId: vec3u) {
  let vehicleId = globalId.x;
  if (vehicleId >= params.vehicleCount) {
    return;
  }

  let state = sourceVehicles[vehicleId];
  let typeId = state.status.x;
  var position = vec2f(0.0);
  var heading = 0.0;
  if (state.route.w == PHASE_ROAD) {
    let road = roads[state.route.x];
    var a = pathPoints[road.path.x];
    var b = pathPoints[road.path.x + 1u];
    for (var i = 1u; i < road.path.y; i++) {
      b = pathPoints[road.path.x + i];
      if (state.motion.x <= b.z || i == road.path.y - 1u) { break; }
      a = b;
    }
    let t = clamp((state.motion.x - a.z) / max(0.0001, b.z - a.z), 0.0, 1.0);
    position = mix(a.xy, b.xy, t);
    let direction = b.xy - a.xy;
    heading = atan2(direction.y, direction.x);
  } else {
    let connector = connectors[state.route.z];
    let t = connectorTAtDistance(connector, state.motion.x);
    position = bezierPoint(connector, t);
    let tangent = bezierTangent(connector, t);
    heading = atan2(tangent.y, tangent.x);
  }

  let height = vehicleHeight(typeId);
  renderVehicles[vehicleId] = VehicleRenderState(
    vec4f(position.x, 0.05 + height * 0.5, position.y, heading),
    vec4f(
      vehicleLength(typeId),
      height,
      vehicleWidth(typeId),
      f32(typeId),
    ),
  );
}

@group(0) @binding(13) var<storage, read_write> cityTrafficCounts: array<atomic<u32>>;
@group(0) @binding(14) var<storage, read> cityRoadByForecastCell: array<u32>;
@group(0) @binding(15) var<storage, read_write> forecastCounts: array<u32>;

@compute @workgroup_size(64)
fn countCityTraffic(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&sourceVehicles)) { return; }
  let vehicle = sourceVehicles[id.x];
  // Route.x is still the incoming road until the vehicle leaves a connector.
  if (vehicle.status.w != 0u) {
    atomicAdd(&cityTrafficCounts[vehicle.route.x], 1u);
  }
}

@compute @workgroup_size(64)
fn gatherForecastCells(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&forecastCounts)) { return; }
  forecastCounts[id.x] = atomicLoad(&cityTrafficCounts[cityRoadByForecastCell[id.x]]);
}
