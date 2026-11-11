import { buildRoadGraph } from "../../src/city/buildRoadGraph";
import { generateRoadGraph } from "../../src/city/generateRoadGraph";
import { createVehicleSystem } from "../../src/vehicles/vehicleSystem";
import { buildVehicleRoadData } from "../../src/vehicles/roadAdapter";
import type { VehicleDebugStateInput, VehicleTypeId } from "../../src/vehicles/types";
import { overlappingBodies } from "./geometry";

type FixtureVehicle = Partial<VehicleDebugStateInput> & {
  segmentId: number;
  s: number;
  type?: VehicleTypeId;
};

async function initialize() {
  if (!navigator.gpu) throw new Error("This browser does not expose WebGPU.");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter is available.");
  const info = adapter.info;
  const hardware = {
    vendor: info.vendor,
    architecture: info.architecture,
    device: info.device,
    description: info.description,
    isFallbackAdapter: info.isFallbackAdapter,
  };
  if (hardware.isFallbackAdapter || /swiftshader|llvmpipe|software rasterizer/i.test(JSON.stringify(hardware))) {
    throw new Error(`GPU regression tests require a hardware adapter: ${JSON.stringify(hardware)}`);
  }
  const device = await adapter.requestDevice();
  const errors: string[] = [];
  device.addEventListener("uncapturederror", (event) => errors.push(event.error.message));
  const query = new URL(location.href).searchParams;
  const spacing = Number(query.get("spacing") ?? 40);
  const blocks = Number(query.get("blocks") ?? 2);
  const cityGraph = query.get("sink") === "1" ? buildRoadGraph({ laneWidth: 3.5, nodes: [{ position: [0, 0] }, { position: [100, 0] }], streets: [{ fromNodeId: 0, toNodeId: 1, oneWay: true }] }) : generateRoadGraph({
    blocksX: blocks, blocksZ: blocks, topology: query.get("topology") === "district" ? "district" : "grid", blockSpacing: spacing, laneWidth: 3.5,
    buildingDensity: 0, seed: 12345,
  });
  const options = { count: Number(query.get("vehicles") ?? 20), seed: 12345, busFraction: 0.1 };
  const vehicleRoads = buildVehicleRoadData(cityGraph, 3.5);
  // Fixtures use the engine's full-road coordinates, not trimmed city-lane distances.
  const graph = { ...cityGraph, segments: cityGraph.segments.map((segment, id) => ({ ...segment,
    start: vehicleRoads.segments[id].start, end: vehicleRoads.segments[id].path.at(-1)!,
    path: vehicleRoads.segments[id].path, length: vehicleRoads.segments[id].length })) };
  const system = await createVehicleSystem(device, cityGraph, 3.5, options);

  async function advance(steps: number, frameDt = 1 / 60) {
    for (let i = 0; i < steps; i++) {
      const encoder = device.createCommandEncoder();
      system.encodeFrame(encoder, frameDt);
      device.queue.submit([encoder.finish()]);
      // Bound queued work without waiting once per simulated frame.
      if (i % 60 === 59) await device.queue.onSubmittedWorkDone();
    }
    await device.queue.onSubmittedWorkDone();
  }

  async function snapshot() {
    const state = await system.debugReadback();
    const render = state.renderPoses.flatMap((vehicle) => [...vehicle.pose, ...vehicle.dimensions]);
    const poses = state.renderPoses.map((vehicle) => ({
      x: vehicle.pose[0], z: vehicle.pose[2], yaw: vehicle.pose[3],
      length: vehicle.dimensions[0], width: vehicle.dimensions[2],
    }));
    const numericStateIsValid = state.vehicles.every((vehicle) =>
      Number.isFinite(vehicle.s) && vehicle.s >= 0 && Number.isFinite(vehicle.speed) && vehicle.speed >= 0,
    );
    const owners = state.junctionOwners.filter((owner) => owner !== null);
    const validState = numericStateIsValid && Number.isFinite(state.simulationTime)
      && Number.isInteger(state.tick) && state.tick >= 0 && state.vehicles.every((vehicle, index) => {
      const segment = graph.segments[vehicle.segmentId];
      const next = graph.segments[vehicle.nextSegmentId];
      const connector = vehicleRoads.connectors[vehicle.connectorId];
      const validPhase = vehicle.phase === 0 || vehicle.phase === 1;
      return vehicle.id === index && vehicle.active && (vehicle.typeId === 0 || vehicle.typeId === 1)
        && Boolean(segment) && validPhase
        && (vehicleRoads.segments[vehicle.segmentId].connectorCount === 0
          ? vehicle.phase === 0 && vehicle.nextSegmentId === 0xffffffff && vehicle.connectorId === 0xffffffff
          : Boolean(next && connector) && segment.toNodeId === next.fromNodeId
            && connector.incomingSegmentId === segment.id && connector.outgoingSegmentId === next.id)
        && vehicle.s <= (vehicle.phase === 0 ? segment.length : connector.arcLength) + 1e-3
        && (vehicle.ownedJunctionId === null || (vehicle.ownedJunctionId >= 0
          && vehicle.ownedJunctionId < graph.intersections.length));
    }) && state.junctionOwners.length === graph.intersections.length
      && state.junctionOwners.every((owner) => owner === null
        || (Number.isInteger(owner) && owner >= 0 && owner < state.vehicles.length))
      && new Set(owners).size === owners.length;
    return {
      ...state,
      renderStates: render,
      poses,
      finite: render.every(Number.isFinite) && numericStateIsValid,
      validState,
      overlaps: overlappingBodies(poses),
    };
  }

  function load(states: FixtureVehicle[], options?: { simulationTime?: number }) {
    const explicitStates: VehicleDebugStateInput[] = states.map((state) => {
      const segment = graph.segments[state.segmentId];
      const nextSegmentId = state.nextSegmentId ?? graph.outgoingSegmentIds[segment.toNodeId]
        .find((id) => graph.segments[id].toNodeId !== segment.fromNodeId)!;
      return {
        typeId: state.typeId ?? state.type ?? 0,
        segmentId: state.segmentId,
        nextSegmentId,
        phase: state.phase ?? 0,
        s: state.s,
        speed: state.speed ?? 0,
        ...(state.connectorId === undefined ? {} : { connectorId: state.connectorId }),
        ...(state.ownedJunctionId === undefined ? {} : { ownedJunctionId: state.ownedJunctionId }),
        ...(state.rngState === undefined ? {} : { rngState: state.rngState }),
      };
    });
    system.debugReset(explicitStates, options);
  }

  return {
    hardware,
    graph,
    vehicleRoads,
    errors,
    advance,
    reset: (value: typeof options) => system.reset(value),
    pause: (paused: boolean) => system.setPaused(paused),
    time: () => system.simulationTime,
    count: () => system.activeCount,
    snapshot,
    load,
    overlaps: overlappingBodies,
  };
}

export type VehicleHarness = Awaited<ReturnType<typeof initialize>>;

declare global {
  interface Window {
    vehicleHarness?: VehicleHarness;
    harnessError?: string;
  }
}

initialize().then((harness) => {
  window.vehicleHarness = harness;
  document.querySelector("#status")!.textContent = `Hardware WebGPU ready: ${JSON.stringify(harness.hardware)}`;
}).catch((error) => {
  window.harnessError = error instanceof Error ? error.stack ?? error.message : String(error);
  document.querySelector("#status")!.textContent = window.harnessError;
});
