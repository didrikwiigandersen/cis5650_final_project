import type { VehicleProfile, VehicleTypeId } from "./types";

export const CAR_TYPE_ID = 0 as const;
export const BUS_TYPE_ID = 1 as const;

export const MINIMUM_GAP = 2;
export const FOLLOWING_HEADWAY = 1;

/** Half-extents of the conservative junction conflict envelope, in metres. */
export const JUNCTION_ENVELOPE_HALF_LENGTH = 6;
export const JUNCTION_ENVELOPE_HALF_WIDTH = 1.25;

export const VEHICLE_PROFILES = [
  {
    typeId: CAR_TYPE_ID,
    name: "car",
    length: 4.5,
    height: 1.6,
    width: 1.8,
    // Cars obey the road's speed limit; min(roadLimit, Infinity) expresses it.
    maxSpeed: Number.POSITIVE_INFINITY,
    acceleration: 2.5,
    braking: 4,
  },
  {
    typeId: BUS_TYPE_ID,
    name: "bus",
    length: 12,
    height: 3.2,
    width: 2.5,
    maxSpeed: 8.9,
    acceleration: 1,
    braking: 2,
  },
] as const satisfies readonly [VehicleProfile, VehicleProfile];

export const MAX_VEHICLE_LENGTH = Math.max(
  ...VEHICLE_PROFILES.map((profile) => profile.length),
);

export const MAX_VEHICLE_WIDTH = Math.max(
  ...VEHICLE_PROFILES.map((profile) => profile.width),
);

export function vehicleProfile(typeId: VehicleTypeId): VehicleProfile {
  return VEHICLE_PROFILES[typeId];
}
