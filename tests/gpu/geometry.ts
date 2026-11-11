/** Independent oriented-body check; does not reuse simulation gap calculations. */
export interface BodyPose {
  x: number;
  z: number;
  yaw: number;
  length: number;
  width: number;
}

export function bodiesOverlap(a: BodyPose, b: BodyPose, tolerance = 0.02): boolean {
  const axes = [
    [Math.cos(a.yaw), Math.sin(a.yaw)],
    [-Math.sin(a.yaw), Math.cos(a.yaw)],
    [Math.cos(b.yaw), Math.sin(b.yaw)],
    [-Math.sin(b.yaw), Math.cos(b.yaw)],
  ];
  const dx = b.x - a.x;
  const dz = b.z - a.z;
  const radius = (body: BodyPose, axis: number[]) =>
    Math.abs(Math.cos(body.yaw) * axis[0] + Math.sin(body.yaw) * axis[1]) * body.length / 2 +
    Math.abs(-Math.sin(body.yaw) * axis[0] + Math.cos(body.yaw) * axis[1]) * body.width / 2;

  return axes.every((axis) =>
    Math.abs(dx * axis[0] + dz * axis[1]) < radius(a, axis) + radius(b, axis) - tolerance,
  );
}

export function overlappingBodies(poses: BodyPose[]): [number, number][] {
  const overlaps: [number, number][] = [];
  for (let i = 0; i < poses.length; i++) {
    for (let j = i + 1; j < poses.length; j++) {
      if (bodiesOverlap(poses[i], poses[j])) overlaps.push([i, j]);
    }
  }
  return overlaps;
}
