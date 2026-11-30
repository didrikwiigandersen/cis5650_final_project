import { mat4, vec3 } from "wgpu-matrix";

// Based heavily on Project-4's camera implementation
export class Camera {
  private readonly position;
  private readonly moveSpeed;
  private readonly up = vec3.create(0, 1, 0);
  private readonly matrix = new Float32Array(16);
  private readonly keys = new Set<string>();
  private yaw = -Math.PI / 2;
  private pitch = -24.0 * (Math.PI / 180);
  private readonly listeners = new AbortController();

  constructor(canvas: HTMLCanvasElement, width = 320, depth = 320) {
    const extent = Math.max(width, depth);
    this.position = vec3.create(width / 2, extent * 0.4, depth / 2 + extent * 1.0);
    this.moveSpeed = extent * 0.2;
    const options = { signal: this.listeners.signal };
    const isEditing = (target: EventTarget | null) =>
      target instanceof HTMLElement &&
      (target.matches("input, select, textarea, button") || target.isContentEditable);
    window.addEventListener("keydown", (event) => {
      if (isEditing(event.target)) return;
      this.keys.add(event.code);
    }, options);
    window.addEventListener("keyup", (event) => this.keys.delete(event.code), options);
    window.addEventListener("blur", () => this.keys.clear(), options);
    window.addEventListener("focusin", (event) => {
      if (isEditing(event.target)) this.keys.clear();
    }, options);

    canvas.addEventListener("click", () => {
      Promise.resolve(canvas.requestPointerLock()).catch(() => {
        // The browser can refuse pointer lock; keyboard controls remain usable.
      });
    }, options);
    document.addEventListener("mousemove", (event) => {
      if (document.pointerLockElement !== canvas) return;
      this.yaw += event.movementX * 0.002;
      const pitch = this.pitch - event.movementY * 0.002;
      this.pitch = Math.max(-1.55, Math.min(1.55, pitch));
    }, options);
  }

  lookAt(position: readonly number[], target: readonly number[]) {
    this.position.set(position);
    const dx = target[0] - position[0], dy = target[1] - position[1], dz = target[2] - position[2];
    this.yaw = Math.atan2(dz, dx); this.pitch = Math.atan2(dy, Math.hypot(dx, dz));
    this.keys.clear();
  }

  get eyePosition() {
    return this.position;
  }

  destroy() {
    this.listeners.abort();
    this.keys.clear();
  }

  viewProjection(aspect: number, dt: number) {
    const forward = vec3.create(
      Math.cos(this.yaw) * Math.cos(this.pitch),
      Math.sin(this.pitch),
      Math.sin(this.yaw) * Math.cos(this.pitch),
    );
    const right = vec3.normalize(vec3.cross(forward, this.up));
    const axis = (positive: string, negative: string) => Number(this.keys.has(positive)) - Number(this.keys.has(negative));

    const move = vec3.scale(forward, axis("KeyW", "KeyS"));
    vec3.addScaled(move, right, axis("KeyD", "KeyA"), move);
    vec3.addScaled(move, this.up, axis("KeyE", "KeyQ"), move);
    vec3.normalize(move, move);
    vec3.addScaled(this.position, move, Math.min(this.moveSpeed, Math.max(8, this.position[1] * 1.1)) * dt, this.position);

    const target = vec3.add(this.position, forward);
    const view = mat4.lookAt(this.position, target, this.up);
    // Reverse-Z keeps road surfaces and building detail stable across large city distances.
    const projection = mat4.perspectiveReverseZ(Math.PI / 3, aspect, 1, 100000);
    mat4.mul(projection, view, this.matrix);
    return this.matrix;
  }
}
